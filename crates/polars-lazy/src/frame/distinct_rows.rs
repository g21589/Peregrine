//! Finds the rows that `unique` keeps.
//!
//! 1. If a key such as a row number or a timestamp is strictly increasing or decreasing, no row has
//!    a duplicate.
//! 2. Otherwise, a part of the hash of the keys of each row is stored in 7 bytes. A row whose hash
//!    differs from all others has no duplicate.
//! 3. The engine groups the other rows by their keys. Usually, there are none or only a few.
//!
//! If a sample shows that most rows have duplicates, the engine compares the keys of all rows
//! instead, see `PartitionedDistinctNode`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use polars_arrow::array::{Array, BooleanArray};
use polars_arrow::bitmap::{Bitmap, BitmapBuilder, MutableBitmap, or_not};
use polars_core::prelude::*;
use polars_core::runtime::RAYON;
use polars_core::with_match_physical_numeric_polars_type;
use polars_expr::hash_keys::KeyEncoder;
use polars_plan::prelude::*;
use rayon::prelude::*;

use super::blocks::BlockRows;
use super::deferred::column;
use crate::prelude::*;

polars_utils::define_unique_column_name!("LAZY");

const PARTITIONS: usize = 256;

/// The hashes of a partition are stored in blocks with this many, so that little memory is unused.
const BLOCK_ROWS: usize = 4096;

/// The results of the partitions are put in the order of the rows for this many rows at a time.
const CHUNK_ROWS: usize = 1 << 20;

/// The number of rows that show which keys may be strictly sorted.
const SORTED_SAMPLE_ROWS: usize = 1 << 14;

/// The number of rows from which the number of duplicates is estimated.
const SAMPLE_ROWS: usize = 1 << 20;

/// The number of rows from which the number of different rows is estimated.
const KEYS_SAMPLE_ROWS: usize = 1 << 17;

/// Up to this many keys, grouping the rows takes less time than to compare them one after another.
const MAX_FEW_KEYS: f64 = (1 << 20) as f64;

/// The hashes are of no use if there are more rows per distinct key than this. For keys that all
/// appear equally often, a quarter of the rows has no duplicate then.
const MAX_ROWS_PER_KEY: f64 = 1.4;

/// The hash of a null, if the encoder has none for it. It can be that of another key too.
const NULL_HASH: u64 = 0x9e37_79b9_7f4a_7c15;

/// The part of a hash that is stored for each row, without the one that is its partition.
type StoredHash = [u8; 6];

/// The rows that `unique` keeps.
pub struct DistinctRows {
    pub count: usize,
    /// `None` if all rows are kept.
    pub mask: Option<Column>,
}

/// How many of `n_keys` keys `n_rows` rows have, if each of these has a random one.
fn distinct_keys(n_rows: f64, n_keys: f64) -> f64 {
    -n_keys * (-n_rows / n_keys).exp_m1()
}

/// How many keys there are if `n_rows` rows with random ones have `n_distinct` of them.
fn num_random_keys(n_rows: f64, n_distinct: f64) -> f64 {
    let (mut low, mut high) = (n_distinct, n_distinct.max(1.0));
    while distinct_keys(n_rows, high) < n_distinct && high < 1e15 {
        high *= 2.0;
    }
    for _ in 0..50 {
        let middle = (low + high) / 2.0;
        if distinct_keys(n_rows, middle) < n_distinct {
            low = middle;
        } else {
            high = middle;
        }
    }
    high
}

impl LazyFrame {
    /// Returns a plan for the rows that `unique` keeps if it compares all columns, in the order of
    /// this plan if `maintain_order` is set. It holds the rows that it returns in memory.
    ///
    /// Returns `None` if most rows are kept, or if the streaming engine cannot run it. Then
    /// [`LazyFrame::distinct_rows`] needs less memory.
    pub fn with_distinct_keys(
        mut self,
        keep: UniqueKeepStrategy,
        maintain_order: bool,
        height: Option<usize>,
    ) -> PolarsResult<Option<LazyFrame>> {
        let schema = self.collect_schema()?;
        let names: Vec<PlSmallStr> = schema.iter_names_cloned().collect();
        if schema.is_empty()
            || (schema.iter_values()).any(|dtype| dtype.contains_objects() || dtype.is_nested())
            || !self.set_flags_for_engine()?
        {
            return Ok(None);
        }
        let sample = (self.clone().slice(0..KEYS_SAMPLE_ROWS))
            .with_optimizations(self.get_opt_state())
            .collect_with_engine(Engine::Streaming)?
            .unwrap_single();
        if sample.height() < KEYS_SAMPLE_ROWS {
            return Ok(Some(sample.unique_impl(true, None, keep, None)?.lazy()));
        }

        let count = |df: DataFrame| {
            let keys = df.unique_impl(false, None, UniqueKeepStrategy::Any, None)?;
            PolarsResult::Ok(keys.height() as f64)
        };
        let n_rows = KEYS_SAMPLE_ROWS as f64;
        // Without a height, as for a large number of rows.
        let height = height.map_or(1e8, |height| height as f64);
        let n_before = count(sample.head(Some(KEYS_SAMPLE_ROWS / 2)))?;
        let n_distinct = count(sample)?;
        // If all keys appear equally often and in random order.
        let n_random = (n_distinct < n_rows).then(|| num_random_keys(n_rows, n_distinct));
        let n_random = n_random.filter(|n_keys| {
            let expected = distinct_keys(n_rows / 2.0, *n_keys);
            (expected - n_before).abs() <= 0.05 * n_before
        });
        // Otherwise as if the other rows have new keys as often as the second half of these.
        let growth = (n_distinct - n_before) / (n_rows / 2.0);
        let max_keys = n_random.unwrap_or(n_distinct + growth * (height - n_rows).max(0.0));
        // A key for -0.0 is that for 0.0.
        let has_floats = schema.iter_values().any(|dtype| dtype.is_float());
        let has_few_keys = max_keys <= MAX_FEW_KEYS && !has_floats;
        if has_few_keys && !matches!(keep, UniqueKeepStrategy::None) {
            if !maintain_order {
                return Ok(Some(self.unique(None, UniqueKeepStrategy::Any)));
            }
            let index = unique_column_name();
            let row = match keep {
                UniqueKeepStrategy::Last => column(index.clone()).last(),
                _ => column(index.clone()).first(),
            };
            let keys: Vec<_> = names.into_iter().map(column).collect();
            let plan = (self.with_row_index(index.clone(), None))
                .group_by(keys.clone())
                .agg([row])
                .sort([index], Default::default())
                .select(keys);
            return Ok(Some(plan));
        }
        if n_random.is_none_or(|n_keys| height / n_keys <= MAX_ROWS_PER_KEY) {
            return Ok(None);
        }
        Ok(kept_rows(&names, keep).map(|is_kept| self.filter(is_kept)))
    }

    /// Finds the rows that `unique` with the columns `keys` keeps. This plan has `height` rows. Of
    /// several rows, `UniqueKeepStrategy::Any` keeps the first.
    ///
    /// Reads the plan up to two times. Returns `None` if the streaming engine cannot run it.
    pub fn distinct_rows(
        self,
        keys: Vec<PlSmallStr>,
        keep: UniqueKeepStrategy,
        height: usize,
    ) -> PolarsResult<Option<DistinctRows>> {
        let mut plan = self.select(keys.iter().cloned().map(column).collect::<Vec<_>>());
        let schema = plan.collect_schema()?;
        if schema.is_empty()
            || schema.iter_values().any(|dtype| dtype.contains_objects())
            || !plan.set_flags_for_engine()?
        {
            return Ok(None);
        }
        let flags = plan.get_opt_state();
        if plan.has_strictly_sorted_column(&schema)? {
            return Ok(Some(DistinctRows {
                count: height,
                mask: None,
            }));
        }

        // All rows that have a duplicate, and maybe others.
        let repeated = match plan.clone().hash_rows(schema, height)? {
            Some(hashes) => {
                assert_eq!(hashes.n_rows(), height);
                Some(hashes.find_repeated())
            },
            None => None,
        };
        let n_repeated = repeated.as_ref().map_or(height, Bitmap::set_bits);
        if n_repeated == 0 {
            return Ok(Some(DistinctRows {
                count: height,
                mask: None,
            }));
        }

        if repeated.is_none()
            && let Some(is_kept) = kept_rows(&keys, keep)
        {
            let kept = plan
                .select([is_kept.alias(PlSmallStr::EMPTY)])
                .with_optimizations(flags)
                .collect_with_engine(Engine::Streaming)?
                .unwrap_single();
            let mask = kept.columns()[0].bool()?.rechunk().into_owned();
            let count = mask.sum().unwrap_or(0) as usize;
            return Ok(Some(DistinctRows {
                count,
                mask: (count < height).then(|| mask.into_column()),
            }));
        }

        let row = unique_column_name();
        let mut rows = plan.with_row_index(row.clone(), None);
        if let Some(repeated) = &repeated {
            let name = unique_column_name();
            let mask = to_column(name.clone(), repeated.clone());
            let inputs = vec![
                rows.logical_plan,
                DataFrame::new(height, vec![mask])?.lazy().logical_plan,
            ];
            let options = HConcatOptions {
                strict: true,
                ..Default::default()
            };
            rows = LazyFrame::from(DslPlan::HConcat { inputs, options }).filter(col(name));
        }
        let kept = match keep {
            UniqueKeepStrategy::Last => col(row.clone()).max(),
            _ => col(row.clone()).min(),
        };
        let mut aggs = vec![kept];
        let n_rows = unique_column_name();
        if keep == UniqueKeepStrategy::None {
            aggs.push(len().alias(n_rows.clone()));
        }
        let keys: Vec<_> = keys.into_iter().map(column).collect();
        let mut groups = rows.group_by(keys).agg(aggs);
        if keep == UniqueKeepStrategy::None {
            groups = groups.filter(col(n_rows).eq(lit(1)));
        }
        let kept = groups
            .select([col(row)])
            .with_optimizations(flags)
            .collect_with_engine(Engine::Streaming)?
            .unwrap_single();
        let kept = kept.columns()[0].idx()?;

        let mask = AtomicBitmap::new(height);
        RAYON.install(|| {
            let chunks: Vec<_> = kept.downcast_iter().collect();
            chunks.into_par_iter().for_each(|rows| {
                let rows = rows.values().par_chunks(1 << 16);
                rows.for_each(|rows| rows.iter().for_each(|row| mask.set(*row as usize)));
            });
        });
        let mut mask = mask.freeze();
        if let Some(repeated) = &repeated {
            mask = or_not(&mask, repeated);
        }
        let count = height - n_repeated + kept.len();
        Ok(Some(DistinctRows {
            count,
            mask: (count < height).then(|| to_column(PlSmallStr::EMPTY, mask)),
        }))
    }

    /// Whether a column is strictly increasing or decreasing. Only reads columns for which that is
    /// true for the first rows, and only up to the first row where it is not.
    fn has_strictly_sorted_column(&self, schema: &Schema) -> PolarsResult<bool> {
        let can_be_sorted = |dtype: &DataType| dtype.to_physical().is_primitive_numeric();
        let candidates = schema.iter().filter(|(_, dtype)| can_be_sorted(dtype));
        let candidates: Vec<_> = candidates.map(|(name, _)| column(name.clone())).collect();
        if candidates.is_empty() {
            return Ok(false);
        }
        let first_rows = self.clone().select(candidates).slice(0..SORTED_SAMPLE_ROWS);
        let first_rows = first_rows
            .with_optimizations(self.get_opt_state())
            .collect_with_engine(Engine::Streaming)?
            .unwrap_single();
        for c in first_rows.columns() {
            if !is_strictly_sorted(c.dtype(), [Ok(c.clone())].into_iter())? {
                continue;
            }
            let rows = self.clone().select([column(c.name().clone())]);
            let blocks = rows
                .with_optimizations(self.get_opt_state())
                .into_blocks(BlockRows::AtMost(CHUNK_ROWS), false)?
                .map(|df| Ok(df?.columns()[0].clone()));
            if is_strictly_sorted(c.dtype(), blocks)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Reads the plan, which has only the keys, and stores the hashes of all rows. Returns `None` if
    /// most rows seem to have a duplicate.
    fn hash_rows(self, schema: SchemaRef, height: usize) -> PolarsResult<Option<HashedRows>> {
        let encoder = KeyEncoder::new(schema, true, &[]);
        let random_state = PlRandomState::default();
        let name = PlSmallStr::from_static("hash");
        let output_schema = Schema::from_iter([(name.clone(), DataType::UInt64)]);
        let output_schema = Arc::new(output_schema);
        let hashes = self.map(
            move |df: DataFrame| {
                let mut hashes = Vec::with_capacity(df.height());
                let keys = encoder.hash_keys(&df, random_state.clone(), true);
                keys.for_each_hash(|_, hash| hashes.push(hash.unwrap_or(NULL_HASH)));
                let hashes = UInt64Chunked::from_vec(name.clone(), hashes);
                DataFrame::new(df.height(), vec![hashes.into_column()])
            },
            AllowedOptimizations::STREAMING,
            Some(Arc::new(move |_: &Schema| Ok(output_schema.clone()))),
            Some("hash_rows"),
        );

        let sink = Arc::new(Mutex::new(Some(HashedRows::new(height))));
        let callback = {
            let sink = sink.clone();
            PlanCallback::new(move |df: DataFrame| {
                let mut sink = sink.lock().unwrap();
                let Some(rows) = &mut *sink else {
                    return Ok(true);
                };
                let is_sampled = rows.n_rows() >= SAMPLE_ROWS;
                for hashes in df.columns()[0].u64()?.downcast_iter() {
                    rows.push(hashes.values());
                }
                if !is_sampled && rows.n_rows() >= SAMPLE_ROWS && rows.has_few_keys(height) {
                    *sink = None;
                    return Ok(true);
                }
                Ok(false)
            })
        };
        // The position of a row is the number of those before it.
        let maintain_order = true;
        hashes
            .sink_batches(callback, maintain_order, None)?
            .collect_with_engine(Engine::Streaming)?;
        Ok(sink.lock().unwrap().take())
    }
}

/// A function of the keys that is true for the rows that are kept, if this build has it.
#[allow(unreachable_patterns, unused_variables)]
fn kept_rows(keys: &[PlSmallStr], keep: UniqueKeepStrategy) -> Option<Expr> {
    let keys = match keys {
        [key] => column(key.clone()),
        #[cfg(feature = "dtype-struct")]
        _ => as_struct(keys.iter().cloned().map(column).collect()),
        _ => return None,
    };
    match keep {
        #[cfg(feature = "is_first_distinct")]
        UniqueKeepStrategy::First | UniqueKeepStrategy::Any => Some(keys.is_first_distinct()),
        #[cfg(feature = "is_last_distinct")]
        UniqueKeepStrategy::Last => Some(keys.is_last_distinct()),
        #[cfg(feature = "is_unique")]
        UniqueKeepStrategy::None => Some(keys.is_unique()),
        _ => None,
    }
}

/// Whether each value is greater than the one before it, or each is less, in blocks of a column.
fn is_strictly_sorted(
    dtype: &DataType,
    blocks: impl Iterator<Item = PolarsResult<Column>>,
) -> PolarsResult<bool> {
    fn is_strictly_sorted<T: PolarsNumericType>(
        blocks: impl Iterator<Item = PolarsResult<Column>>,
    ) -> PolarsResult<bool>
    where
        ChunkedArray<T>: IntoSeries,
    {
        let mut last: Option<T::Native> = None;
        let mut order: Option<std::cmp::Ordering> = None;
        for block in blocks {
            let block = block?;
            let physical = block
                .as_materialized_series()
                .to_physical_repr()
                .into_owned();
            let values: &ChunkedArray<T> = physical.as_ref().as_ref().as_ref();
            for array in values.downcast_iter() {
                if array.has_nulls() {
                    return Ok(false);
                }
                let values = array.values().as_slice();
                let ends = last.iter().chain(values.first());
                let ends: Vec<_> = ends.copied().collect();
                for pairs in [&ends, values] {
                    let [a, b, ..] = pairs else {
                        continue;
                    };
                    // `None` for NaN.
                    let is_sorted = match *order
                        .get_or_insert(a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                    {
                        std::cmp::Ordering::Less => pairs.array_windows().all(|[a, b]| a < b),
                        std::cmp::Ordering::Greater => pairs.array_windows().all(|[a, b]| a > b),
                        std::cmp::Ordering::Equal => false,
                    };
                    if !is_sorted {
                        return Ok(false);
                    }
                }
                last = values.last().copied().or(last);
            }
        }
        Ok(true)
    }

    with_match_physical_numeric_polars_type!(dtype.to_physical(), |$T| is_strictly_sorted::<$T>(blocks))
}

fn to_column(name: PlSmallStr, mask: Bitmap) -> Column {
    let mask = BooleanArray::new(ArrowDataType::Boolean, mask, None);
    BooleanChunked::with_chunk(name, mask).into_column()
}

/// Parts of the hashes of all rows, partitioned by another part.
///
/// Together these have 56 bits. Two of 100 million different keys have the same hash with a
/// probability of 7%.
struct HashedRows {
    /// The partition of each row.
    partition_of_row: Vec<u8>,
    /// The number of rows of each partition before every `CHUNK_ROWS`th row.
    starts: Vec<Vec<usize>>,
    /// The hashes of the rows of each partition, in the order of the rows.
    partitions: Vec<Vec<Vec<StoredHash>>>,
}

impl HashedRows {
    fn new(height: usize) -> Self {
        Self {
            partition_of_row: Vec::with_capacity(height),
            starts: Vec::new(),
            partitions: vec![Vec::new(); PARTITIONS],
        }
    }

    fn n_rows(&self) -> usize {
        self.partition_of_row.len()
    }

    fn push(&mut self, hashes: &[u64]) {
        for hash in hashes {
            if self.n_rows().is_multiple_of(CHUNK_ROWS) {
                let len = |blocks: &Vec<Vec<_>>| {
                    let last = blocks.last().map_or(0, Vec::len);
                    blocks.len().saturating_sub(1) * BLOCK_ROWS + last
                };
                self.starts.push(self.partitions.iter().map(len).collect());
            }
            let [partition, hash @ .., _] = hash.to_be_bytes();
            self.partition_of_row.push(partition);
            let blocks = &mut self.partitions[partition as usize];
            match blocks.last_mut() {
                Some(block) if block.len() < BLOCK_ROWS => block.push(hash),
                _ => {
                    let mut block = Vec::with_capacity(BLOCK_ROWS);
                    block.push(hash);
                    blocks.push(block);
                },
            }
        }
    }

    /// Estimates from the first rows whether most of all `height` rows have a duplicate.
    fn has_few_keys(&self, height: usize) -> bool {
        let n_repeated: usize = RAYON.install(|| {
            let partitions = self.partitions.par_iter();
            partitions
                .map(|partition| {
                    let rows = sorted(partition);
                    let n_keys = rows.chunk_by(have_same_hash).count();
                    rows.len() - n_keys
                })
                .sum()
        });
        // With `k` keys that appear equally often, `n` rows have about `n * n / (2 * k)` pairs of
        // equal rows.
        let n_rows = self.n_rows() as f64;
        let n_keys = n_rows * n_rows / (2.0 * n_repeated as f64);
        height as f64 / n_keys > MAX_ROWS_PER_KEY
    }

    /// Marks all rows whose hash is that of another row too.
    fn find_repeated(self) -> Bitmap {
        let Self {
            partition_of_row,
            starts,
            partitions,
        } = self;
        RAYON.install(|| {
            let repeated: Vec<Bitmap> = partitions
                .into_par_iter()
                .map(|partition| {
                    let rows = sorted(&partition);
                    drop(partition);
                    let mut repeated = MutableBitmap::from_len_zeroed(rows.len());
                    for rows in rows.chunk_by(have_same_hash).filter(|rows| rows.len() > 1) {
                        for row in rows {
                            repeated.set(*row as u32 as usize, true);
                        }
                    }
                    repeated.freeze()
                })
                .collect();
            let chunks: Vec<Bitmap> = partition_of_row
                .par_chunks(CHUNK_ROWS)
                .zip(starts)
                .map(|(partitions, mut next)| {
                    let partitions = partitions.iter().map(|p| *p as usize);
                    let is_repeated = partitions.map(|p| {
                        let row = next[p];
                        next[p] += 1;
                        repeated[p].get_bit(row)
                    });
                    is_repeated.collect()
                })
                .collect();
            let mut repeated = BitmapBuilder::with_capacity(partition_of_row.len());
            chunks.iter().for_each(|c| repeated.extend_from_bitmap(c));
            repeated.freeze()
        })
    }
}

/// The hashes of one partition, those with the same hash one after another. The low half of each
/// value is the number of its row in the partition.
fn sorted(partition: &[Vec<StoredHash>]) -> Vec<u128> {
    let mut rows: Vec<u128> = (partition.iter().flatten().enumerate())
        .map(|(row, [a, b, c, d, e, f])| {
            let hash = u64::from_be_bytes([0, 0, *a, *b, *c, *d, *e, *f]);
            (u128::from(hash) << 64) | row as u128
        })
        .collect();
    rows.sort_unstable();
    rows
}

fn have_same_hash(a: &u128, b: &u128) -> bool {
    a >> 64 == b >> 64
}

/// A bitmap that several threads fill at the same time.
struct AtomicBitmap {
    words: Vec<AtomicU64>,
    len: usize,
}

impl AtomicBitmap {
    fn new(len: usize) -> Self {
        let words = std::iter::repeat_with(|| AtomicU64::new(0));
        Self {
            words: words.take(len.div_ceil(64)).collect(),
            len,
        }
    }

    fn set(&self, i: usize) {
        self.words[i / 64].fetch_or(1 << (i % 64), Ordering::Relaxed);
    }

    fn freeze(self) -> Bitmap {
        let words = self.words.into_iter();
        let bytes = words.flat_map(|word| word.into_inner().to_le_bytes());
        Bitmap::from_u8_vec(bytes.collect(), self.len)
    }
}

#[cfg(test)]
mod tests {
    use std::hash::BuildHasher;

    use super::*;

    #[test]
    fn test_find_repeated() {
        let hashes: Vec<u64> = (0..5000u64)
            .map(|i| if i % 1000 == 7 { 7 } else { i } << 40)
            .collect();
        let mut rows = HashedRows::new(5000);
        hashes.chunks(700).for_each(|hashes| rows.push(hashes));
        assert_eq!(rows.n_rows(), 5000);
        let repeated = rows.find_repeated();
        let repeated: Vec<_> = repeated.true_idx_iter().collect();
        assert_eq!(repeated, [7, 1007, 2007, 3007, 4007]);
    }

    #[test]
    fn test_has_few_keys() {
        let random_state = PlRandomState::default();
        let rows = |n_keys: u64| {
            let mut rows = HashedRows::new(1_000_000);
            let hashes = (0..100_000u64).map(|i| {
                let key = random_state.hash_one(i) % n_keys;
                random_state.hash_one(key)
            });
            rows.push(&hashes.collect::<Vec<_>>());
            rows
        };
        assert!(!rows(1 << 40).has_few_keys(1_000_000));
        assert!(!rows(1_000_000).has_few_keys(1_000_000));
        assert!(rows(300_000).has_few_keys(1_000_000));
        assert!(rows(10).has_few_keys(1_000_000));
    }
}
