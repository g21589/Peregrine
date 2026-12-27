//! Finds the rows that `unique` keeps, without storing any keys.
//!
//! 1. The hash of the keys of each row is stored in 8 bytes, together with the position of the row.
//!    A row whose hash differs from all others has no duplicate.
//! 2. The engine groups the other rows by their keys. Usually, these are only a few.
//!
//! The first step is left out if a sample shows that most rows have duplicates.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use polars_arrow::array::BooleanArray;
use polars_arrow::bitmap::{Bitmap, or_not};
use polars_core::prelude::*;
use polars_core::runtime::RAYON;
use polars_expr::hash_keys::KeyEncoder;
use polars_plan::prelude::*;
use rayon::prelude::*;

use super::deferred::column;
use crate::prelude::*;

polars_utils::define_unique_column_name!("LAZY");

const PARTITION_BITS: u32 = 12;

/// The rows of a partition are stored in blocks with this many, so that little memory is unused.
const BLOCK_ROWS: usize = 512;

/// The number of rows from which the number of duplicates is estimated.
const SAMPLE_ROWS: usize = 1 << 20;

/// The hashes are of no use if there are more rows per distinct key than this. For keys that all
/// appear equally often, a quarter of the rows has no duplicate then.
const MAX_ROWS_PER_KEY: f64 = 1.4;

/// The hash of a null, if the encoder has none for it. It can be that of another key too.
const NULL_HASH: u64 = 0x9e37_79b9_7f4a_7c15;

/// The rows that `unique` keeps.
pub struct DistinctRows {
    pub count: usize,
    /// `None` if all rows are kept.
    pub mask: Option<Column>,
}

impl LazyFrame {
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

        // All rows that have a duplicate, and maybe others.
        let repeated = match plan.clone().hash_rows(schema, height)? {
            Some(hashes) => {
                assert_eq!(hashes.n_rows, height);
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
                let is_sampled = rows.n_rows >= SAMPLE_ROWS;
                for hashes in df.columns()[0].u64()?.downcast_iter() {
                    rows.push(hashes.values());
                }
                if !is_sampled && rows.n_rows >= SAMPLE_ROWS && rows.has_few_keys(height) {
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

fn to_column(name: PlSmallStr, mask: Bitmap) -> Column {
    let mask = BooleanArray::new(ArrowDataType::Boolean, mask, None);
    BooleanChunked::with_chunk(name, mask).into_column()
}

/// The hashes and positions of rows, partitioned by hash.
struct HashedRows {
    n_rows: usize,
    /// Each value has the position in its low bits, and a part of the hash in the others.
    partitions: Vec<Vec<Vec<u64>>>,
    /// The number of bits for the position. If there are fewer than about 40 million rows, enough
    /// bits remain that different keys hardly ever have the same hash.
    row_bits: u32,
}

impl HashedRows {
    fn new(height: usize) -> Self {
        Self {
            n_rows: 0,
            partitions: vec![Vec::new(); 1 << PARTITION_BITS],
            row_bits: height.max(1).ilog2() + 1,
        }
    }

    fn push(&mut self, hashes: &[u64]) {
        for hash in hashes {
            let partition = &mut self.partitions[(hash >> (64 - PARTITION_BITS)) as usize];
            let hash = (hash << PARTITION_BITS) >> self.row_bits;
            let row = (hash << self.row_bits) | self.n_rows as u64;
            match partition.last_mut() {
                Some(block) if block.len() < BLOCK_ROWS => block.push(row),
                _ => {
                    let mut block = Vec::with_capacity(BLOCK_ROWS);
                    block.push(row);
                    partition.push(block);
                },
            }
            self.n_rows += 1;
        }
    }

    /// Estimates from the first rows whether most of all `height` rows have a duplicate.
    fn has_few_keys(&self, height: usize) -> bool {
        let has_same_hash = |a: &u64, b: &u64| a >> self.row_bits == b >> self.row_bits;
        let n_repeated: usize = RAYON.install(|| {
            let partitions = self.partitions.par_iter();
            partitions
                .map(|partition| {
                    let rows = sorted(partition);
                    let n_keys = rows.chunk_by(has_same_hash).count();
                    rows.len() - n_keys
                })
                .sum()
        });
        // With `k` keys that appear equally often, `n` rows have about `n * n / (2 * k)` pairs of
        // equal rows.
        let n_rows = self.n_rows as f64;
        let n_keys = n_rows * n_rows / (2.0 * n_repeated as f64);
        height as f64 / n_keys > MAX_ROWS_PER_KEY
    }

    /// Marks all rows whose hash is that of another row too.
    fn find_repeated(self) -> Bitmap {
        let repeated = AtomicBitmap::new(self.n_rows);
        let row_bits = self.row_bits;
        let row_mask = (1 << row_bits) - 1;
        RAYON.install(|| {
            self.partitions.into_par_iter().for_each(|partition| {
                let rows = sorted(&partition);
                drop(partition);
                for rows in rows.chunk_by(|a, b| a >> row_bits == b >> row_bits) {
                    if rows.len() > 1 {
                        let rows = rows.iter().map(|row| row & row_mask);
                        rows.for_each(|row| repeated.set(row as usize));
                    }
                }
            })
        });
        repeated.freeze()
    }
}

/// The rows of one partition, those with the same hash one after another.
fn sorted(partition: &[Vec<u64>]) -> Vec<u64> {
    let mut rows = partition.concat();
    rows.sort_unstable();
    rows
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
        assert_eq!(rows.n_rows, 5000);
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
