//! Rows in buckets by their keys, so that one bucket after another can be sorted.

use std::ops::Range;

use polars_ooc::{CompressedNumbers, RowRange, RowRun};
use polars_utils::IdxSize;
use rayon::prelude::*;

use super::keys::{KeyBlocks, KeyLayout, KeyPart, PartRange, SortKey};

/// With more buckets, a block would have few rows of each.
const MAX_BUCKETS: usize = 1024;

/// How many rows to look at for every bucket.
pub const SAMPLES_PER_BUCKET: usize = 64;

/// The rows of some blocks, divided so that the keys of a bucket come before those of the next one.
/// Rows with equal keys are in the same bucket.
///
/// This takes about 12 bits for each row, a small part of what the sorted keys or row
/// numbers take.
#[derive(Default)]
pub struct Buckets {
    /// The rows of each block, those of the first bucket first. To the number of the row in the block,
    /// this adds the height of the block for every bucket before the one of the row, so that the sums
    /// go up. Empty if the rows are not needed any more.
    rows: Vec<CompressedNumbers>,
    /// The first row of every block, and the number of all rows.
    offsets: Vec<usize>,
    /// For every block, how many of its rows are in the buckets before each one, and the number of
    /// its rows.
    starts: Vec<u32>,
    /// For every block, how many rows the blocks before it have in each bucket. The last entries
    /// are the sizes of the buckets.
    rows_before: Vec<IdxSize>,
    /// Whether all rows of a bucket have the same keys.
    is_constant: Vec<bool>,
}

/// The smallest packed keys of all buckets but the first.
struct Bounds {
    keys: Vec<u128>,
    /// The same if they have no more bits. This is faster to search.
    short_keys: Option<Vec<u64>>,
}

impl Bounds {
    fn new(mut sample: Vec<u128>, num_bits: u32, max_buckets: usize) -> Self {
        sample.sort_unstable();
        let mut num_quantiles = max_buckets.clamp(1, MAX_BUCKETS) - 1;
        let keys = loop {
            let mut keys = Vec::with_capacity(2 * num_quantiles);
            let mut last = None;
            for i in 1..=num_quantiles {
                let Some(key) = sample.get(i * sample.len() / (num_quantiles + 1)) else {
                    break;
                };
                keys.push(*key);
                if last == Some(*key) {
                    // Many rows have this key, so it gets a bucket.
                    keys.extend(key.checked_add(1));
                }
                last = Some(*key);
            }
            // A key that was added can be greater than the next one.
            keys.sort_unstable();
            keys.dedup();
            if keys.len() < MAX_BUCKETS {
                break keys;
            }
            num_quantiles /= 2;
        };
        let short_keys = (num_bits <= 64)
            .then(|| {
                keys.iter()
                    .map(|key| u64::try_from(*key))
                    .collect::<Result<_, _>>()
            })
            .and_then(Result::ok);
        Self { keys, short_keys }
    }

    fn write_buckets(&self, keys: &[u128], buckets: &mut [u16]) {
        if let Some(bounds) = &self.short_keys {
            let bounds = padded(bounds, u64::MAX);
            let keys = keys.iter().map(|key| *key as u64);
            for (key, bucket) in keys.zip(buckets) {
                *bucket = find(&bounds, self.keys.len(), key);
            }
        } else {
            let bounds = padded(&self.keys, u128::MAX);
            for (key, bucket) in keys.iter().zip(buckets) {
                *bucket = find(&bounds, self.keys.len(), *key);
            }
        }
    }
}

fn padded<T: Copy>(bounds: &[T], value: T) -> [T; MAX_BUCKETS] {
    let mut out = [value; MAX_BUCKETS];
    out[..bounds.len()].copy_from_slice(bounds);
    out
}

/// The number of bounds that are not greater than the key.
#[inline(always)]
fn find<T: Copy + Ord>(bounds: &[T; MAX_BUCKETS], num_bounds: usize, key: T) -> u16 {
    let mut num = 0;
    let mut step = MAX_BUCKETS / 2;
    while step > 0 {
        num += if bounds[(num + step - 1) % MAX_BUCKETS] <= key {
            step
        } else {
            0
        };
        step /= 2;
    }
    num.min(num_bounds) as u16
}

/// Tells the bucket of a row from its keys.
pub struct Splitter {
    layout: KeyLayout,
    bounds: Bounds,
}

impl Splitter {
    /// Gets the ranges of all parts with the sort key that each belongs to, and the keys of some
    /// rows.
    pub fn new(
        ranges: &[(&PartRange, &SortKey)],
        sample: &[KeyPart],
        sample_len: usize,
        max_buckets: usize,
    ) -> Self {
        let layout = KeyLayout::new(ranges.iter().copied(), 128);
        let sample = layout.pack(sample, sample_len);
        let bounds = Bounds::new(sample, layout.num_bits(), max_buckets);
        Self { layout, bounds }
    }

    pub fn num_buckets(&self) -> usize {
        self.bounds.keys.len() + 1
    }

    /// Writes the bucket of every row to `buckets`.
    pub fn write_buckets(&self, parts: &[KeyPart], buckets: &mut [u16]) {
        let keys = self.layout.pack(parts, buckets.len());
        self.bounds.write_buckets(&keys, buckets);
    }

    /// Whether all rows of the bucket have the same keys.
    pub fn is_constant(&self, bucket: usize) -> bool {
        let keys = &self.bounds.keys;
        self.layout.is_complete()
            && match (bucket.checked_sub(1), keys.get(bucket)) {
                (Some(i), Some(next)) => keys[i].checked_add(1) == Some(*next),
                (None, Some(next)) => *next <= 1,
                (_, None) => false,
            }
    }
}

/// Puts the numbers of the rows, given the bucket of each, in the order of the buckets. Writes the
/// number of rows in each bucket to `counts`, and where they start to `starts`.
fn order_rows(bucket_of: &[u16], counts: &mut [IdxSize], starts: &mut [u32]) -> CompressedNumbers {
    let mut next = [0u32; MAX_BUCKETS];
    for bucket in bucket_of {
        next[*bucket as usize] += 1;
    }
    let mut start = 0;
    for (bucket, count) in counts.iter_mut().enumerate() {
        *count = next[bucket] as IdxSize;
        starts[bucket] = start;
        start += next[bucket];
        next[bucket] = starts[bucket];
    }
    *starts.last_mut().unwrap() = start;
    let mut rows = vec![0; bucket_of.len()];
    for (row, bucket) in bucket_of.iter().enumerate() {
        let next = &mut next[*bucket as usize];
        rows[*next as usize] = (*bucket as usize * bucket_of.len() + row) as u64;
        *next += 1;
    }
    CompressedNumbers::new(&rows)
}

impl Buckets {
    pub fn new(blocks: &impl KeyBlocks, splitter: &Splitter) -> Self {
        let num_buckets = splitter.num_buckets();
        let mut offsets = vec![0];
        for height in blocks.heights() {
            offsets.push(offsets.last().unwrap() + height);
        }
        let num_blocks = offsets.len() - 1;
        let mut starts = vec![0; num_blocks * (num_buckets + 1)];
        let mut rows_before = vec![0 as IdxSize; (num_blocks + 1) * num_buckets];
        let rows = (starts.par_chunks_mut(num_buckets + 1))
            .zip(rows_before[num_buckets..].par_chunks_mut(num_buckets))
            .enumerate()
            .map(|(block, (starts, counts))| {
                let mut bucket_of = vec![0; offsets[block + 1] - offsets[block]];
                splitter.write_buckets(&blocks.parts(block), &mut bucket_of);
                order_rows(&bucket_of, counts, starts)
            })
            .collect();
        for i in num_buckets..rows_before.len() {
            rows_before[i] += rows_before[i - num_buckets];
        }
        Self {
            is_constant: (0..num_buckets).map(|b| splitter.is_constant(b)).collect(),
            rows,
            offsets,
            starts,
            rows_before,
        }
    }

    pub fn len(&self) -> usize {
        self.is_constant.len()
    }

    /// The number of rows of a bucket.
    pub fn height(&self, bucket: usize) -> usize {
        self.rows_before[self.rows_before.len() - self.len() + bucket] as usize
    }

    /// Whether all rows of the bucket have the same keys.
    pub fn is_constant(&self, bucket: usize) -> bool {
        self.is_constant[bucket]
    }

    /// Calls `f` with the numbers that rows of a bucket have in the order of the buckets in their
    /// block, for each block that has some of these.
    fn for_each_block(
        &self,
        bucket: usize,
        range: Range<usize>,
        mut f: impl FnMut(usize, Range<usize>),
    ) {
        let before = |block: usize| self.rows_before[block * self.len() + bucket] as usize;
        let num_blocks = self.offsets.len() - 1;
        // The blocks up to the one that has the first row.
        let (mut block, mut end) = (0, num_blocks);
        while block < end {
            let middle = (block + end) / 2;
            if before(middle + 1) <= range.start {
                block = middle + 1;
            } else {
                end = middle;
            }
        }
        let mut next = range.start;
        while next < range.end {
            let start = self.starts(block)[bucket] as usize;
            let places = start + next - before(block)
                ..start + range.end.min(before(block + 1)) - before(block);
            next += places.len();
            if !places.is_empty() {
                f(block, places);
            }
            block += 1;
        }
    }

    /// How many rows of a block are in the buckets before each one, and the number of its rows.
    fn starts(&self, block: usize) -> &[u32] {
        &self.starts[block * (self.len() + 1)..][..self.len() + 1]
    }

    /// Calls `f` with the numbers in their block of some rows of a bucket, some at a time. These are
    /// in the order of the input.
    fn for_each_row(
        &self,
        bucket: usize,
        range: Range<usize>,
        mut f: impl FnMut(usize, &mut dyn Iterator<Item = usize>),
    ) {
        self.for_each_block(bucket, range, |block, places| {
            let height = self.offsets[block + 1] - self.offsets[block];
            let base = (bucket * height) as u64;
            self.rows[block].for_each(places, |rows| {
                f(block, &mut rows.iter().map(|row| (row - base) as usize))
            });
        });
    }

    /// The numbers of some rows of a bucket, which are in the order of the input.
    pub fn rows(&self, bucket: usize, range: Range<usize>) -> Vec<IdxSize> {
        let mut out = Vec::with_capacity(range.len());
        self.for_each_row(bucket, range, |block, rows| {
            let offset = self.offsets[block];
            out.extend(rows.map(|row| (offset + row) as IdxSize));
        });
        out
    }

    /// The same as numbers within their blocks.
    pub fn rows_of_blocks(&self, bucket: usize, range: Range<usize>) -> (Vec<u32>, Vec<RowRun>) {
        let mut out = Vec::with_capacity(range.len());
        let mut runs: Vec<RowRun> = Vec::new();
        self.for_each_row(bucket, range, |block, rows| {
            out.extend(rows.map(|row| row as u32));
            let (chunk, end) = (block as u32, out.len() as u32);
            match runs.last_mut() {
                Some(run) if run.chunk == chunk => run.end = end,
                _ => runs.push(RowRun { chunk, end }),
            }
        });
        (out, runs)
    }

    /// Where these rows are in the parts that start with the bucket `first`, if [`order`](Self::order)
    /// is used to divide the blocks.
    pub fn places(&self, bucket: usize, range: Range<usize>, first: usize) -> Vec<RowRange> {
        let mut out = Vec::new();
        self.for_each_block(bucket, range, |block, places| {
            let start = self.starts(block)[first];
            out.push(RowRange {
                chunk: block as u32,
                start: places.start as u32 - start,
                end: places.end as u32 - start,
            })
        });
        out
    }

    /// The rows of a block in the order of their buckets, and where those of each part end, which
    /// has so many buckets.
    pub fn order(&self, block: usize, buckets_per_part: usize) -> (Vec<u32>, Vec<usize>) {
        let starts = self.starts(block);
        let height = (self.offsets[block + 1] - self.offsets[block]) as u64;
        let mut rows = Vec::with_capacity(height as usize);
        for bucket in 0..self.len() {
            let places = starts[bucket] as usize..starts[bucket + 1] as usize;
            let base = bucket as u64 * height;
            self.rows[block].for_each(places, |numbers| {
                rows.extend(numbers.iter().map(|number| (number - base) as u32));
            });
        }
        let ends = starts[1..].chunks(buckets_per_part);
        let ends = ends.map(|ends| *ends.last().unwrap() as usize);
        (rows, ends.collect())
    }

    /// The bytes that are needed to know which rows of a block are in which bucket.
    pub fn size_of_rows(&self, block: usize) -> usize {
        self.rows[block].size()
    }

    /// After this, only places can be read.
    pub fn forget_rows(&mut self) {
        self.rows = Vec::new();
    }
}

#[cfg(test)]
mod tests {
    use polars_core::prelude::{IntoColumn, NamedFrom, Series};

    use super::*;

    struct Blocks {
        heights: Vec<usize>,
        keys: Vec<i64>,
    }

    impl KeyBlocks for Blocks {
        fn heights(&self) -> Vec<usize> {
            self.heights.clone()
        }

        fn parts(&self, block: usize) -> Vec<KeyPart> {
            let start = self.heights[..block].iter().sum::<usize>();
            let keys = &self.keys[start..start + self.heights[block]];
            let mut parts = Vec::new();
            KeyPart::from_column(&Series::new("a".into(), keys).into_column(), &mut parts);
            parts
        }
    }

    #[test]
    fn test_rows() {
        let heights = [100, 0, 1, 200_005, 70_000];
        let num_rows = heights.iter().sum();
        let bucket_of: Vec<u16> = (0..num_rows).map(|i| (i * i % 11 % 5) as u16).collect();
        let blocks = Blocks {
            heights: heights.to_vec(),
            keys: bucket_of.iter().map(|b| 2 * *b as i64 + 7).collect(),
        };
        let keys = [SortKey {
            name: "a".into(),
            descending: false,
            nulls_last: false,
        }];
        let all = Series::new("a".into(), &blocks.keys).into_column();
        let mut parts = Vec::new();
        KeyPart::from_column(&all, &mut parts);
        let ranges = [(&PartRange::of(&parts[0]), &keys[0])];
        let splitter = Splitter::new(&ranges, &parts, num_rows, 5);
        let buckets = Buckets::new(&blocks, &splitter);
        assert_eq!(buckets.len(), splitter.num_buckets());
        let mut all = Vec::new();
        for bucket in 0..buckets.len() {
            let height = buckets.height(bucket);
            let rows = buckets.rows(bucket, 0..height);
            assert!(rows.is_sorted() && rows.len() == height);
            for range in [
                0..height / 3,
                height / 3..height,
                height / 2..height / 2,
                0..height,
            ] {
                let rows = &rows[range.clone()];
                assert_eq!(buckets.rows(bucket, range.clone()), rows);
                let (numbers, runs) = buckets.rows_of_blocks(bucket, range.clone());
                let mut numbers = numbers.into_iter();
                let mut of_runs = Vec::new();
                for run in runs {
                    let offset = buckets.offsets[run.chunk as usize];
                    let len = run.end as usize - of_runs.len();
                    of_runs.extend(
                        numbers
                            .by_ref()
                            .take(len)
                            .map(|i| (offset + i as usize) as IdxSize),
                    );
                }
                assert_eq!(of_runs, rows);
                // Parts of two buckets.
                let places = buckets.places(bucket, range, bucket / 2 * 2);
                let of_places = places.iter().flat_map(|range| {
                    let (order, ends) = buckets.order(range.chunk as usize, 2);
                    let start = if bucket < 2 { 0 } else { ends[bucket / 2 - 1] };
                    let offset = buckets.offsets[range.chunk as usize];
                    let rows =
                        order[start + range.start as usize..start + range.end as usize].to_vec();
                    rows.into_iter()
                        .map(move |row| (offset + row as usize) as IdxSize)
                });
                assert_eq!(of_places.collect::<Vec<_>>(), rows);
            }
            all.extend(rows);
        }
        assert!(all.is_sorted_by_key(|row| bucket_of[*row as usize]));
        all.sort_unstable();
        assert!(all.into_iter().eq(0..num_rows as IdxSize));
    }

    #[test]
    fn test_bounds() {
        for (sample, num_bits) in [
            ((0..10_000).collect::<Vec<u128>>(), 20),
            (vec![5; 1000], 128),
            ((0..10_000).map(|i| i % 200).collect(), 8),
            ((0..10_000).map(|i| (i % 3) << 90).collect(), 92),
            (vec![], 3),
            (vec![u128::MAX; 9], 128),
            (vec![u64::MAX as u128; 9], 64),
        ] {
            let bounds = Bounds::new(sample.clone(), num_bits, MAX_BUCKETS);
            assert!(bounds.keys.len() < MAX_BUCKETS);
            let mut buckets = vec![0; sample.len()];
            bounds.write_buckets(&sample, &mut buckets);
            for (key, bucket) in sample.iter().zip(buckets) {
                let expected = bounds.keys.iter().filter(|bound| *bound <= key).count();
                assert_eq!(bucket as usize, expected);
            }
        }
    }
}
