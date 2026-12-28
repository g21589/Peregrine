//! Rows in buckets by their keys, so that one bucket after another can be sorted.

use std::ops::Range;

use polars_utils::IdxSize;
use rayon::prelude::*;

use super::keys::{KeyBlocks, KeyLayout, KeyPart, PartRange, SortKey};

/// The numbers of buckets fit in a byte.
const MAX_BUCKETS: usize = 256;

/// How many rows to look at for every bucket.
pub const SAMPLES_PER_BUCKET: usize = 64;

/// So many rows, whose numbers fit in two bytes, are put in the order of their buckets at a time.
const ROWS_PER_PART: usize = 1 << 16;

/// The rows of some blocks, divided so that the keys of a bucket come before those of the next one.
/// Rows with equal keys are in the same bucket.
///
/// This takes two bytes for each row, a small part of what the sorted keys or row numbers take.
#[derive(Default)]
pub struct Buckets {
    /// The rows of every part, those of the first bucket first, as numbers within the part.
    rows: Vec<u16>,
    /// The first row of every part, and the number of all rows.
    offsets: Vec<usize>,
    /// For every part, how many of its rows are in the buckets before each one, and the number of
    /// its rows.
    starts: Vec<u32>,
    /// For every part, how many rows the parts before it have in each bucket. The last entries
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

    fn write_buckets(&self, keys: &[u128], buckets: &mut [u8]) {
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
fn find<T: Copy + Ord>(bounds: &[T; MAX_BUCKETS], num_bounds: usize, key: T) -> u8 {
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
    num.min(num_bounds) as u8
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
    pub fn write_buckets(&self, parts: &[KeyPart], buckets: &mut [u8]) {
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
fn order_rows(bucket_of: &[u8], rows: &mut [u16], counts: &mut [IdxSize], starts: &mut [u32]) {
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
    for (row, bucket) in bucket_of.iter().enumerate() {
        let next = &mut next[*bucket as usize];
        rows[*next as usize] = row as u16;
        *next += 1;
    }
}

impl Buckets {
    pub fn new(blocks: &impl KeyBlocks, splitter: &Splitter) -> Self {
        let num_buckets = splitter.num_buckets();
        let heights = blocks.heights();
        let num_rows: usize = heights.iter().sum();
        let num_parts: usize = heights.iter().map(|h| h.div_ceil(ROWS_PER_PART)).sum();
        let mut offsets = Vec::with_capacity(num_parts + 1);
        offsets.push(0);
        let mut rows = vec![0; num_rows];
        let mut starts = vec![0; num_parts * (num_buckets + 1)];
        let mut rows_before = vec![0 as IdxSize; (num_parts + 1) * num_buckets];
        let mut slices = Vec::with_capacity(heights.len());
        let mut rest = (
            rows.as_mut_slice(),
            starts.as_mut_slice(),
            &mut rows_before[num_buckets..],
        );
        for height in heights {
            let num_parts = height.div_ceil(ROWS_PER_PART);
            let (rows, starts, counts);
            (rows, rest.0) = rest.0.split_at_mut(height);
            (starts, rest.1) = rest.1.split_at_mut(num_parts * (num_buckets + 1));
            (counts, rest.2) = rest.2.split_at_mut(num_parts * num_buckets);
            slices.push((rows, starts, counts));
            for i in 0..num_parts {
                offsets
                    .push(offsets.last().unwrap() + ROWS_PER_PART.min(height - i * ROWS_PER_PART));
            }
        }
        slices
            .into_par_iter()
            .enumerate()
            .for_each(|(block, (rows, starts, counts))| {
                let mut bucket_of = vec![0; rows.len()];
                splitter.write_buckets(&blocks.parts(block), &mut bucket_of);
                (bucket_of.chunks(ROWS_PER_PART))
                    .zip(rows.chunks_mut(ROWS_PER_PART))
                    .zip(counts.chunks_mut(num_buckets))
                    .zip(starts.chunks_mut(num_buckets + 1))
                    .for_each(|(((bucket_of, rows), counts), starts)| {
                        order_rows(bucket_of, rows, counts, starts)
                    });
            });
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

    /// The numbers of some rows of a bucket, which are in the order of the input.
    pub fn rows(&self, bucket: usize, range: Range<usize>) -> Vec<IdxSize> {
        let before = |part: usize| self.rows_before[part * self.len() + bucket] as usize;
        let mut rows = Vec::with_capacity(range.len());
        let num_parts = self.offsets.len() - 1;
        // The parts up to the one that has the first row.
        let (mut part, mut end) = (0, num_parts);
        while part < end {
            let middle = (part + end) / 2;
            if before(middle + 1) <= range.start {
                part = middle + 1;
            } else {
                end = middle;
            }
        }
        let mut skip = range.start - before(part);
        while rows.len() < range.len() {
            let offset = self.offsets[part];
            let starts = &self.starts[part * (self.len() + 1) + bucket..][..2];
            let of_part = &self.rows[offset + starts[0] as usize..offset + starts[1] as usize];
            let of_part = of_part[skip..].iter().take(range.len() - rows.len());
            rows.extend(of_part.map(|row| (offset + *row as usize) as IdxSize));
            skip = 0;
            part += 1;
        }
        rows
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
        let heights = [100, 0, 1, 3 * ROWS_PER_PART + 5, ROWS_PER_PART];
        let num_rows = heights.iter().sum();
        let bucket_of: Vec<u8> = (0..num_rows).map(|i| (i * i % 11 % 5) as u8).collect();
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
            for range in [0..height / 3, height / 3..height, height / 2..height / 2] {
                assert_eq!(buckets.rows(bucket, range.clone()), rows[range]);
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
