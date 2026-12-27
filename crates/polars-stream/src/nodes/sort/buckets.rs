//! Rows in buckets by their keys, so that one bucket after another can be sorted.

use std::ops::Range;

use polars_utils::IdxSize;
use rayon::prelude::*;

use super::keys::{KeyBlocks, KeyLayout, KeyPart, PartRange, SortKey};

/// The numbers of buckets fit in a byte.
const MAX_BUCKETS: usize = 256;

/// How many rows to look at for every bucket.
pub const SAMPLES_PER_BUCKET: usize = 64;

/// The rows of some blocks, divided so that the keys of a bucket come before those of the next one.
/// Rows with equal keys are in the same bucket.
///
/// This takes a byte for each row, a small part of what the sorted keys or row numbers take.
#[derive(Default)]
pub struct Buckets {
    /// The bucket of every row.
    bucket_of: Vec<u8>,
    /// The number of the first row of every block, and the height.
    offsets: Vec<usize>,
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

impl Buckets {
    pub fn new(blocks: &impl KeyBlocks, splitter: &Splitter) -> Self {
        let num_buckets = splitter.num_buckets();
        let mut offsets = vec![0];
        for height in blocks.heights() {
            offsets.push(offsets.last().unwrap() + height);
        }
        let num_blocks = offsets.len() - 1;
        let mut bucket_of = vec![0; *offsets.last().unwrap()];
        let mut slices = Vec::with_capacity(num_blocks);
        let mut rest = bucket_of.as_mut_slice();
        for offsets in offsets.windows(2) {
            let slice;
            (slice, rest) = rest.split_at_mut(offsets[1] - offsets[0]);
            slices.push(slice);
        }
        let mut rows_before = vec![0 as IdxSize; (num_blocks + 1) * num_buckets];
        slices
            .into_par_iter()
            .zip(rows_before[num_buckets..].par_chunks_mut(num_buckets))
            .enumerate()
            .for_each(|(block, (buckets, counts))| {
                splitter.write_buckets(&blocks.parts(block), buckets);
                for bucket in buckets {
                    counts[*bucket as usize] += 1;
                }
            });
        for i in num_buckets..rows_before.len() {
            rows_before[i] += rows_before[i - num_buckets];
        }
        Self {
            is_constant: (0..num_buckets).map(|b| splitter.is_constant(b)).collect(),
            bucket_of,
            offsets,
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

    /// The bucket of every row.
    pub fn bucket_of_rows(&self) -> &[u8] {
        &self.bucket_of
    }

    /// The numbers of some rows of a bucket, which are in the order of the input.
    pub fn rows(&self, bucket: usize, range: Range<usize>) -> Vec<IdxSize> {
        let before = |block: usize| self.rows_before[block * self.len() + bucket] as usize;
        let mut rows = Vec::with_capacity(range.len());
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
        let mut skip = range.start - before(block);
        while rows.len() < range.len() {
            if before(block + 1) > before(block) {
                let offset = self.offsets[block];
                let buckets = &self.bucket_of[offset..self.offsets[block + 1]];
                find_bucket(buckets, bucket as u8, |i| {
                    if skip > 0 {
                        skip -= 1;
                        true
                    } else {
                        rows.push((offset + i) as IdxSize);
                        rows.len() < range.len()
                    }
                });
            }
            block += 1;
        }
        rows
    }
}

/// Calls the closure with the positions of a bucket until it returns `false`.
fn find_bucket(buckets: &[u8], bucket: u8, mut f: impl FnMut(usize) -> bool) {
    const LOW_BITS: u64 = u64::MAX / 255 * 127;
    let pattern = u64::MAX / 255 * bucket as u64;
    let (chunks, rest) = buckets.as_chunks::<32>();
    for (i, chunk) in chunks.iter().enumerate() {
        // Few chunks have any. The compiler vectorizes this.
        if !chunk.iter().fold(false, |found, b| found | (*b == bucket)) {
            continue;
        }
        for (j, word) in chunk.as_chunks::<8>().0.iter().enumerate() {
            let word = u64::from_le_bytes(*word) ^ pattern;
            // Sets the highest bit of the bytes that are zero.
            let mut found = !(((word & LOW_BITS) + LOW_BITS) | word | LOW_BITS);
            while found != 0 {
                if !f(32 * i + 8 * j + found.trailing_zeros() as usize / 8) {
                    return;
                }
                found &= found - 1;
            }
        }
    }
    let start = buckets.len() - rest.len();
    for (i, b) in rest.iter().enumerate() {
        if *b == bucket && !f(start + i) {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_find_bucket() {
        let buckets: Vec<u8> = (0..1000u32).map(|i| (i * i % 7) as u8 * 85).collect();
        for bucket in [0, 85, 170, 255, 3] {
            let expected: Vec<_> = (0..1000).filter(|i| buckets[*i] == bucket).collect();
            let mut found = Vec::new();
            find_bucket(&buckets, bucket, |i| {
                found.push(i);
                true
            });
            assert_eq!(found, expected);
        }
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
