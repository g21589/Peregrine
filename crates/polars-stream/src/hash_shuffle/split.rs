use std::sync::OnceLock;

use polars_arrow::bitmap::Bitmap;
use polars_core::prelude::{ChunkedArray, Column, DataType};
use polars_core::with_match_physical_integer_polars_type;
use polars_error::PolarsResult;
use polars_expr::hash_keys::{HashKeys, KeyRange};
use polars_utils::IdxSize;
use polars_utils::hashing::HashPartitioner;

/// Row indices grouped by partition: one array, increasing within each group (first/last rely on
/// it), and one more offset into it than there are groups.
pub struct SplitRows {
    idxs: Vec<IdxSize>,
    offsets: Vec<IdxSize>,
}

impl SplitRows {
    /// The rows of partition `p`, in increasing order.
    pub fn partition(&self, p: usize) -> &[IdxSize] {
        &self.idxs[self.offsets[p] as usize..self.offsets[p + 1] as usize]
    }

    /// The number of rows in all partitions.
    pub fn len(&self) -> usize {
        self.idxs.len()
    }
}

/// Where `split` puts the rows without a hash: those with a null key, unless nulls are valid keys.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum NullRows {
    /// They go to partition 0.
    FirstPartition,
    /// They are left out.
    Skip,
    /// They form one more group after the last partition, which is there even when empty.
    Separate,
}

/// The validity of `keys`, if some rows have no hash: those with a null key, unless nulls are
/// valid keys.
pub fn unhashed_validity(keys: &HashKeys) -> Option<&Bitmap> {
    if keys.null_is_valid() {
        return None;
    }
    keys.validity().filter(|v| v.unset_bits() > 0)
}

/// Groups the rows of `keys` (only those set in `mask`, if given) by partition: one pass for the
/// partitions and counts, a prefix sum, one pass placing the indices. Rows without a hash go
/// where `nulls` says. `None` with one partition, no mask and no rows left out or separated: all
/// rows, nothing computed.
pub fn split(
    keys: &HashKeys,
    mask: Option<&Bitmap>,
    partitioner: &HashPartitioner,
    nulls: NullRows,
) -> Option<SplitRows> {
    let num_partitions = partitioner.num_partitions();
    if let Some(mask) = mask {
        assert_eq!(mask.len(), keys.len());
    }

    let unhashed = unhashed_validity(keys);
    let hashed_mask;
    let mut mask = mask;
    if nulls == NullRows::Skip
        && let Some(validity) = unhashed
    {
        hashed_mask = mask.map_or_else(|| validity.clone(), |m| m & validity);
        mask = Some(&hashed_mask);
    }

    let separate = nulls == NullRows::Separate;
    if num_partitions == 1 && !(separate && unhashed.is_some()) {
        let mask = mask?;
        let idxs: Vec<IdxSize> = mask.true_idx_iter().map(|i| i as IdxSize).collect();
        let mut offsets = vec![0, idxs.len() as IdxSize];
        if separate {
            offsets.push(idxs.len() as IdxSize);
        }
        return Some(SplitRows { idxs, offsets });
    }

    let mut partitions = Vec::new();
    keys.gen_partitions(partitioner, &mut partitions, !separate);
    if separate && unhashed.is_some() {
        // `gen_partitions` gives the rows without a hash `IdxSize::MAX`.
        for p in &mut partitions {
            if *p == IdxSize::MAX {
                *p = num_partitions as IdxSize;
            }
        }
    }
    // SAFETY: there is one partition per row, and the mask has one bit per row.
    let in_mask = |i: usize| mask.is_none_or(|m| unsafe { m.get_bit_unchecked(i) });
    let num_groups = num_partitions + usize::from(separate);
    // SAFETY: the partitioner gives partitions below `num_partitions`, and the rows without a hash
    // are below `num_groups`.
    Some(unsafe { group_rows(&partitions, num_groups, in_mask) })
}

/// `rows`, or else the first `len` row indices, from `all_rows`.
pub fn rows_or_all<'a>(
    rows: Option<&'a [IdxSize]>,
    all_rows: &'a mut Vec<IdxSize>,
    len: usize,
) -> &'a [IdxSize] {
    match rows {
        Some(rows) => rows,
        None => {
            if all_rows.len() < len {
                all_rows.extend(all_rows.len() as IdxSize..len as IdxSize);
            }
            &all_rows[..len]
        },
    }
}

impl SplitRows {
    /// Groups rows `0..num_rows` by partition, where row `i` is in partition `partition_of(i)`
    /// and partition `p` has `counts[p]` rows.
    ///
    /// # Safety
    /// Every `partition_of(i)` is below `counts.len()` and `counts` holds the exact counts.
    pub unsafe fn from_counts(
        counts: &[IdxSize],
        num_rows: usize,
        partition_of: impl Fn(usize) -> IdxSize,
    ) -> Self {
        let mut offsets = Vec::with_capacity(counts.len() + 1);
        offsets.push(0);
        let mut total = 0;
        for count in counts {
            total += *count;
            offsets.push(total);
        }
        debug_assert_eq!(total as usize, num_rows);
        // SAFETY: guaranteed by the caller.
        unsafe { place_rows(offsets, (0..num_rows).map(|i| (i, partition_of(i)))) }
    }
}

/// Groups the rows by partition, where row `i` is in partition `partitions[i]`.
///
/// # Safety
/// Every partition is below `num_partitions`.
unsafe fn group_rows(
    partitions: &[IdxSize],
    num_partitions: usize,
    in_mask: impl Fn(usize) -> bool,
) -> SplitRows {
    let mut offsets: Vec<IdxSize> = vec![0; num_partitions + 1];
    for (i, p) in partitions.iter().enumerate() {
        if in_mask(i) {
            debug_assert!((*p as usize) < num_partitions);
            // SAFETY: guaranteed by the caller.
            unsafe { *offsets.get_unchecked_mut(*p as usize + 1) += 1 };
        }
    }
    let mut total = 0;
    for offset in &mut offsets {
        total += *offset;
        *offset = total;
    }
    let rows = partitions
        .iter()
        .enumerate()
        .filter(|(i, _)| in_mask(*i))
        .map(|(i, p)| (i, *p));
    // SAFETY: the partitions are in bounds, and the offsets count the rows in the mask.
    unsafe { place_rows(offsets, rows) }
}

/// Puts each row index at the next free place of its partition.
///
/// # Safety
/// The partitions are below `offsets.len() - 1`, and `offsets` holds the prefix sums of the
/// number of `rows` of each partition, starting at 0.
unsafe fn place_rows(
    offsets: Vec<IdxSize>,
    rows: impl Iterator<Item = (usize, IdxSize)>,
) -> SplitRows {
    let num_partitions = offsets.len() - 1;
    let mut next = offsets[..num_partitions].to_vec();
    let mut idxs: Vec<IdxSize> = vec![0; offsets[num_partitions] as usize];
    for (i, p) in rows {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let pos = next.get_unchecked_mut(p as usize);
            *idxs.get_unchecked_mut(*pos as usize) = i as IdxSize;
            *pos += 1;
        }
    }
    SplitRows { idxs, offsets }
}

/// Divides the values of an integer column by their size. The values of a partition are then in a
/// smaller range, so that they can be stored in fewer bits, and no hash is needed.
struct RangePartitioner {
    min: i128,
    /// The number of partitions for a step of 1, as a fraction of 2^64.
    partitions_per_value: u64,
}

impl RangePartitioner {
    /// Returns `None` if the partitions of these values would differ much in size. All values of
    /// the column have to be in `range`.
    fn new(sample: &Column, range: KeyRange, num_partitions: usize) -> Option<Self> {
        let (min, max) = range?;
        let width = (max - min) as u128 + 1;
        if width <= num_partitions as u128 || width > 1 << 64 {
            return None;
        }
        let partitions_per_value = ((num_partitions as u128) << 64) / width;
        let this = Self {
            min,
            partitions_per_value: partitions_per_value as u64,
        };
        let mut counts = vec![0; num_partitions];
        for p in this.partitions(sample)? {
            counts[p as usize] += 1;
        }
        let mean = sample.len() / num_partitions;
        let is_even = mean >= 8 && counts.iter().all(|count| *count <= 3 * mean);
        is_even.then_some(this)
    }

    /// The partition of every row. Rows without a value are in the first one.
    fn partitions(&self, values: &Column) -> Option<Vec<IdxSize>> {
        let values = values.to_physical_repr();
        if !values.dtype().is_integer() || matches!(values.dtype(), DataType::UInt128) {
            return None;
        }
        let mut partitions = Vec::with_capacity(values.len());
        with_match_physical_integer_polars_type!(values.dtype(), |$T| {
            let ca: &ChunkedArray<$T> = values.as_materialized_series().as_ref().as_ref();
            for arr in ca.downcast_iter() {
                // A slot without a value can hold any number, so it can be out of range.
                partitions.extend(arr.values().iter().map(|v| {
                    let offset = (*v as i128).wrapping_sub(self.min) as u64;
                    ((offset as u128 * self.partitions_per_value as u128) >> 64) as IdxSize
                }));
            }
        });
        if values.has_nulls() {
            let validity = values.as_materialized_series().rechunk_validity()?;
            for (p, is_valid) in partitions.iter_mut().zip(validity.iter()) {
                *p = if is_valid { *p } else { 0 };
            }
        }
        Some(partitions)
    }
}

/// Divides the rows into partitions, so that rows with the same keys are in the same one. Rows
/// with a null key are in the first one, unless nulls are valid keys.
pub struct RowPartitioner {
    hash: HashPartitioner,
    /// The range of the only key.
    range: KeyRange,
    /// Set by the first rows. `None` if the partitions depend on the hashes.
    by_range: OnceLock<Option<RangePartitioner>>,
}

impl RowPartitioner {
    /// `ranges` holds an inclusive value range per key, or is empty.
    pub fn new(num_partitions: usize, ranges: &[KeyRange]) -> Self {
        Self {
            hash: HashPartitioner::new(num_partitions, 0),
            range: match ranges {
                [range] => *range,
                _ => None,
            },
            by_range: OnceLock::new(),
        }
    }

    pub fn num_partitions(&self) -> usize {
        self.hash.num_partitions()
    }

    /// `hash_keys` is only called if it is needed.
    pub fn split(
        &self,
        keys: &[Column],
        hash_keys: impl FnOnce() -> PolarsResult<HashKeys>,
    ) -> PolarsResult<SplitRows> {
        let num_partitions = self.num_partitions();
        assert!(num_partitions > 1);
        let by_range = self
            .by_range
            .get_or_init(|| RangePartitioner::new(&keys[0], self.range, num_partitions));
        if let Some(by_range) = by_range {
            let partitions = by_range.partitions(&keys[0]).expect("the type is known");
            // SAFETY: the partitions are smaller, as the values are in the range.
            return Ok(unsafe { group_rows(&partitions, num_partitions, |_| true) });
        }
        let split = split(&hash_keys()?, None, &self.hash, NullRows::FirstPartition);
        Ok(split.expect("there are several partitions"))
    }
}

#[cfg(test)]
mod tests {
    use polars_core::prelude::*;

    use super::*;

    #[test]
    fn partitions_by_range() {
        let values: Vec<_> = (0..1 << 14)
            .map(|i| (i * 7919) % (1 << 14) - (1 << 13))
            .collect();
        let column = Column::new("a".into(), values.clone());
        let by_range =
            RangePartitioner::new(&column, Some((-(1 << 13), (1 << 13) - 1)), 16).unwrap();
        let partitions = by_range.partitions(&column).unwrap();
        for (value, partition) in values.iter().zip(partitions) {
            assert_eq!((value + (1 << 13)) >> 10, partition as i32);
        }

        let nulls = Column::new("a".into(), [Some((1 << 13) - 1), None, Some(-(1 << 13))]);
        assert_eq!(by_range.partitions(&nulls).unwrap(), [15, 0, 0]);

        // Most of the values are in one partition.
        assert!(RangePartitioner::new(&column, Some((-(1 << 13), 1 << 40)), 16).is_none());
        // The whole range of the type.
        let values: Vec<_> = (0..1000u64)
            .map(|i| i << 54 | i)
            .map(|v| v as i64)
            .collect();
        let column = Column::new("a".into(), values);
        let range = Some((i64::MIN as i128, i64::MAX as i128));
        let by_range = RangePartitioner::new(&column, range, 16).unwrap();
        let ends = Column::new("a".into(), [i64::MIN, -1, 0, i64::MAX]);
        assert_eq!(by_range.partitions(&ends).unwrap(), [0, 7, 8, 15]);
    }
}
