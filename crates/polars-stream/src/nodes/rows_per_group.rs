//! Drops the rows that a group-by does not need because it reads only the first or last rows of
//! each group, as `group_by(...).head()` does.
//!
//! Each pipeline does this for its own morsels, so that a few rows too many are left. These do no
//! harm: the first and last rows of what is left are still those of the group.

use polars_arrow::array::builder::ShareStrategy;
use polars_core::frame::DataFrame;
use polars_core::frame::builder::DataFrameBuilder;
use polars_expr::groups::{Grouper, new_hash_grouper};
use polars_expr::hash_keys::{HashKeys, KeyEncoder};
use polars_utils::IdxSize;

use crate::hash_shuffle::split::rows_or_all;
use crate::morsel::MorselSeq;

/// The rows of each group that a group-by reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowsPerGroup {
    pub first: usize,
    pub last: usize,
}

impl RowsPerGroup {
    /// With more rows than this, there is not much to drop.
    pub const MAX: usize = 1 << 20;
}

/// With more groups, this starts anew, so that the groups take little memory.
const MAX_GROUPS: usize = 1 << 18;

/// The number of rows after which this first checks if it drops enough of them, unless there are
/// too many groups before that.
const MIN_CHECKED_ROWS: usize = 1 << 20;

/// The fewest rows to look for last rows that are not the last ones any more.
const MIN_COMPACTED_ROWS: usize = 1 << 14;

/// Rows of one morsel that can be among the last ones of their groups.
struct Held {
    seq: MorselSeq,
    df: DataFrame,
    groups: Vec<IdxSize>,
    /// Whether a row is among the first ones of its group. Empty if none of these are needed.
    is_first: Vec<bool>,
    bytes: usize,
}

/// Selects the rows of one pipeline.
pub struct RowSelector {
    limit: RowsPerGroup,
    grouper: Box<dyn Grouper>,
    /// How many of the first rows of each group there were.
    num_first: Vec<u32>,
    held: Vec<Held>,
    held_rows: usize,
    held_bytes: usize,
    max_held_bytes: usize,
    /// The number of held rows from which on to look for some to drop.
    compact_at: usize,
    rows_in: usize,
    rows_out: usize,
    check_at: usize,
    is_useful: bool,

    // These are only kept for their memory.
    groups: Vec<IdxSize>,
    all_rows: Vec<IdxSize>,
    is_first: Vec<bool>,
    num_last: Vec<u32>,
    selected: Vec<IdxSize>,
}

/// Copies some rows, so that the others do not stay in memory.
///
/// # Safety
/// The rows must be in-bounds.
unsafe fn copy_rows(df: &DataFrame, rows: &[IdxSize]) -> DataFrame {
    let mut builder = DataFrameBuilder::new(df.schema().clone());
    builder.reserve(rows.len());
    unsafe { builder.gather_extend(df, rows, ShareStrategy::Never) };
    builder.freeze()
}

/// Replaces `selected` by the rows that are the first ones, or the last ones given the number of
/// rows that follow for each group, which this updates.
fn select_last(
    groups: &[IdxSize],
    is_first: &[bool],
    limit: u32,
    num_last: &mut [u32],
    selected: &mut Vec<IdxSize>,
) {
    selected.clear();
    for (i, group) in groups.iter().enumerate().rev() {
        let num_last = &mut num_last[*group as usize];
        let is_last = *num_last < limit;
        *num_last += is_last as u32;
        if is_last || is_first.get(i).is_some_and(|is_first| *is_first) {
            selected.push(i as IdxSize);
        }
    }
    selected.reverse();
}

impl RowSelector {
    /// The keys have to be from this encoder.
    pub fn new(limit: RowsPerGroup, key_encoder: &KeyEncoder, max_held_bytes: usize) -> Self {
        assert!(limit.first.max(limit.last) <= RowsPerGroup::MAX);
        Self {
            limit,
            grouper: new_hash_grouper(key_encoder),
            num_first: Vec::new(),
            held: Vec::new(),
            held_rows: 0,
            held_bytes: 0,
            max_held_bytes,
            compact_at: MIN_COMPACTED_ROWS,
            rows_in: 0,
            rows_out: 0,
            check_at: MIN_CHECKED_ROWS,
            is_useful: true,
            groups: Vec::new(),
            all_rows: Vec::new(),
            is_first: Vec::new(),
            num_last: Vec::new(),
            selected: Vec::new(),
        }
    }

    /// If this is false, no rows are held, and the next ones need not be pushed.
    pub fn is_useful(&self) -> bool {
        self.is_useful
    }

    /// Adds the rows of a morsel, which have to be a single chunk, and moves those that are
    /// selected to `out`, in order. Some can be held until later.
    pub fn push(
        &mut self,
        seq: MorselSeq,
        df: &DataFrame,
        keys: &HashKeys,
        out: &mut Vec<(MorselSeq, DataFrame)>,
    ) {
        let height = df.height();
        self.rows_in += height;
        let all_rows = rows_or_all(None, &mut self.all_rows, height);
        self.groups.clear();
        // SAFETY: the rows are in-bounds.
        unsafe {
            (self.grouper).insert_keys_subset(keys, all_rows, Some(&mut self.groups));
        }
        // Keys with nulls are keys as well.
        assert_eq!(self.groups.len(), height);
        let num_groups = self.grouper.num_groups() as usize;

        self.selected.clear();
        self.is_first.clear();
        if self.limit.first > 0 {
            self.num_first.resize(num_groups, 0);
            for (i, group) in self.groups.iter().enumerate() {
                let num_first = &mut self.num_first[*group as usize];
                let is_first = *num_first < self.limit.first as u32;
                *num_first += is_first as u32;
                if self.limit.last > 0 {
                    self.is_first.push(is_first);
                } else if is_first {
                    self.selected.push(i as IdxSize);
                }
            }
        }

        if self.limit.last == 0 {
            if !self.selected.is_empty() {
                self.rows_out += self.selected.len();
                // SAFETY: the rows are in-bounds.
                out.push((seq, unsafe { copy_rows(df, &self.selected) }));
            }
        } else {
            self.num_last.clear();
            self.num_last.resize(num_groups, 0);
            select_last(
                &self.groups,
                &self.is_first,
                self.limit.last as u32,
                &mut self.num_last,
                &mut self.selected,
            );
            // SAFETY: the rows are in-bounds.
            let df = unsafe { copy_rows(df, &self.selected) };
            let bytes = df.estimated_size(false);
            let rows = || self.selected.iter().map(|i| *i as usize);
            let is_first = if self.is_first.is_empty() {
                Vec::new()
            } else {
                rows().map(|i| self.is_first[i]).collect()
            };
            self.held_rows += df.height();
            self.held_bytes += bytes;
            self.held.push(Held {
                seq,
                df,
                groups: rows().map(|i| self.groups[i]).collect(),
                is_first,
                bytes,
            });
            if self.held_rows >= self.compact_at || self.held_bytes > self.max_held_bytes {
                self.compact();
                if self.held_bytes > self.max_held_bytes / 2 {
                    self.flush(out);
                }
            }
        }

        if num_groups > MAX_GROUPS {
            self.flush(out);
            self.is_useful = self.drops_enough();
            self.grouper = self.grouper.new_empty();
            self.num_first.clear();
        } else if self.rows_in >= self.check_at {
            self.check_at = 2 * self.rows_in;
            if !self.drops_enough() {
                self.flush(out);
                self.is_useful = false;
            }
        }
    }

    fn drops_enough(&self) -> bool {
        self.rows_out + self.held_rows <= self.rows_in / 2
    }

    /// Drops the held rows that are not among the last ones of their groups any more.
    fn compact(&mut self) {
        self.num_last.clear();
        self.num_last.resize(self.grouper.num_groups() as usize, 0);
        for held in self.held.iter_mut().rev() {
            let limit = self.limit.last as u32;
            let selected = &mut self.selected;
            select_last(
                &held.groups,
                &held.is_first,
                limit,
                &mut self.num_last,
                selected,
            );
            if selected.len() == held.groups.len() {
                continue;
            }
            // SAFETY: the rows are in-bounds.
            held.df = unsafe { copy_rows(&held.df, selected) };
            held.bytes = held.df.estimated_size(false);
            for (to, from) in selected.iter().enumerate() {
                // The rows only move to the front.
                held.groups[to] = held.groups[*from as usize];
                if !held.is_first.is_empty() {
                    held.is_first[to] = held.is_first[*from as usize];
                }
            }
            held.groups.truncate(selected.len());
            held.is_first.truncate(selected.len());
        }
        self.held.retain(|held| held.df.height() > 0);
        self.held_rows = self.held.iter().map(|held| held.df.height()).sum();
        self.held_bytes = self.held.iter().map(|held| held.bytes).sum();
        self.compact_at = (2 * self.held_rows).max(MIN_COMPACTED_ROWS);
    }

    /// Moves the rows that are held to `out`.
    pub fn flush(&mut self, out: &mut Vec<(MorselSeq, DataFrame)>) {
        self.rows_out += self.held_rows;
        self.held_rows = 0;
        self.held_bytes = 0;
        self.compact_at = MIN_COMPACTED_ROWS;
        out.extend(self.held.drain(..).map(|held| (held.seq, held.df)));
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use polars_core::prelude::*;

    use super::*;

    /// The numbers of the rows that are left of morsels with these keys.
    fn select(limit: RowsPerGroup, max_held_bytes: usize, morsels: &[Vec<i64>]) -> Vec<usize> {
        let schema = Schema::from_iter([(PlSmallStr::from_static("key"), DataType::Int64)]);
        let encoder = KeyEncoder::new(Arc::new(schema), true, &[]);
        let mut selector = RowSelector::new(limit, &encoder, max_held_bytes);
        let mut out = Vec::new();
        let mut num_rows = 0;
        for (seq, keys) in morsels.iter().enumerate() {
            // Zero stands for null.
            let keys: Int64Chunked = keys.iter().map(|k| (*k != 0).then_some(*k)).collect();
            let keys = keys.with_name("key".into()).into_column();
            let height = keys.len();
            let rows: Vec<u64> = (num_rows..num_rows + height as u64).collect();
            num_rows += height as u64;
            let rows = Column::new("row".into(), rows);
            let df = DataFrame::new(height, vec![keys, rows]).unwrap();
            let seq = MorselSeq::new(seq as u64);
            if selector.is_useful() {
                let keys = df.select(["key"]).unwrap();
                let keys = encoder.hash_keys(&keys, PlRandomState::default(), true);
                selector.push(seq, &df, &keys, &mut out);
            } else {
                out.push((seq, df));
            }
        }
        selector.flush(&mut out);
        assert!(out.is_sorted_by_key(|(seq, _)| *seq));
        out.iter()
            .flat_map(|(_, df)| {
                let rows = df.column("row").unwrap().u64().unwrap().clone();
                rows.into_no_null_iter()
                    .map(|row| row as usize)
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    fn check(limit: RowsPerGroup, max_held_bytes: usize, morsels: &[Vec<i64>]) -> usize {
        let left = select(limit, max_held_bytes, morsels);
        assert!(left.is_sorted());
        let keys = morsels.concat();
        let mut expected: PlHashMap<i64, Vec<usize>> = PlHashMap::new();
        for (row, key) in keys.iter().enumerate() {
            expected.entry(*key).or_default().push(row);
        }
        let mut actual: PlHashMap<i64, Vec<usize>> = PlHashMap::new();
        for row in &left {
            actual.entry(keys[*row]).or_default().push(*row);
        }
        assert_eq!(actual.len(), expected.len());
        for (key, expected) in expected {
            let actual = &actual[&key];
            let ends = |rows: &[usize]| {
                let first = rows[..limit.first.min(rows.len())].to_vec();
                (
                    first,
                    rows[rows.len().saturating_sub(limit.last)..].to_vec(),
                )
            };
            assert_eq!(ends(actual), ends(&expected));
            // A slice from the end that starts before the group must still do so.
            assert!(actual.len() == expected.len() || actual.len() >= limit.first + limit.last);
        }
        left.len()
    }

    #[test]
    fn test_rows_per_group() {
        let few_groups: Vec<Vec<i64>> = (0..50_i64)
            .map(|m| (0..2_000).map(|i| (i * i + 7 * m) % 13).collect())
            .collect();
        let many_groups: Vec<Vec<i64>> = (0..8_i64)
            .map(|m| (0..100_000).map(|i| (m * 100_000 + i) / 2).collect())
            .collect();
        for (first, last) in [(1, 0), (3, 0), (0, 1), (0, 4), (2, 3)] {
            let limit = RowsPerGroup { first, last };
            for max_held_bytes in [0, 1 << 10, 1 << 24] {
                let left = check(limit, max_held_bytes, &few_groups);
                if max_held_bytes == 1 << 24 {
                    assert!(left < MIN_COMPACTED_ROWS);
                }
                check(limit, max_held_bytes, &many_groups);
            }
        }
        check(RowsPerGroup { first: 1, last: 0 }, 0, &[]);
    }
}
