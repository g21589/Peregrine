use polars_utils::itertools::Itertools;

use super::*;
use crate::chunked_array::ops::row_encode::_get_rows_encoded;

#[derive(Eq)]
struct CompareRow<'a> {
    idx: IdxSize,
    bytes: &'a [u8],
}

impl PartialEq for CompareRow<'_> {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.bytes == other.bytes
    }
}

impl Ord for CompareRow<'_> {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> Ordering {
        self.bytes.cmp(other.bytes)
    }
}

impl PartialOrd for CompareRow<'_> {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Return the indices of the bottom k elements.
///
/// Similar to .argsort() then .slice(0, k) but with a more efficient implementation.
pub fn _arg_bottom_k(
    k: usize,
    by_column: &[Column],
    sort_options: SortMultipleOptions,
) -> PolarsResult<NoNull<IdxCa>> {
    let sort_options = sort_options.expand_flags(by_column.len())?;

    // Don't go into row encoding.
    if by_column.len() == 1 && sort_options.limit.is_some() && !sort_options.maintain_order {
        return Ok(NoNull::new(by_column[0].arg_sort((&sort_options).into())));
    }

    let limit = IdxSize::try_from(k).unwrap_or(IdxSize::MAX);
    if let Some(idx) = arg_sort_packed_rows(by_column, &sort_options, Some(limit))? {
        return Ok(NoNull::new(idx));
    }

    let arr = _get_rows_encoded(
        by_column,
        &sort_options.descending,
        &sort_options.nulls_last,
    )?;
    let mut rows = arr
        .values_iter()
        .enumerate_idx()
        .map(|(idx, bytes)| CompareRow { idx, bytes })
        .collect::<Vec<_>>();

    let sorted = select_and_sort(&mut rows, k, &sort_options);
    let idx: NoNull<IdxCa> = sorted.iter().map(|cmp_row| cmp_row.idx).collect();
    Ok(idx)
}

/// Moves the smallest `k` rows to the front and sorts them.
fn select_and_sort<'a, T: Ord + Send>(
    rows: &'a mut [T],
    k: usize,
    sort_options: &SortMultipleOptions,
) -> &'a [T] {
    if k >= rows.len() {
        match (sort_options.multithreaded, sort_options.maintain_order) {
            (true, true) => RAYON.install(|| {
                rows.par_sort();
            }),
            (true, false) => RAYON.install(|| {
                rows.par_sort_unstable();
            }),
            (false, true) => rows.sort(),
            (false, false) => rows.sort_unstable(),
        }
        rows
    } else if sort_options.maintain_order {
        // todo: maybe there is some more efficient method, comparable to select_nth_unstable
        if sort_options.multithreaded {
            RAYON.install(|| {
                rows.par_sort();
            })
        } else {
            rows.sort();
        }
        &rows[..k]
    } else {
        // todo: possible multi threaded `select_nth_unstable`?
        let (lower, _el, _upper) = rows.select_nth_unstable(k);
        if sort_options.multithreaded {
            RAYON.install(|| {
                lower.par_sort_unstable();
            })
        } else {
            lower.sort_unstable();
        }
        &*lower
    }
}

/// Whether [`_arg_bottom_k`] keeps rows with equal values in order, and returns the first of them.
/// The options must be expanded and not have a limit.
pub fn is_arg_bottom_k_stable(
    dtypes: &[DataType],
    has_nulls: &[bool],
    options: &SortMultipleOptions,
) -> bool {
    options.maintain_order
        || crate::chunked_array::ops::row_encode::is_sort_layout_packed(dtypes, has_nulls, options)
}

/// A row that compares like a [`CompareRow`], given that the numbers of the groups have the order
/// of the encoded rows. The standard library sorts types of another size in another way, which
/// gives another order of equal rows.
#[derive(Eq)]
struct CompareGroup {
    idx: IdxSize,
    group: u64,
    _padding: usize,
}

const _: () = assert!(size_of::<CompareGroup>() == size_of::<CompareRow>());

impl PartialEq for CompareGroup {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.group == other.group
    }
}

impl Ord for CompareGroup {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> Ordering {
        self.group.cmp(&other.group)
    }
}

impl PartialOrd for CompareGroup {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// The rows that [`_arg_bottom_k`] returns if it is not stable. Takes a number for each row, where
/// equal rows have the same number and smaller ones a smaller number.
pub fn arg_bottom_k_of_groups(
    groups: impl Iterator<Item = u64>,
    k: usize,
    multithreaded: bool,
) -> Vec<IdxSize> {
    let mut rows: Vec<_> = groups
        .enumerate_idx()
        .map(|(idx, group)| CompareGroup {
            idx,
            group,
            _padding: 0,
        })
        .collect();
    let options = SortMultipleOptions::default().with_multithreaded(multithreaded);
    let sorted = select_and_sort(&mut rows, k, &options);
    sorted.iter().map(|row| row.idx).collect()
}
