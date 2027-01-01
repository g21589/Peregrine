//! Shifts the values of each row of a list or an array, without a Series for each row.

use std::ops::Range;

use polars_arrow::bitmap::BitmapBuilder;
use polars_core::prelude::*;

/// Moves the values of every row by `periods` within that row. Values that come from outside the
/// row are null. The rows follow each other and have all values.
///
/// This does the same as [`Series::shift`] on each row.
pub(super) fn shift_rows(
    values: &Series,
    rows: impl Iterator<Item = Range<usize>>,
    periods: i64,
) -> Series {
    let mut idx: Vec<IdxSize> = Vec::with_capacity(values.len());
    let mut validity = BitmapBuilder::with_capacity(values.len());
    let distance = usize::try_from(periods.unsigned_abs()).unwrap_or(usize::MAX);
    for row in rows {
        let n_null = distance.min(row.len());
        let n_kept = row.len() - n_null;
        if periods >= 0 {
            idx.extend(std::iter::repeat_n(0, n_null));
            validity.extend_constant(n_null, false);
            idx.extend((row.start..row.start + n_kept).map(|i| i as IdxSize));
            validity.extend_constant(n_kept, true);
        } else {
            idx.extend((row.end - n_kept..row.end).map(|i| i as IdxSize));
            validity.extend_constant(n_kept, true);
            idx.extend(std::iter::repeat_n(0, n_null));
            validity.extend_constant(n_null, false);
        }
    }
    debug_assert_eq!(idx.len(), values.len());
    let idx = IdxCa::from_vec_validity(PlSmallStr::EMPTY, idx, validity.into_opt_validity());
    // SAFETY: the values of a row are in bounds.
    unsafe { values.take_unchecked(&idx) }
}

/// Whether [`shift_rows`] supports the values of these rows.
pub(super) fn can_shift_rows(values: &DataType) -> bool {
    values.is_primitive_numeric()
        || values.is_temporal()
        || values.is_bool()
        || values.is_string()
        || values.is_binary()
}

#[cfg(all(test, feature = "diff", feature = "dtype-array"))]
mod tests {
    use polars_core::series::ops::NullBehavior;

    use crate::prelude::*;

    /// Lists of different lengths, some of them null, which start at some offset.
    fn lists() -> ListChunked {
        let rows = (0..40i32).map(|i| {
            let values = (0..i % 6).map(|j| (j != 3).then_some(i * i - 7 * j));
            (i % 7 != 5).then(|| Series::new(PlSmallStr::EMPTY, values.collect::<Vec<_>>()))
        });
        let ca: ListChunked = rows.collect();
        ca.slice((3, 30))
    }

    #[test]
    fn test_list_diff() {
        for dtype in [
            DataType::Int32,
            DataType::UInt8,
            DataType::UInt64,
            DataType::Float32,
            DataType::Date,
        ] {
            let inner = Box::new(dtype);
            let lists = lists().cast(&DataType::List(inner)).unwrap();
            let lists = lists.list().unwrap();
            for n in [-9, -2, -1, 0, 1, 2, 9, i64::MAX, i64::MIN + 1] {
                let actual = lists.lst_diff(n, NullBehavior::Ignore).unwrap();
                let expected: ListChunked = lists
                    .amortized_iter()
                    .map(|row| row.map(|s| diff(s.as_ref(), n, NullBehavior::Ignore).unwrap()))
                    .collect();
                assert_eq!(actual.dtype(), expected.dtype());
                assert!(actual.into_series().equals_missing(&expected.into_series()));
            }
        }
    }

    #[test]
    fn test_array_shift() {
        let values: Int32Chunked = (0..60).map(|i| (i % 11 != 4).then_some(i)).collect();
        let values = values.into_series();
        for dtype in [DataType::Int32, DataType::String, DataType::Date] {
            let values = values.cast(&dtype).unwrap();
            let shape = [ReshapeDimension::Infer, ReshapeDimension::new_dimension(4)];
            let arrays = values.reshape_array(&shape).unwrap().slice((2, 11));
            let arrays = arrays.array().unwrap();
            for n in [-5, -4, -1, 0, 1, 3, 4, 100] {
                let periods = Int64Chunked::full("n".into(), n, 1).into_series();
                let actual = arrays.array_shift(&periods).unwrap();
                let rows = arrays.amortized_iter().map(|row| row.unwrap().deep_clone());
                let expected: Vec<_> = rows.map(|row| row.shift(n)).collect();
                let actual = actual.array().unwrap();
                for (row, expected) in actual.amortized_iter().zip(expected) {
                    assert!(row.unwrap().deep_clone().equals_missing(&expected));
                }
            }
        }
    }
}
