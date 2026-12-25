use polars_arrow::array::View;
use polars_core::frame::DataFrame;
use polars_core::prelude::DataType;

/// The size from which on morsels are split, if their rows are wide. Every pipeline has several
/// morsels in memory.
const WIDE_MORSEL_BYTES: usize = 6 << 20;
/// Morsels do not get smaller than this for their size in bytes.
const MIN_WIDE_MORSEL_ROWS: usize = 10_000;

/// Splits `df` into morsels of about `ideal_morsel_size` rows, or fewer if `split_wide_rows` and
/// they take much memory.
pub(crate) fn split_to_morsels(
    df: &DataFrame,
    mut ideal_morsel_size: usize,
    split_wide_rows: bool,
    last_morsel: bool,
    last_morsel_pipelines: usize,
) -> impl Iterator<Item = DataFrame> + '_ {
    if split_wide_rows && df.height() > MIN_WIDE_MORSEL_ROWS {
        // The estimate leaves out the views of strings.
        let views = df
            .columns()
            .iter()
            .filter(|c| matches!(c.dtype(), DataType::String | DataType::Binary))
            .count();
        let row_bytes = df.estimated_size(false).div_ceil(df.height()) + size_of::<View>() * views;
        let row_bytes = row_bytes.max(1);
        let rows = (WIDE_MORSEL_BYTES / row_bytes).max(MIN_WIDE_MORSEL_ROWS);
        ideal_morsel_size = ideal_morsel_size.min(rows);
    }
    let mut n_morsels = if df.height() > 3 * ideal_morsel_size / 2 {
        // num_rows > (1.5 * ideal_morsel_size)
        (df.height() / ideal_morsel_size).max(2)
    } else {
        1
    };

    if last_morsel {
        n_morsels = n_morsels.max(last_morsel_pipelines);
    }

    let rows_per_morsel = df.height().div_ceil(n_morsels).max(1);

    (0..i64::try_from(df.height()).unwrap())
        .step_by(rows_per_morsel)
        .map(move |offset| df.slice((offset, rows_per_morsel)))
        .filter(|df| df.height() > 0)
}

#[cfg(test)]
mod tests {
    use polars_core::prelude::Column;

    use super::{DataFrame, split_to_morsels};

    fn heights(height: usize, ideal: usize, last: bool, pipelines: usize) -> Vec<usize> {
        let values: Vec<u32> = (0..height as u32).collect();
        let df = DataFrame::new(height, vec![Column::new("a".into(), values)]).unwrap();
        split_to_morsels(&df, ideal, false, last, pipelines)
            .map(|df| df.height())
            .collect()
    }

    #[test]
    fn test_split_to_morsels() {
        // up to 1.5 * ideal stays whole; above it, at least 2 morsels
        assert_eq!(heights(6, 4, false, 1), [6]);
        assert_eq!(heights(7, 4, false, 1), [4, 3]);
        assert_eq!(heights(100, 10, false, 1), [10; 10]);
        // the last morsel is spread over the pipelines, but never into fewer morsels
        assert_eq!(heights(6, 4, true, 3), [2, 2, 2]);
        assert_eq!(heights(10, 4, true, 1), [5, 5]);
        assert!(heights(0, 4, false, 1).is_empty());
    }

    #[test]
    fn test_split_wide_rows() {
        let heights = |width: usize, height: usize| -> Vec<usize> {
            let column = |i| Column::new(format!("{i}").into(), vec![0u64; height]);
            let df = DataFrame::new(height, (0..width).map(column).collect()).unwrap();
            split_to_morsels(&df, 100_000, true, false, 1)
                .map(|df| df.height())
                .collect()
        };
        assert_eq!(heights(4, 100_000), [100_000]);
        assert_eq!(heights(16, 100_000), [50_000; 2]);
        assert_eq!(heights(200, 30_000), [10_000; 3]);
        assert_eq!(heights(200, 9_000), [9_000]);
    }
}
