use polars_arrow::array::View;
use polars_core::frame::DataFrame;
use polars_core::prelude::DataType;

/// Estimates the bytes that `df` takes up, including the views of strings and binary values,
/// which `DataFrame::estimated_size` leaves out.
pub fn size_in_memory(df: &DataFrame) -> usize {
    let views = df
        .columns()
        .iter()
        .filter(|c| matches!(c.dtype(), DataType::String | DataType::Binary))
        .count();
    df.estimated_size(false) + views * df.height() * size_of::<View>()
}
