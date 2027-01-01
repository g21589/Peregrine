use polars_core::prelude::*;
use polars_core::series::ops::NullBehavior;

/// The values in a type that has room for negative differences.
pub fn with_signed_difference(s: &Series) -> PolarsResult<Series> {
    use DataType::*;
    Ok(match s.dtype() {
        UInt8 => s.cast(&Int16)?,
        UInt16 => s.cast(&Int32)?,
        UInt32 | UInt64 => s.cast(&Int64)?,
        _ => s.clone(),
    })
}

pub fn diff(s: &Series, n: i64, null_behavior: NullBehavior) -> PolarsResult<Series> {
    let s = with_signed_difference(s)?;

    match null_behavior {
        NullBehavior::Ignore => &s - &s.shift(n),
        NullBehavior::Drop if n < 0 => {
            let n = -n as usize;
            let len = s.len() - n;
            &s.slice(Slice::head(len)) - &s.slice((n, len))
        },
        NullBehavior::Drop => {
            let n = n as usize;
            let len = s.len() - n;
            &s.slice((n, len)) - &s.slice(Slice::head(len))
        },
    }
}
