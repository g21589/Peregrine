use num_traits::{Float, NumCast};
use polars_core::prelude::*;
use polars_core::series::IsSorted;
use polars_defs::expr::ClosedInterval;

/// Appends `n` evenly spaced values to `out`.
pub fn extend_with_linear_space<T: Float>(
    out: &mut Vec<T>,
    start: T,
    end: T,
    n: u64,
    closed: ClosedInterval,
) {
    let float = |n: u64| <T as NumCast>::from(n).unwrap();
    match n {
        0 => {},
        1 => out.push(match closed {
            ClosedInterval::None => (end + start) * <T as NumCast>::from(0.5).unwrap(),
            ClosedInterval::Left | ClosedInterval::Both => start,
            ClosedInterval::Right => end,
        }),
        _ => {
            let span = end - start;

            let (start, d, end) = match closed {
                ClosedInterval::None => {
                    let d = span / float(n + 1);
                    (start + d, d, end - d)
                },
                ClosedInterval::Left => (start, span / float(n), end - span / float(n)),
                ClosedInterval::Right => (start + span / float(n), span / float(n), end),
                ClosedInterval::Both => (start, span / float(n - 1), end),
            };
            out.extend((0..n - 1).map(|v| (float(v) * d) + start));
            out.push(end); // ensures floating point accuracy of final value
        },
    }
}

pub fn new_linear_space_f32(
    start: f32,
    end: f32,
    n: u64,
    closed: ClosedInterval,
    name: PlSmallStr,
) -> PolarsResult<Float32Chunked> {
    let mut values = Vec::new();
    extend_with_linear_space(&mut values, start, end, n, closed);
    let mut ca = Float32Chunked::from_vec(name, values);

    let is_sorted = if end < start {
        IsSorted::Descending
    } else {
        IsSorted::Ascending
    };
    ca.set_sorted_flag(is_sorted);
    Ok(ca)
}

pub fn new_linear_space_f64(
    start: f64,
    end: f64,
    n: u64,
    closed: ClosedInterval,
    name: PlSmallStr,
) -> PolarsResult<Float64Chunked> {
    let mut values = Vec::new();
    extend_with_linear_space(&mut values, start, end, n, closed);
    let mut ca = Float64Chunked::from_vec(name, values);

    let is_sorted = if end < start {
        IsSorted::Descending
    } else {
        IsSorted::Ascending
    };
    ca.set_sorted_flag(is_sorted);
    Ok(ca)
}
