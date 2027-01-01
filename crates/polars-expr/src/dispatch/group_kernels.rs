//! Aggregations that go through the rows of each group where they are. The general way makes a
//! Series of each group, which takes much longer than the aggregation itself if groups are small.

use num_traits::AsPrimitive;
use polars_arrow::array::{Array, PrimitiveArray};
use polars_arrow::bitmap::Bitmap;
use polars_arrow::datatypes::PrimitiveType;
use polars_arrow::types::NativeType;
#[cfg(feature = "approx_unique")]
use polars_compute::hyperloglogplus::{HyperLogLog, MAX_FEW_VALUES, count_few};
#[cfg(feature = "cov")]
use polars_compute::moment::{cov_of_pairs, pearson_corr_of_pairs};
use polars_core::prelude::*;
use polars_core::runtime::RAYON;
#[cfg(feature = "diff")]
use polars_core::series::ops::NullBehavior;
use polars_core::with_match_physical_numeric_polars_type;
#[cfg(feature = "cov")]
use polars_plan::plans::IRCorrelationMethod;
use polars_plan::plans::IRFunctionExpr;
use polars_utils::sync::SyncPtr;
#[cfg(feature = "approx_unique")]
use polars_utils::total_ord::ToTotalOrd;
use rayon::prelude::*;

use crate::prelude::{AggState, AggregationContext};

/// An aggregation that gives the same results as the function on a Series of each group.
#[derive(Clone, Copy)]
pub(crate) enum GroupKernel {
    #[cfg(feature = "cov")]
    Covariance {
        ddof: u8,
    },
    #[cfg(feature = "cov")]
    PearsonCorrelation,
    #[cfg(feature = "log")]
    Entropy {
        base: f64,
        normalize: bool,
    },
    #[cfg(feature = "approx_unique")]
    ApproxNUnique,
    Shift,
    #[cfg(feature = "diff")]
    Diff,
}

impl GroupKernel {
    pub(crate) fn new(function: &IRFunctionExpr) -> Option<Self> {
        Some(match function {
            #[cfg(feature = "cov")]
            IRFunctionExpr::Correlation { method } => match method {
                IRCorrelationMethod::Covariance(ddof) => Self::Covariance { ddof: *ddof },
                IRCorrelationMethod::Pearson => Self::PearsonCorrelation,
                #[allow(unreachable_patterns)]
                _ => return None,
            },
            #[cfg(feature = "log")]
            IRFunctionExpr::Entropy { base, normalize } => Self::Entropy {
                base: *base,
                normalize: *normalize,
            },
            #[cfg(feature = "approx_unique")]
            IRFunctionExpr::ApproxNUnique => Self::ApproxNUnique,
            IRFunctionExpr::Shift => Self::Shift,
            #[cfg(feature = "diff")]
            IRFunctionExpr::Diff(NullBehavior::Ignore) => Self::Diff,
            _ => return None,
        })
    }

    /// Returns one value for each group, or `None` if this does not support the inputs.
    pub(crate) fn aggregate(
        &self,
        acs: &[AggregationContext<'_>],
        name: PlSmallStr,
    ) -> Option<Column> {
        if matches!(self, Self::Shift) {
            return None;
        }
        #[cfg(feature = "diff")]
        if matches!(self, Self::Diff) {
            return None;
        }
        let groups = acs[0].groups.as_ref();
        let mut inputs = Vec::with_capacity(acs.len());
        for ac in acs {
            let AggState::NotAggregated(values) = ac.agg_state() else {
                return None;
            };
            if !std::ptr::eq(ac.groups.as_ref(), groups) || !values.dtype().is_primitive_numeric() {
                return None;
            }
            inputs.push(values.as_materialized_series().rechunk());
        }
        let first = &inputs[0];
        let is_like_first = |s: &Series| s.len() == first.len() && s.dtype() == first.dtype();
        if !inputs.iter().all(is_like_first) {
            return None;
        }
        #[cfg(feature = "dtype-f16")]
        if first.dtype() == &DataType::Float16 {
            return None;
        }

        #[allow(unused)]
        let to_column = |out: Float64Chunked| {
            let out = out.with_name(name.clone()).into_column();
            match first.dtype() {
                DataType::Float32 => out.cast(&DataType::Float32).ok(),
                _ => Some(out),
            }
        };
        with_match_physical_numeric_polars_type!(first.dtype(), |$T| {
            let arrays: Vec<&PrimitiveArray<<$T as PolarsNumericType>::Native>> = inputs
                .iter()
                .map(|s| {
                    let ca: &ChunkedArray<$T> = s.as_ref().as_ref().as_ref();
                    ca.downcast_as_array()
                })
                .collect();
            match *self {
                #[cfg(feature = "cov")]
                Self::Covariance { ddof } => to_column(map_groups(groups, |rows| {
                    if rows.len() == 1 {
                        let is_valid = pairs(arrays[0], arrays[1], rows).next().is_some();
                        return (is_valid && ddof == 0).then_some(0.0);
                    }
                    cov_of_pairs(pairs(arrays[0], arrays[1], rows)).finalize(ddof)
                })),
                #[cfg(feature = "cov")]
                Self::PearsonCorrelation => to_column(map_groups(groups, |rows| {
                    if rows.len() == 1 {
                        let mut pairs = pairs(arrays[0], arrays[1], rows);
                        return pairs.next().map(|_| f64::NAN);
                    }
                    let out = pearson_corr_of_pairs(pairs(arrays[0], arrays[1], rows));
                    (out.weight() != 0.0).then(|| out.finalize())
                })),
                #[cfg(feature = "log")]
                Self::Entropy { base, normalize } => {
                    // The sum of values with nulls adds them up in another order.
                    if arrays[0].has_nulls() {
                        return None;
                    }
                    to_column(entropy(groups, arrays[0], base, normalize))
                },
                #[cfg(feature = "approx_unique")]
                Self::ApproxNUnique => {
                    let out: Vec<IdxSize> = collect_groups(groups, |rows| {
                        // SAFETY: the rows of a group are in bounds.
                        let values = rows.iter().map(|i| unsafe { arrays[0].get_unchecked(i) });
                        let values = values.map(|value| value.to_total_ord());
                        if rows.len() <= MAX_FEW_VALUES {
                            return count_few(values) as IdxSize;
                        }
                        let mut sketch = HyperLogLog::new();
                        values.for_each(|value| sketch.add(&value));
                        sketch.count() as IdxSize
                    });
                    Some(IdxCa::from_vec(name, out).into_column())
                },
                _ => None,
            }
        })
    }

    /// Returns a value for each row of the groups, where the row is in the input, or `None` if
    /// this does not support the inputs or returns one value for each group.
    pub(crate) fn map_rows(
        &self,
        acs: &[AggregationContext<'_>],
        name: PlSmallStr,
    ) -> Option<Column> {
        let is_diff = match self {
            Self::Shift => false,
            #[cfg(feature = "diff")]
            Self::Diff => true,
            #[allow(unreachable_patterns)]
            _ => return None,
        };
        let [ac, periods] = acs else {
            return None;
        };
        let (AggState::NotAggregated(values), AggState::LiteralScalar(periods)) =
            (ac.agg_state(), periods.agg_state())
        else {
            return None;
        };
        // Each row is in one group at most, and there only once.
        if !ac.original_groups || ac.groups.is_overlapping() || periods.len() != 1 {
            return None;
        }
        let dtype = values.dtype();
        let is_number = dtype.is_primitive_numeric() || dtype.is_temporal();
        if !is_number && (is_diff || !(dtype.is_bool() || dtype.is_string() || dtype.is_binary())) {
            return None;
        }
        let periods = periods.cast(&DataType::Int64).ok()?;
        let periods = periods.i64().ok()?.get(0)?;
        let values = values.as_materialized_series().rechunk();
        let sources = rows_before(ac.groups.as_ref(), values.len(), periods)?;
        // SAFETY: these are rows of the groups.
        let shifted = |values: &Series| unsafe { values.take_unchecked(&sources) };
        #[cfg(feature = "diff")]
        if is_diff {
            let values = polars_ops::series::with_signed_difference(&values).ok()?;
            let out = (&values - &shifted(&values)).ok()?;
            return Some(out.with_name(name).into_column());
        }
        Some(shifted(&values).with_name(name).into_column())
    }
}

/// For each of `height` rows, the one that is `periods` rows before it in its group. Null if there
/// is none, and for rows that are in no group.
fn rows_before(groups: &GroupsType, height: usize, periods: i64) -> Option<IdxCa> {
    const NONE: IdxSize = IdxSize::MAX;

    if height >= NONE as usize {
        return None;
    }
    let mut sources = vec![NONE; height];
    let target = unsafe { SyncPtr::new(sources.as_mut_ptr()) };
    let distance = usize::try_from(periods.unsigned_abs()).unwrap_or(usize::MAX);
    let write = |rows: Rows<'_>| {
        let n = rows.len().saturating_sub(distance);
        let (from, to) = if periods >= 0 {
            (0, rows.len() - n)
        } else {
            (rows.len() - n, 0)
        };
        for (source, row) in rows.skip(from).iter().zip(rows.skip(to).iter()).take(n) {
            // SAFETY: the rows are in bounds, and no other group has this one.
            unsafe { *target.get().add(row) = source as IdxSize }
        }
    };
    RAYON.install(|| match groups {
        GroupsType::Idx(idx) => idx
            .into_par_iter()
            .for_each(|(_, rows)| write(Rows::Idx(rows.as_slice()))),
        GroupsType::Slice { groups, .. } => groups
            .into_par_iter()
            .for_each(|slice| write(Rows::Slice(*slice))),
    });
    let validity: Bitmap = sources.iter().map(|row| *row != NONE).collect();
    for row in &mut sources {
        if *row == NONE {
            *row = 0;
        }
    }
    let validity = (validity.unset_bits() > 0).then_some(validity);
    Some(IdxCa::from_vec_validity(
        PlSmallStr::EMPTY,
        sources,
        validity,
    ))
}

/// The rows of a group.
#[derive(Clone, Copy)]
enum Rows<'a> {
    Idx(&'a [IdxSize]),
    Slice([IdxSize; 2]),
}

impl Rows<'_> {
    fn len(self) -> usize {
        match self {
            Self::Idx(rows) => rows.len(),
            Self::Slice([_, length]) => length as usize,
        }
    }
}

impl<'a> Rows<'a> {
    fn skip(self, n: usize) -> Self {
        match self {
            Self::Idx(rows) => Self::Idx(&rows[n..]),
            Self::Slice([start, length]) => {
                Self::Slice([start + n as IdxSize, length - n as IdxSize])
            },
        }
    }

    fn iter(self) -> impl Iterator<Item = usize> + 'a {
        let (rows, start) = match self {
            Self::Idx(rows) => (rows, 0),
            Self::Slice([start, _]) => (&[] as &[IdxSize], start as usize),
        };
        let length = self.len();
        (0..length).map(move |i| match rows.get(i) {
            Some(row) => *row as usize,
            None => start + i,
        })
    }
}

fn collect_groups<T, C>(groups: &GroupsType, f: impl Fn(Rows<'_>) -> T + Send + Sync) -> C
where
    T: Send,
    C: FromParallelIterator<T> + Send,
{
    RAYON.install(|| match groups {
        GroupsType::Idx(idx) => idx
            .into_par_iter()
            .map(|(_, rows)| f(Rows::Idx(rows.as_slice())))
            .collect(),
        GroupsType::Slice { groups, .. } => groups
            .into_par_iter()
            .map(|slice| f(Rows::Slice(*slice)))
            .collect(),
    })
}

fn map_groups(
    groups: &GroupsType,
    f: impl Fn(Rows<'_>) -> Option<f64> + Send + Sync,
) -> Float64Chunked {
    collect_groups(groups, f)
}

/// The pairs of values of a group that are both valid.
#[cfg(feature = "cov")]
fn pairs<'a, T: NativeType>(
    left: &'a PrimitiveArray<T>,
    right: &'a PrimitiveArray<T>,
    rows: Rows<'a>,
) -> impl Iterator<Item = (T, T)> + 'a {
    let has_nulls = left.has_nulls() || right.has_nulls();
    rows.iter().filter_map(move |i| {
        // SAFETY: the rows of a group are in bounds.
        unsafe {
            if has_nulls && (left.is_null_unchecked(i) || right.is_null_unchecked(i)) {
                return None;
            }
            Some((left.value_unchecked(i), right.value_unchecked(i)))
        }
    })
}

#[cfg(feature = "log")]
fn entropy<T: NativeType + AsPrimitive<f64>>(
    groups: &GroupsType,
    values: &PrimitiveArray<T>,
    base: f64,
    normalize: bool,
) -> Float64Chunked {
    use polars_ops::series::entropy_of_values;

    // Floats are added up in their own type.
    let is_f32 = T::PRIMITIVE == PrimitiveType::Float32;
    map_groups(groups, |rows| {
        // SAFETY: the rows of a group are in bounds.
        let values = (rows.iter()).map(|i| unsafe { values.value_unchecked(i).as_() });
        Some(if is_f32 {
            let mut values: Vec<f32> = values.map(|value| value as f32).collect();
            entropy_of_values(&mut values, base, normalize)
        } else {
            let mut values: Vec<f64> = values.collect();
            entropy_of_values(&mut values, base, normalize)
        })
    })
}
