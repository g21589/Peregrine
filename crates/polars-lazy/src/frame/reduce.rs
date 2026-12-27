//! Aggregating a column of a deferred DataFrame to a number without holding all of its values.
//!
//! The last digits of a sum depend on the order in which the values are added up. For a column in
//! memory, each chunk is added up by itself. This does the same with one chunk at a time.

use polars_compute::float_sum::sum_arr_as_f64;
use polars_compute::moment::{KurtosisState, SkewState, VarState, kurtosis, skew, var};
use polars_core::with_match_physical_numeric_polars_type;

use super::*;

/// How [`LazyFrame::reduce_column`] aggregates the values.
#[derive(Clone, Copy, Debug)]
pub enum ColumnReduction {
    Sum,
    Mean,
    Var { ddof: u8 },
    Skew { bias: bool },
    Kurtosis { fisher: bool, bias: bool },
}

impl LazyFrame {
    /// Aggregates the only column of this plan, which has to be of a type of numbers of up to 64
    /// bits. The outer value is `None` if it is not known how the column is chunked in Polars.
    pub fn reduce_column(
        mut self,
        reduction: ColumnReduction,
    ) -> PolarsResult<Option<Option<f64>>> {
        let schema = self.collect_schema()?;
        let Some((name, dtype)) = schema.get_at_index(0) else {
            return Ok(None);
        };
        assert!(schema.len() == 1 && dtype.is_primitive_numeric());
        if !self.chunks()?.contains_key(name) {
            return Ok(None);
        }

        let mut sums = Vec::new();
        let mut count = 0;
        let mut var_state = VarState::default();
        let mut skew_state = SkewState::default();
        let mut kurtosis_state = KurtosisState::default();
        for df in self.into_blocks(BlockRows::AsChunks, false)? {
            let s = df?.columns()[0].as_materialized_series().clone();
            if matches!(
                reduction,
                ColumnReduction::Skew { .. } | ColumnReduction::Kurtosis { .. }
            ) {
                let values = s.cast(&DataType::Float64)?;
                for arr in values.f64()?.downcast_iter() {
                    match reduction {
                        ColumnReduction::Skew { .. } => skew_state.combine(&skew(arr)),
                        _ => kurtosis_state.combine(&kurtosis(arr)),
                    }
                }
                continue;
            }
            count += s.len() - s.null_count();
            with_match_physical_numeric_polars_type!(s.dtype(), |$T| {
                let ca: &ChunkedArray<$T> = s.as_ref().as_ref();
                match reduction {
                    ColumnReduction::Var { .. } => {
                        ca.downcast_iter().for_each(|arr| var_state.combine(&var(arr)));
                    },
                    _ => sums.extend(ca.downcast_iter().map(sum_arr_as_f64)),
                }
            });
        }
        Ok(Some(match reduction {
            ColumnReduction::Sum => Some(sums.into_iter().fold(0.0, |sum, chunk| sum + chunk)),
            ColumnReduction::Mean => {
                (count > 0).then(|| sums.into_iter().sum::<f64>() / count as f64)
            },
            ColumnReduction::Var { ddof } => var_state.finalize(ddof),
            ColumnReduction::Skew { bias } => skew_state.finalize(bias),
            ColumnReduction::Kurtosis { fisher, bias } => kurtosis_state.finalize(fisher, bias),
        }))
    }
}
