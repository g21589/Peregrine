use std::hash::Hash;

use polars_compute::hyperloglogplus::{HyperLogLog, count_few};
use polars_utils::IdxSize;
use polars_utils::total_ord::{ToTotalOrd, TotalEq, TotalHash};

use super::{ChunkApproxNUnique, ChunkedArray, PolarsDataType};
use crate::prelude::*;

/// Up to this many values are counted without a table of all registers.
const MAX_FEW_VALUES: usize = 512;

impl<T> ChunkApproxNUnique for ChunkedArray<T>
where
    T: PolarsDataType,
    for<'a> T::Physical<'a>: TotalHash + TotalEq + Copy + ToTotalOrd,
    for<'a> <Option<T::Physical<'a>> as ToTotalOrd>::TotalOrdItem: Hash + Eq,
{
    fn approx_n_unique(&self) -> IdxSize {
        if self.len() <= MAX_FEW_VALUES {
            return count_few(self.iter().map(|item| item.to_total_ord())) as IdxSize;
        }
        let mut sketch = ApproxNUniqueSketch::default();
        sketch.add_values(self);
        sketch.count()
    }
}

/// Estimates how many distinct values several Series have together, in the same way as
/// [`Series::approx_n_unique`].
#[derive(Default)]
pub struct ApproxNUniqueSketch(HyperLogLog<u8>);

impl ApproxNUniqueSketch {
    fn add_values<T>(&mut self, ca: &ChunkedArray<T>)
    where
        T: PolarsDataType,
        for<'a> T::Physical<'a>: TotalHash + TotalEq + Copy + ToTotalOrd,
        for<'a> <Option<T::Physical<'a>> as ToTotalOrd>::TotalOrdItem: Hash + Eq,
    {
        let mut sketch = std::mem::take(&mut self.0).for_type();
        ca.iter().for_each(|item| sketch.add(&item.to_total_ord()));
        self.0 = sketch.for_type();
    }

    /// Whether Series of this type can be added.
    pub fn has_dtype(dtype: &DataType) -> bool {
        dtype.is_primitive_numeric()
            || dtype.is_temporal()
            || dtype.is_bool()
            || dtype.is_string()
            || dtype.is_binary()
    }

    pub fn add(&mut self, s: &Series) -> PolarsResult<()> {
        let s = s.to_physical_repr();
        match s.dtype() {
            DataType::Boolean => self.add_values(s.bool()?),
            DataType::String => self.add_values(s.str()?),
            DataType::Binary => self.add_values(s.binary()?),
            dtype if dtype.is_primitive_numeric() => {
                with_match_physical_numeric_polars_type!(dtype, |$T| {
                    let ca: &ChunkedArray<$T> = s.as_ref().as_ref().as_ref();
                    self.add_values(ca)
                })
            },
            dtype => polars_bail!(opq = approx_n_unique, dtype),
        }
        Ok(())
    }

    pub fn count(&self) -> IdxSize {
        self.0.count() as IdxSize
    }
}
