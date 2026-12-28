//! Sorted values of a column that mostly has few different ones.
//!
//! It is enough to count the rows that have each value, so the rows need no memory. Values without
//! a number, such as outliers, are kept.

use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{self, AtomicBool};

use parking_lot::Mutex;
use polars_arrow::array::PrimitiveArray;
use polars_arrow::bitmap::BitmapBuilder;
use polars_core::prelude::{Column, DataType, IntoColumn, Series};
use polars_utils::IdxSize;
use polars_utils::total_ord::canonical_f64;

use super::keys::{KeyPart, KeyValue, PartRange, SortKey, ValueNumbers};

/// How many values can have a number. The counts have to fit in the cache.
const MAX_VALUES: usize = 1 << 19;

/// Once a pipeline has more values without a number, no more values are counted.
const MAX_OTHERS: usize = 1 << 17;

/// Counts the values of a column in several tasks.
pub struct ValueCounter {
    /// The column, and how to sort its values.
    key: SortKey,
    dtype: DataType,
    /// Set once there is a value. `None` if there are too many different ones.
    numbers: OnceLock<Option<ValueNumbers>>,
    fits_badly: AtomicBool,
    all: Mutex<ValueCounts>,
}

/// The values that one of the tasks counted.
#[derive(Default)]
pub struct ValueCounts {
    /// For every number.
    counts: Vec<IdxSize>,
    /// The values without a number, as integers of the same order.
    others: Vec<u64>,
    num_nulls: usize,
}

impl ValueCounts {
    fn append(&mut self, mut other: Self) {
        if self.counts.is_empty() {
            self.counts = other.counts;
        } else {
            (self.counts.iter_mut().zip(other.counts)).for_each(|(a, b)| *a += b);
        }
        self.others.append(&mut other.others);
        self.num_nulls += other.num_nulls;
    }
}

impl ValueCounter {
    /// Returns `None` if columns of this type cannot be counted.
    pub fn new(key: SortKey, dtype: &DataType) -> Option<Self> {
        let physical = dtype.to_physical();
        let is_countable = match &physical {
            DataType::Int128 | DataType::UInt128 => false,
            physical => physical.is_integer() || *physical == DataType::Float64,
        };
        is_countable.then(|| Self {
            key,
            dtype: dtype.clone(),
            numbers: OnceLock::new(),
            fits_badly: AtomicBool::new(false),
            all: Mutex::default(),
        })
    }

    /// Counts these values. Returns `false` if they have to be kept instead: there are too many
    /// different ones, or equal ones that are not the same.
    pub fn count(&self, values: &Series, out: &mut ValueCounts) -> bool {
        if values.null_count() == values.len() {
            out.num_nulls += values.len();
            return true;
        }
        if self.fits_badly.load(atomic::Ordering::Relaxed) {
            return false;
        }
        let numbers = self.numbers.get_or_init(|| {
            let mut parts = Vec::new();
            KeyPart::from_column(&Column::from(values.clone()), &mut parts);
            ValueNumbers::around(&PartRange::of(&parts[0]), MAX_VALUES)
        });
        let Some(numbers) = numbers else {
            return false;
        };
        let physical = values.to_physical_repr();
        if let Ok(values) = physical.f64() {
            let differs = |value: &f64| canonical_f64(*value).to_bits() != value.to_bits();
            for array in values.downcast_iter() {
                // Without a branch for every value.
                let mut blocks = array.values().chunks(1024);
                if blocks.any(|values| values.iter().fold(false, |any, v| any | differs(v))) {
                    return false;
                }
            }
        }
        out.counts.resize(numbers.len(), 0);
        out.num_nulls += values.null_count();
        numbers.count(&physical, &mut out.counts, &mut out.others);
        if out.others.len() > MAX_OTHERS {
            self.fits_badly.store(true, atomic::Ordering::Relaxed);
        }
        true
    }

    /// Adds what a task counted.
    pub fn add(&self, counts: ValueCounts) {
        self.all.lock().append(counts);
    }

    /// Returns `None` if nothing was counted.
    pub fn finish(self) -> Option<SortedValues> {
        let ValueCounts {
            counts: mut ends,
            mut others,
            num_nulls,
        } = self.all.into_inner();
        if ends.is_empty() && num_nulls == 0 {
            return None;
        }
        let numbers = self.numbers.into_inner().flatten();
        let numbers = numbers.unwrap_or_else(ValueNumbers::none);
        let mut end = 0;
        for count in &mut ends {
            end += *count;
            *count = end;
        }
        others.sort_unstable();
        let counted_before = others.iter().map(|other| {
            let number = numbers.first_after(*other);
            number.checked_sub(1).map_or(0, |i| ends[i] as usize)
        });
        let positions = counted_before.enumerate().map(|(i, n)| i + n).collect();
        Some(SortedValues {
            key: self.key,
            dtype: self.dtype,
            numbers,
            ends,
            others,
            positions,
            num_nulls,
        })
    }
}

/// The values that were counted, in their order.
pub struct SortedValues {
    key: SortKey,
    dtype: DataType,
    numbers: ValueNumbers,
    /// For every number, how many values have it or a smaller one.
    ends: Vec<IdxSize>,
    /// The values without a number, and their positions among all.
    others: Vec<u64>,
    positions: Vec<usize>,
    num_nulls: usize,
}

impl SortedValues {
    /// The number of values without the nulls.
    pub fn len(&self) -> usize {
        self.ends.last().map_or(0, |end| *end as usize) + self.others.len()
    }

    /// Adds some of the values to `out`.
    fn extend<T: KeyValue>(&self, range: Range<usize>, out: &mut Vec<T>) {
        let first_other = self.positions.partition_point(|p| *p < range.start);
        let mut counted = range.start - first_other;
        let mut number = self.ends.partition_point(|end| *end as usize <= counted);
        let mut extend_to = |end: usize, out: &mut Vec<T>| {
            while counted < end {
                let end_of_value = end.min(self.ends[number] as usize);
                let value = self.numbers.value(number);
                out.resize(out.len() + end_of_value - counted, value);
                counted = end_of_value;
                number += (counted == self.ends[number] as usize) as usize;
            }
        };
        let mut num_others = first_other;
        for (i, position) in self.positions.iter().enumerate().skip(first_other) {
            if *position >= range.end {
                break;
            }
            extend_to(position - i, out);
            out.push(T::from_ordered(self.others[i]));
            num_others += 1;
        }
        extend_to(range.end - num_others, out);
    }

    /// The number of rows with the nulls.
    pub fn height(&self) -> usize {
        self.len() + self.num_nulls
    }

    /// Some of the sorted rows.
    pub fn rows(&self, range: Range<usize>) -> Column {
        let key = &self.key;
        let (height, len) = (range.len(), self.len());
        let first_value = if key.nulls_last { 0 } else { self.num_nulls };
        let nulls_before = first_value.min(range.end).saturating_sub(range.start);
        let value_at = |row: usize| row.saturating_sub(first_value).min(len);
        let mut values = value_at(range.start)..value_at(range.end);
        let validity = (values.len() < height).then(|| {
            let mut validity = BitmapBuilder::with_capacity(height);
            validity.extend_constant(nulls_before, false);
            validity.extend_constant(values.len(), true);
            validity.extend_constant(height - validity.len(), false);
            validity.freeze()
        });
        if key.descending {
            values = len - values.end..len - values.start;
        }

        macro_rules! series {
            ($t:ty) => {{
                let mut out: Vec<$t> = Vec::with_capacity(height);
                out.resize(nulls_before, Default::default());
                self.extend(values, &mut out);
                if key.descending {
                    out[nulls_before..].reverse();
                }
                out.resize(height, Default::default());
                let array = PrimitiveArray::from_vec(out).with_validity(validity);
                Series::from_array(key.name.clone(), array)
            }};
        }
        let series = match self.dtype.to_physical() {
            DataType::UInt8 => series!(u8),
            DataType::UInt16 => series!(u16),
            DataType::UInt32 => series!(u32),
            DataType::UInt64 => series!(u64),
            DataType::Int8 => series!(i8),
            DataType::Int16 => series!(i16),
            DataType::Int32 => series!(i32),
            DataType::Int64 => series!(i64),
            DataType::Float64 => series!(f64),
            dtype => unreachable!("values of {dtype} are not counted"),
        };
        // SAFETY: these are values of a column of this type.
        unsafe { series.from_physical_unchecked(&self.dtype) }
            .unwrap()
            .into_column()
    }
}

#[cfg(test)]
mod tests {
    use polars_core::prelude::{NamedFrom, SortOptions};

    use super::*;

    /// The values that are counted and sorted, if they can be counted.
    fn sorted(parts: &[Series], descending: bool, nulls_last: bool) -> Option<SortedValues> {
        let key = SortKey {
            name: "a".into(),
            descending,
            nulls_last,
        };
        let counter = ValueCounter::new(key, parts[0].dtype())?;
        for parts in parts.chunks(2) {
            let mut counts = ValueCounts::default();
            for part in parts {
                if !counter.count(part, &mut counts) {
                    return None;
                }
            }
            counter.add(counts);
        }
        counter.finish()
    }

    fn check(parts: &[Series]) {
        let mut all = parts[0].clone();
        for part in &parts[1..] {
            all.append(part).unwrap();
        }
        for (descending, nulls_last) in [(false, false), (false, true), (true, false), (true, true)]
        {
            let options = SortOptions::default()
                .with_order_descending(descending)
                .with_nulls_last(nulls_last);
            let expected = all.sort(options).unwrap();
            let values = sorted(parts, descending, nulls_last).unwrap();
            assert_eq!(values.height(), all.len());
            assert_eq!(values.len(), all.len() - all.null_count());
            let height = all.len();
            for range in [
                0..height,
                0..0,
                0..1,
                height / 3..height / 2,
                height - 1..height,
                all.null_count() / 2..height - all.null_count() / 2,
            ] {
                let rows = values.rows(range.clone());
                let expected = expected.slice(range.clone());
                assert!(rows.as_materialized_series().equals_missing(&expected));
            }
        }
    }

    #[test]
    fn test_integers() {
        let part = |start: i64, len: i64| -> Series {
            let value = |i: i64| (i % 11 > 0).then_some(start + i * i % 1009);
            Series::new("a".into(), (0..len).map(value).collect::<Vec<_>>())
        };
        // Most of the third part and all of the last one are too far from the first one.
        let parts = [
            part(-300, 5000),
            part(0, 1),
            part(520_000, 900),
            part(-300, 700),
        ];
        check(&parts);
        check(
            &[
                &parts[..],
                &[part(i64::MIN, 100), part(i64::MAX - 1009, 100)],
            ]
            .concat(),
        );
        check(&[part(i64::MIN, 100), part(i64::MAX - 1009, 100)]);
        for dtype in [DataType::Int16, DataType::UInt16, DataType::UInt64] {
            let parts = [part(7, 5000), part(30_000, 900)];
            check(&parts.map(|part| part.strict_cast(&dtype).unwrap()));
        }
        let small = part(-500, 5000).cast(&DataType::Int8).unwrap();
        check(&[small.clone(), small.cast(&DataType::Int8).unwrap()]);
        check(&[
            Series::full_null("a".into(), 5, &DataType::Int64),
            part(5, 100),
        ]);
        check(&[Series::full_null("a".into(), 5, &DataType::Int64)]);
        check(&[part(5, 9).cast(&DataType::Date).unwrap()]);
        // Too many.
        assert!(sorted(&[Series::new("a".into(), [0i64, 1 << 40])], false, false).is_none());
        assert!(sorted(&[Series::new("a".into(), ["x"])], false, false).is_none());
    }

    #[test]
    fn test_floats() {
        let part = |start: f64, len: usize| -> Series {
            let value = |i: usize| {
                (i % 7 > 0).then_some(((start + (i * i % 1009) as f64) * 1e2).round() / 1e2)
            };
            Series::new("a".into(), (0..len).map(value).collect::<Vec<_>>())
        };
        let other = [
            f64::NAN,
            1e300,
            -0.001,
            0.0,
            f64::NEG_INFINITY,
            700.123,
            1.0 / 3.0,
        ];
        let other = Series::new("a".into(), other);
        check(&[
            part(-3.17, 5000),
            part(0.01, 900),
            other.clone(),
            part(9999.5, 100),
        ]);
        // Zeros and kinds of NaN are not told apart.
        let zeros = Series::new("a".into(), [1.0, -0.0]);
        assert!(sorted(&[part(1.0, 9), zeros], false, false).is_none());
        let nan = Series::new("a".into(), [1.0, f64::from_bits(f64::NAN.to_bits() + 1)]);
        assert!(sorted(&[part(1.0, 9), nan], false, false).is_none());
        assert!(sorted(&[other], false, false).is_none());
    }

    #[test]
    fn test_many_others() {
        let part = |start: i64| {
            let values: Vec<_> = (start..start + MAX_OTHERS as i64 / 2 + 1).collect();
            Series::new("a".into(), values)
        };
        let far = 1 << 40;
        check(&[part(0), part(far)]);
        let parts = [0, far, far, far, far].map(part);
        assert!(sorted(&parts, false, false).is_none());
    }
}
