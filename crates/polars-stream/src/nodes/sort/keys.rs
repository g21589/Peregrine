//! Sort keys as integers.
//!
//! The keys of a row are packed in one integer, together with the number of the row, so that
//! sorting the integers sorts the rows and keeps rows with equal keys in order. This needs few
//! bits, as the range of every key is known by the time that they are packed.

use std::cmp::Ordering;

use polars_arrow::array::{BinaryArray, BinaryViewArray, PrimitiveArray, Utf8ViewArray};
use polars_arrow::bitmap::Bitmap;
use polars_compute::cast::binary_to_binview;
use polars_core::prelude::{Column, DataType, Series};
use polars_utils::IdxSize;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::total_ord::{canonical_f32, canonical_f64};
use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct SortKey {
    pub name: PlSmallStr,
    pub descending: bool,
    pub nulls_last: bool,
}

/// The values of a key as unsigned integers or bytes that have the same order. Some keys have
/// more than one part, of which the first is compared first.
pub struct KeyPart {
    values: KeyValues,
    validity: Option<Bitmap>,
}

enum KeyValues {
    Ints(Vec<u64>),
    /// Without negative zeros, and with one kind of NaN.
    Floats(Vec<f64>),
    Bytes(BinaryViewArray),
}

/// Whether a key column of this physical type can be converted to parts.
pub fn is_sortable(physical: &DataType) -> bool {
    physical.is_primitive_numeric()
        || matches!(
            physical,
            DataType::Boolean | DataType::String | DataType::Binary | DataType::BinaryOffset
        )
}

impl KeyPart {
    /// Adds the parts of a key column to `parts`.
    pub fn from_column(column: &Column, parts: &mut Vec<Self>) {
        let series = column.as_materialized_series().rechunk();
        let physical = series.to_physical_repr();
        let array = &*physical.chunks()[0];
        let validity = array.validity().filter(|v| v.unset_bits() > 0).cloned();
        let mut push = |values| {
            parts.push(Self {
                values,
                validity: validity.clone(),
            })
        };

        macro_rules! ints {
            ($t:ty, $f:expr) => {{
                let array: &PrimitiveArray<$t> = array.as_any().downcast_ref().unwrap();
                push(KeyValues::Ints(array.values().iter().map($f).collect()));
            }};
        }
        match physical.dtype() {
            DataType::Boolean => {
                let values = physical.bool().unwrap().downcast_as_array().values();
                push(KeyValues::Ints(values.iter().map(|v| v as u64).collect()));
            },
            DataType::UInt8 => ints!(u8, |v| *v as u64),
            DataType::UInt16 => ints!(u16, |v| *v as u64),
            DataType::UInt32 => ints!(u32, |v| *v as u64),
            DataType::UInt64 => ints!(u64, |v| *v),
            DataType::Int8 => ints!(i8, |v| (*v as i64 as u64) ^ (1 << 63)),
            DataType::Int16 => ints!(i16, |v| (*v as i64 as u64) ^ (1 << 63)),
            DataType::Int32 => ints!(i32, |v| (*v as i64 as u64) ^ (1 << 63)),
            DataType::Int64 => ints!(i64, |v| (*v as u64) ^ (1 << 63)),
            DataType::Float32 => ints!(f32, |v| order_f32(*v)),
            DataType::Float64 => {
                let array: &PrimitiveArray<f64> = array.as_any().downcast_ref().unwrap();
                let values = array.values().iter().map(|v| canonical_f64(*v));
                push(KeyValues::Floats(values.collect()));
            },
            #[cfg(feature = "dtype-f16")]
            DataType::Float16 => ints!(polars_utils::float16::pf16, |v| order_f32((*v).into())),
            DataType::Int128 => {
                ints!(i128, |v| ((*v >> 64) as u64) ^ (1 << 63));
                ints!(i128, |v| *v as u64);
            },
            #[cfg(feature = "dtype-u128")]
            DataType::UInt128 => {
                ints!(u128, |v| (*v >> 64) as u64);
                ints!(u128, |v| *v as u64);
            },
            DataType::String => {
                let array: &Utf8ViewArray = array.as_any().downcast_ref().unwrap();
                push(KeyValues::Bytes(array.to_binview()));
            },
            DataType::Binary => {
                let array: &BinaryViewArray = array.as_any().downcast_ref().unwrap();
                push(KeyValues::Bytes(array.clone()));
            },
            DataType::BinaryOffset => {
                let array: &BinaryArray<i64> = array.as_any().downcast_ref().unwrap();
                push(KeyValues::Bytes(binary_to_binview(array)));
            },
            dtype => unreachable!("{dtype} is not a sort key"),
        }
    }

    fn is_null(&self, i: usize) -> bool {
        self.validity.as_ref().is_some_and(|v| !v.get_bit(i))
    }

    fn compare(&self, i: usize, j: usize) -> Ordering {
        match &self.values {
            KeyValues::Ints(values) => values[i].cmp(&values[j]),
            KeyValues::Floats(values) => order_f64(values[i]).cmp(&order_f64(values[j])),
            KeyValues::Bytes(values) => values.value(i).cmp(values.value(j)),
        }
    }
}

/// Equal floats give equal integers, and NaN gives the largest one.
pub fn order_f64(value: f64) -> u64 {
    let bits = value.to_bits() as i64;
    ((bits ^ ((bits >> 63) as u64 >> 1) as i64) as u64) ^ (1 << 63)
}

pub fn order_f32(value: f32) -> u64 {
    let bits = canonical_f32(value).to_bits() as i32;
    (((bits ^ ((bits >> 31) as u32 >> 1) as i32) as u32) ^ (1 << 31)) as u64
}

/// The number of decimals of a short decimal number, and that number as an integer. They have the
/// same order as the floats, in fewer bits.
#[derive(Clone, Copy)]
struct Decimals(u8);

impl Decimals {
    const MAX: u8 = 6;
    /// Integers up to this size and their neighbors are exact in a float.
    const MAX_INTEGER: f64 = (1u64 << 51) as f64;

    fn factor(self) -> f64 {
        [1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6][self.0 as usize]
    }

    /// The smallest number of decimals that all values have. These are also exact with more
    /// decimals, as the quotient of the integer and the factor is rounded to the same float.
    fn of(values: impl Iterator<Item = f64>) -> Option<Self> {
        let mut decimals = Self(0);
        for value in values {
            while !decimals.is_exact(value) {
                if decimals.0 == Self::MAX {
                    return None;
                }
                decimals.0 += 1;
            }
        }
        Some(decimals)
    }

    #[inline(always)]
    fn is_exact(self, value: f64) -> bool {
        // Leaves room for all numbers of decimals.
        let max = Self::MAX_INTEGER / 1e6;
        value.abs() <= max && (value * self.factor()).round_ties_even() / self.factor() == value
    }

    #[inline(always)]
    fn to_integer(self, value: f64) -> i64 {
        (value * self.factor()).round_ties_even() as i64
    }
}

/// The range of the values of a part.
#[derive(Clone, Default)]
pub struct PartRange {
    has_nulls: bool,
    values: Option<ValueRange>,
}

#[derive(Clone)]
enum ValueRange {
    Ints(u64, u64),
    Floats(f64, f64, Option<Decimals>),
    Bytes {
        min: Vec<u8>,
        max: Vec<u8>,
        min_len: usize,
        max_len: usize,
    },
}

impl PartRange {
    pub fn of(part: &KeyPart) -> Self {
        let has_nulls = part.validity.is_some();
        let values = match &part.values {
            KeyValues::Ints(values) => {
                let (mut min, mut max) = (u64::MAX, 0);
                let mut add = |v: u64| {
                    min = min.min(v);
                    max = max.max(v);
                };
                match &part.validity {
                    None => values.iter().for_each(|v| add(*v)),
                    Some(validity) => validity.true_idx_iter().for_each(|i| add(values[i])),
                }
                (min <= max).then_some(ValueRange::Ints(min, max))
            },
            KeyValues::Floats(values) => {
                let is_valid = |i| !part.is_null(i);
                let valid = || {
                    (0..values.len())
                        .filter(|i| is_valid(*i))
                        .map(|i| values[i])
                };
                valid().next().map(|first| {
                    let (mut min, mut max) = (first, first);
                    for value in valid() {
                        if order_f64(value) < order_f64(min) {
                            min = value;
                        } else if order_f64(value) > order_f64(max) {
                            max = value;
                        }
                    }
                    ValueRange::Floats(min, max, Decimals::of(valid()))
                })
            },
            KeyValues::Bytes(array) => {
                let mut values = array.iter().flatten();
                values.next().map(|first| {
                    let (mut min, mut max) = (first, first);
                    let (mut min_len, mut max_len) = (first.len(), first.len());
                    for value in values {
                        if value < min {
                            min = value;
                        } else if value > max {
                            max = value;
                        }
                        min_len = min_len.min(value.len());
                        max_len = max_len.max(value.len());
                    }
                    ValueRange::Bytes {
                        min: min.to_vec(),
                        max: max.to_vec(),
                        min_len,
                        max_len,
                    }
                })
            },
        };
        Self { has_nulls, values }
    }

    pub fn has_nulls(&self) -> bool {
        self.has_nulls
    }

    pub fn extend(&mut self, other: Self) {
        self.has_nulls |= other.has_nulls;
        self.values = match (self.values.take(), other.values) {
            (Some(ValueRange::Ints(min, max)), Some(ValueRange::Ints(min2, max2))) => {
                Some(ValueRange::Ints(min.min(min2), max.max(max2)))
            },
            (
                Some(ValueRange::Floats(min, max, decimals)),
                Some(ValueRange::Floats(min2, max2, decimals2)),
            ) => Some(ValueRange::Floats(
                if order_f64(min2) < order_f64(min) {
                    min2
                } else {
                    min
                },
                if order_f64(max2) > order_f64(max) {
                    max2
                } else {
                    max
                },
                decimals.zip(decimals2).map(|(a, b)| Decimals(a.0.max(b.0))),
            )),
            (
                Some(ValueRange::Bytes {
                    min,
                    max,
                    min_len,
                    max_len,
                }),
                Some(ValueRange::Bytes {
                    min: min2,
                    max: max2,
                    min_len: min_len2,
                    max_len: max_len2,
                }),
            ) => Some(ValueRange::Bytes {
                min: min.min(min2),
                max: max.max(max2),
                min_len: min_len.min(min_len2),
                max_len: max_len.max(max_len2),
            }),
            (a, b) => a.or(b),
        };
    }
}

fn num_bits(value: u64) -> u32 {
    64 - value.leading_zeros()
}

/// Where the parts are in the packed integer.
pub struct KeyLayout {
    parts: Vec<PartLayout>,
    num_bits: u32,
    /// The parts that are packed completely. Rows that are equal in the packed bits have to be
    /// compared from this part on.
    num_complete: usize,
    num_parts: usize,
}

struct PartLayout {
    descending: bool,
    /// Set if there are nulls, which take one more bit.
    nulls_last: Option<bool>,
    /// Without the bit for nulls.
    num_bits: u32,
    values: ValueLayout,
}

enum ValueLayout {
    /// `(value - min) >> shift`
    Ints { min: u64, shift: u32 },
    /// `integer - min`
    Decimals { min: i64, decimals: Decimals },
    /// `num_bytes` after a prefix that all values have, then the length after that prefix if
    /// `len_bits` is not zero.
    Bytes {
        prefix_len: usize,
        num_bytes: usize,
        len_bits: u32,
    },
}

impl KeyLayout {
    /// Takes the ranges of all parts with the sort key that each belongs to.
    pub fn new<'a>(
        ranges: impl Iterator<Item = (&'a PartRange, &'a SortKey)>,
        max_bits: u32,
    ) -> Self {
        let ranges: Vec<_> = ranges.collect();
        let mut out = Self {
            parts: Vec::new(),
            num_bits: 0,
            num_complete: 0,
            num_parts: ranges.len(),
        };
        for (range, key) in ranges {
            let null_bits = range.has_nulls as u32;
            let Some(available) = (max_bits - out.num_bits).checked_sub(null_bits) else {
                break;
            };
            let (values, num_bits, is_complete) = match &range.values {
                None => (ValueLayout::Ints { min: 0, shift: 0 }, 0, true),
                Some(ValueRange::Ints(min, max)) => {
                    let needed = num_bits(max - min);
                    let shift = needed.saturating_sub(available);
                    let values = ValueLayout::Ints { min: *min, shift };
                    (values, needed - shift, shift == 0)
                },
                Some(ValueRange::Floats(min, max, decimals)) => {
                    let (min_order, max_order) = (order_f64(*min), order_f64(*max));
                    let integers = decimals.map(|d| (d, d.to_integer(*min), d.to_integer(*max)));
                    match integers {
                        Some((decimals, min, max)) if num_bits((max - min) as u64) <= available => {
                            let values = ValueLayout::Decimals { min, decimals };
                            (values, num_bits((max - min) as u64), true)
                        },
                        _ => {
                            let needed = num_bits(max_order - min_order);
                            let shift = needed.saturating_sub(available);
                            let values = ValueLayout::Ints {
                                min: min_order,
                                shift,
                            };
                            (values, needed - shift, shift == 0)
                        },
                    }
                },
                Some(ValueRange::Bytes {
                    min,
                    max,
                    min_len,
                    max_len,
                }) => {
                    let prefix_len = min.iter().zip(max).take_while(|(a, b)| a == b).count();
                    let max_len = max_len - prefix_len;
                    // Tells values from those that end with more zero bytes.
                    let len_bits = if min_len - prefix_len == max_len {
                        0
                    } else {
                        num_bits(max_len as u64)
                    };
                    let needed = 8 * max_len as u64 + len_bits as u64;
                    if needed <= available as u64 {
                        let values = ValueLayout::Bytes {
                            prefix_len,
                            num_bytes: max_len,
                            len_bits,
                        };
                        (values, needed as u32, true)
                    } else {
                        let num_bytes = max_len.min(available as usize / 8);
                        let values = ValueLayout::Bytes {
                            prefix_len,
                            num_bytes,
                            len_bits: 0,
                        };
                        (values, 8 * num_bytes as u32, false)
                    }
                },
            };
            out.num_bits += null_bits + num_bits;
            out.parts.push(PartLayout {
                descending: key.descending,
                nulls_last: range.has_nulls.then_some(key.nulls_last),
                num_bits,
                values,
            });
            if !is_complete {
                break;
            }
            out.num_complete += 1;
        }
        out
    }

    pub fn num_bits(&self) -> u32 {
        self.num_bits
    }

    /// Whether rows with the same packed bits have the same keys.
    pub fn is_complete(&self) -> bool {
        self.num_complete == self.num_parts
    }

    /// Packs the keys of the rows of one block.
    pub fn pack(&self, parts: &[KeyPart], height: usize) -> Vec<u128> {
        let mut out = vec![0u128; height];
        let mut parts = self.parts.iter().zip(parts);
        if let Some((layout, part)) = parts.next() {
            layout.pack::<true>(part, &mut out);
        }
        for (layout, part) in parts {
            layout.pack::<false>(part, &mut out);
        }
        out
    }
}

impl PartLayout {
    /// The first part does not read `out`, which is new memory. The system would map each of its
    /// pages twice, and interrupt the other threads for that.
    fn pack<const IS_FIRST: bool>(&self, part: &KeyPart, out: &mut [u128]) {
        // All bits are set if there are 128 of them.
        let mask = u128::MAX.checked_shr(128 - self.num_bits).unwrap_or(0);
        let flip = if self.descending { mask } else { 0 };
        let mut push = |i: usize, value: u128| {
            let mut bits = value ^ flip;
            let mut num_bits = self.num_bits;
            if let Some(nulls_last) = self.nulls_last {
                let is_null = part.is_null(i);
                bits = if is_null { 0 } else { bits };
                bits |= ((is_null == nulls_last) as u128) << num_bits;
                num_bits += 1;
            }
            out[i] = if IS_FIRST {
                bits
            } else {
                (out[i] << num_bits) | bits
            };
        };
        match (&self.values, &part.values) {
            (ValueLayout::Ints { min, shift }, KeyValues::Ints(values)) => {
                for (i, value) in values.iter().enumerate() {
                    push(i, (value.wrapping_sub(*min) >> shift) as u128 & mask);
                }
            },
            (ValueLayout::Ints { min, shift }, KeyValues::Floats(values)) => {
                for (i, value) in values.iter().enumerate() {
                    push(
                        i,
                        (order_f64(*value).wrapping_sub(*min) >> shift) as u128 & mask,
                    );
                }
            },
            (ValueLayout::Decimals { min, decimals }, KeyValues::Floats(values)) => {
                for (i, value) in values.iter().enumerate() {
                    let integer = decimals.to_integer(*value);
                    push(i, integer.wrapping_sub(*min) as u128 & mask);
                }
            },
            // All values are null.
            (ValueLayout::Ints { .. }, KeyValues::Bytes(values)) => {
                (0..values.len()).for_each(|i| push(i, 0))
            },
            (
                ValueLayout::Bytes {
                    prefix_len,
                    num_bytes,
                    len_bits,
                },
                KeyValues::Bytes(values),
            ) => {
                for i in 0..values.len() {
                    if part.is_null(i) {
                        push(i, 0);
                        continue;
                    }
                    let value = &values.value(i)[*prefix_len..];
                    let used = &value[..value.len().min(*num_bytes)];
                    let mut bytes = [0; 16];
                    bytes[16 - num_bytes..][..used.len()].copy_from_slice(used);
                    let mut packed = u128::from_be_bytes(bytes) << len_bits;
                    if *len_bits > 0 {
                        packed |= value.len() as u128;
                    }
                    push(i, packed);
                }
            },
            _ => unreachable!(),
        }
    }
}

/// Numbers for the values of a column that are in some range, in their order.
pub struct ValueNumbers {
    first: FirstValue,
    len: usize,
}

/// The value that has the number 0. The next ones follow without gaps.
enum FirstValue {
    /// As in [`KeyPart`].
    Integer(u64),
    /// A decimal number as an integer.
    Decimal(i64, Decimals),
}

/// A value of a key column.
pub trait KeyValue: Copy {
    /// The value for which a [`KeyPart`] has this integer, or [`order_f64`] gives it.
    fn from_ordered(integer: u64) -> Self;
    /// The value with these decimals.
    fn from_decimal(value: f64) -> Self;
}

macro_rules! key_value {
    ($t:ty, $f:expr) => {
        impl KeyValue for $t {
            fn from_ordered(integer: u64) -> Self {
                $f(integer)
            }

            fn from_decimal(_: f64) -> Self {
                unreachable!()
            }
        }
    };
}

key_value!(u8, |v| v as u8);
key_value!(u16, |v| v as u16);
key_value!(u32, |v| v as u32);
key_value!(u64, |v| v);
key_value!(i8, |v| (v ^ (1 << 63)) as i8);
key_value!(i16, |v| (v ^ (1 << 63)) as i16);
key_value!(i32, |v| (v ^ (1 << 63)) as i32);
key_value!(i64, |v| (v ^ (1 << 63)) as i64);

impl KeyValue for f64 {
    fn from_ordered(integer: u64) -> Self {
        let bits = (integer ^ (1 << 63)) as i64;
        f64::from_bits((bits ^ ((bits >> 63) as u64 >> 1) as i64) as u64)
    }

    fn from_decimal(value: f64) -> Self {
        value
    }
}

impl ValueNumbers {
    /// Gives so many values a number: those of the range, which is that of some of the values, and
    /// others around it. Returns `None` if these are not at least twice as many as in the range,
    /// or if the values are not integers or decimal numbers.
    pub fn around(range: &PartRange, len: usize) -> Option<Self> {
        // Most columns that have few negative values or none have more large values.
        let room_before = |last: u64| (last < len as u64 / 2).then(|| (len as u64 - last) / 8);
        let first = match range.values.as_ref()? {
            ValueRange::Ints(min, max) => {
                FirstValue::Integer(min.saturating_sub(room_before(max - min)?))
            },
            ValueRange::Floats(min, max, Some(decimals)) => {
                let (min, max) = (decimals.to_integer(*min), decimals.to_integer(*max));
                let room_before = room_before((max - min) as u64)?;
                FirstValue::Decimal(min - room_before as i64, *decimals)
            },
            _ => return None,
        };
        Some(Self { first, len })
    }

    /// Gives no value a number.
    pub fn none() -> Self {
        Self {
            first: FirstValue::Integer(0),
            len: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    /// Adds the rows of a physical column to the counts of their values. Those without a number go
    /// to `others`, as integers of the same order. Leaves out nulls.
    pub fn count(&self, values: &Series, counts: &mut [IdxSize], others: &mut Vec<u64>) {
        let counts = &mut counts[..self.len];
        macro_rules! count {
            ($t:ty, $number:expr, $to_ordered:expr) => {
                for array in values.chunks() {
                    let array: &PrimitiveArray<$t> = array.as_any().downcast_ref().unwrap();
                    let mut add = |value: $t| match $number(value).and_then(|n| counts.get_mut(n)) {
                        Some(count) => *count += 1,
                        None => others.push($to_ordered(value)),
                    };
                    match array.validity().filter(|v| v.unset_bits() > 0) {
                        None => array.values().iter().for_each(|v| add(*v)),
                        Some(validity) => {
                            let values = array.values().as_slice();
                            validity.true_idx_iter().for_each(|i| add(values[i]))
                        },
                    }
                }
            };
        }
        match self.first {
            FirstValue::Integer(first) => {
                macro_rules! integers {
                    ($t:ty, $to_ordered:expr) => {
                        count!(
                            $t,
                            |v: $t| Some($to_ordered(v).wrapping_sub(first) as usize),
                            $to_ordered
                        )
                    };
                }
                match values.dtype() {
                    DataType::UInt8 => integers!(u8, |v| v as u64),
                    DataType::UInt16 => integers!(u16, |v| v as u64),
                    DataType::UInt32 => integers!(u32, |v| v as u64),
                    DataType::UInt64 => integers!(u64, |v| v),
                    DataType::Int8 => integers!(i8, |v| (v as i64 as u64) ^ (1 << 63)),
                    DataType::Int16 => integers!(i16, |v| (v as i64 as u64) ^ (1 << 63)),
                    DataType::Int32 => integers!(i32, |v| (v as i64 as u64) ^ (1 << 63)),
                    DataType::Int64 => integers!(i64, |v| (v as u64) ^ (1 << 63)),
                    dtype => unreachable!("{dtype} has no integers"),
                }
            },
            FirstValue::Decimal(first, decimals) => {
                let number = |v: f64| {
                    let number = decimals.to_integer(v).wrapping_sub(first) as usize;
                    decimals.is_exact(v).then_some(number)
                };
                count!(f64, number, |v| order_f64(canonical_f64(v)))
            },
        }
    }

    /// The value that has this number.
    pub fn value<T: KeyValue>(&self, number: usize) -> T {
        match self.first {
            FirstValue::Integer(first) => T::from_ordered(first.wrapping_add(number as u64)),
            FirstValue::Decimal(first, decimals) => {
                T::from_decimal((first + number as i64) as f64 / decimals.factor())
            },
        }
    }

    /// The first number whose value is greater than a value without a number.
    pub fn first_after(&self, ordered: u64) -> usize {
        let is_before = |number: usize| match self.first {
            FirstValue::Integer(first) => first
                .checked_add(number as u64)
                .is_some_and(|v| v < ordered),
            FirstValue::Decimal(..) => order_f64(self.value(number)) < ordered,
        };
        let (mut start, mut end) = (0, self.len);
        while start < end {
            let middle = (start + end) / 2;
            if is_before(middle) {
                start = middle + 1;
            } else {
                end = middle;
            }
        }
        start
    }
}

/// The packed keys of a row above the number of the row.
trait PackedRow: Copy + Ord + Send + Sync + Default {
    fn new(key: u128, row: u64, row_bits: u32) -> Self;
    fn row(self, row_bits: u32) -> usize;
    fn has_same_key(self, other: Self, row_bits: u32) -> bool;
}

macro_rules! packed_row {
    ($t:ty) => {
        impl PackedRow for $t {
            fn new(key: u128, row: u64, row_bits: u32) -> Self {
                ((key as $t) << row_bits) | row as $t
            }

            fn row(self, row_bits: u32) -> usize {
                (self & ((1 << row_bits) - 1)) as usize
            }

            fn has_same_key(self, other: Self, row_bits: u32) -> bool {
                (self ^ other) >> row_bits == 0
            }
        }
    };
}

packed_row!(u64);
packed_row!(u128);

/// Blocks of rows with their keys.
pub trait KeyBlocks: Sync {
    /// The number of rows of each block.
    fn heights(&self) -> Vec<usize>;
    /// The keys of a block.
    fn parts(&self, block: usize) -> Vec<KeyPart>;
}

/// Rows in the order of their keys. Those with equal keys are in their original order.
pub struct SortedRows {
    pub rows: Vec<IdxSize>,
    /// Whether each row has the same keys as the one before it. Empty if this was not asked for.
    pub is_tie: Vec<bool>,
}

/// Sorts rows by these parts of their keys. Also gets the ranges of all parts with the sort key
/// that each belongs to.
pub fn sort_rows(
    parts: &[KeyPart],
    height: usize,
    ranges: &[(&PartRange, &SortKey)],
    find_ties: bool,
) -> SortedRows {
    let row_bits = num_bits(height as u64).max(1);
    let layout = KeyLayout::new(ranges.iter().copied(), 128 - row_bits);
    if layout.num_bits() + row_bits <= 64 {
        sort_packed::<u64>(parts, height, ranges, &layout, row_bits, find_ties)
    } else {
        sort_packed::<u128>(parts, height, ranges, &layout, row_bits, find_ties)
    }
}

fn sort_packed<R: PackedRow>(
    parts: &[KeyPart],
    height: usize,
    ranges: &[(&PartRange, &SortKey)],
    layout: &KeyLayout,
    row_bits: u32,
    find_ties: bool,
) -> SortedRows {
    let keys = layout.pack(parts, height).into_iter().enumerate();
    let mut rows: Vec<R> = keys
        .map(|(row, key)| R::new(key, row as u64, row_bits))
        .collect();
    rows.par_sort_unstable();

    let has_same_bits = |a: &R, b: &R| a.has_same_key(*b, row_bits);
    // The keys that were not packed completely.
    let other_parts = &parts[layout.num_complete..];
    let other_keys: Vec<_> = ranges[layout.num_complete..].iter().map(|r| r.1).collect();
    let compare = |a: &R, b: &R| {
        let (a, b) = (a.row(row_bits), b.row(row_bits));
        compare_rows(other_parts, &other_keys, a, b)
    };
    if !layout.is_complete() {
        rows.par_chunk_by_mut(has_same_bits).for_each(|rows| {
            if rows.len() > 1 {
                rows.par_sort_unstable_by(|a, b| compare(a, b).then(a.cmp(b)));
            }
        });
    }
    let is_tie = |i: usize| {
        i > 0 && has_same_bits(&rows[i - 1], &rows[i]) && compare(&rows[i - 1], &rows[i]).is_eq()
    };
    SortedRows {
        is_tie: if find_ties {
            (0..rows.len()).map(is_tie).collect()
        } else {
            Vec::new()
        },
        rows: rows
            .iter()
            .map(|row| row.row(row_bits) as IdxSize)
            .collect(),
    }
}

fn compare_rows(parts: &[KeyPart], keys: &[&SortKey], a: usize, b: usize) -> Ordering {
    for (part, key) in parts.iter().zip(keys) {
        let order = match (part.is_null(a), part.is_null(b)) {
            (true, true) => Ordering::Equal,
            (false, false) if key.descending => part.compare(b, a),
            (false, false) => part.compare(a, b),
            (a_is_null, _) if a_is_null == key.nulls_last => Ordering::Greater,
            _ => Ordering::Less,
        };
        if order.is_ne() {
            return order;
        }
    }
    Ordering::Equal
}

#[cfg(test)]
mod tests {
    use polars_core::prelude::{IntoColumn, NamedFrom, Series};

    use super::*;

    #[test]
    fn test_packed_keys_have_the_order_of_the_values() {
        const NUM_VALUES: usize = 1000;
        // Strings that differ in the first bytes, from short ones up to those that do not fit.
        for len in [3, 7, 8, 15, 16, 17, 40] {
            for (descending, has_nulls) in
                [(false, false), (false, true), (true, false), (true, true)]
            {
                let value = |i: usize| {
                    let value = format!("{:03}{}", i * 7 % NUM_VALUES, "x".repeat(len - 3));
                    (!has_nulls || i % 10 > 0).then_some(value)
                };
                let values: Vec<_> = (0..NUM_VALUES).map(value).collect();
                let mut parts = Vec::new();
                let column = Series::new("a".into(), &values).into_column();
                KeyPart::from_column(&column, &mut parts);
                let key = SortKey {
                    name: "a".into(),
                    descending,
                    nulls_last: false,
                };
                for max_bits in [64, 128] {
                    let range = PartRange::of(&parts[0]);
                    let layout = KeyLayout::new([(&range, &key)].into_iter(), max_bits);
                    let packed = layout.pack(&parts, NUM_VALUES);
                    let mut rows: Vec<_> = (0..NUM_VALUES).collect();
                    rows.sort_by(|a, b| {
                        let order = values[*a].cmp(&values[*b]);
                        // Nulls come first.
                        let is_reversed =
                            descending && values[*a].is_some() && values[*b].is_some();
                        if is_reversed { order.reverse() } else { order }
                    });
                    assert!(
                        rows.is_sorted_by_key(|row| packed[*row]),
                        "{len} {descending} {has_nulls} {max_bits}"
                    );
                }
            }
        }
    }
}
