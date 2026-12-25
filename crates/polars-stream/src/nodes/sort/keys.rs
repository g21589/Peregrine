//! Sort keys as integers.
//!
//! The keys of a row are packed in one integer, together with the number of the row, so that
//! sorting the integers sorts the rows and keeps rows with equal keys in order. This needs few
//! bits, as the range of every key is known by the time that they are packed.

use std::cmp::Ordering;

use polars_arrow::array::{BinaryArray, BinaryViewArray, PrimitiveArray, Utf8ViewArray};
use polars_arrow::bitmap::Bitmap;
use polars_compute::cast::binary_to_binview;
use polars_core::prelude::{Column, DataType};
use polars_utils::IdxSize;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::sync::SyncPtr;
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

    fn compare(&self, i: usize, other: &Self, j: usize) -> Ordering {
        match (&self.values, &other.values) {
            (KeyValues::Ints(a), KeyValues::Ints(b)) => a[i].cmp(&b[j]),
            (KeyValues::Floats(a), KeyValues::Floats(b)) => order_f64(a[i]).cmp(&order_f64(b[j])),
            (KeyValues::Bytes(a), KeyValues::Bytes(b)) => a.value(i).cmp(b.value(j)),
            _ => unreachable!(),
        }
    }
}

/// Equal floats give equal integers, and NaN gives the largest one.
fn order_f64(value: f64) -> u64 {
    let bits = value.to_bits() as i64;
    ((bits ^ ((bits >> 63) as u64 >> 1) as i64) as u64) ^ (1 << 63)
}

fn order_f32(value: f32) -> u64 {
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
        for (layout, part) in self.parts.iter().zip(parts) {
            layout.pack(part, &mut out);
        }
        out
    }
}

impl PartLayout {
    fn pack(&self, part: &KeyPart, out: &mut [u128]) {
        let mask = (1u128 << self.num_bits) - 1;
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
            out[i] = (out[i] << num_bits) | bits;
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

/// The order of rows with equal keys.
#[derive(Clone, Copy, PartialEq)]
pub enum TieOrder {
    /// As in the input.
    Stable,
    /// As the in-memory engine returns them if it sorts with Rayon's unstable sort.
    RayonUnstable,
}

/// Sorts the rows of all blocks and returns their numbers.
pub fn sort_rows(
    blocks: &impl KeyBlocks,
    ranges: &[(&PartRange, &SortKey)],
    tie_order: TieOrder,
) -> Vec<IdxSize> {
    let height: usize = blocks.heights().iter().sum();
    let row_bits = num_bits(height as u64).max(1);
    let layout = KeyLayout::new(ranges.iter().copied(), 128 - row_bits);
    if layout.num_bits() + row_bits <= 64 {
        sort_packed::<u64>(blocks, ranges, &layout, row_bits, tie_order)
    } else {
        sort_packed::<u128>(blocks, ranges, &layout, row_bits, tie_order)
    }
}

const ROWS_PER_TASK: usize = 1 << 17;

fn sort_packed<R: PackedRow>(
    blocks: &impl KeyBlocks,
    ranges: &[(&PartRange, &SortKey)],
    layout: &KeyLayout,
    row_bits: u32,
    tie_order: TieOrder,
) -> Vec<IdxSize> {
    let heights = blocks.heights();
    let mut offsets = Vec::with_capacity(heights.len());
    let mut rows = vec![R::default(); heights.iter().sum()];
    {
        let mut slices = Vec::with_capacity(heights.len());
        let (mut rest, mut offset) = (rows.as_mut_slice(), 0);
        for height in heights {
            let slice;
            (slice, rest) = rest.split_at_mut(height);
            slices.push(slice);
            offsets.push(offset);
            offset += height;
        }
        slices
            .into_par_iter()
            .zip(&offsets)
            .enumerate()
            .for_each(|(block, (rows, offset))| {
                let keys = layout.pack(&blocks.parts(block), rows.len());
                for (i, (row, key)) in rows.iter_mut().zip(keys).enumerate() {
                    *row = R::new(key, (offset + i) as u64, row_bits);
                }
            });
    }
    rows.par_sort_unstable();

    let has_same_bits = |a: &R, b: &R| a.has_same_key(*b, row_bits);
    let has_ties = |is_tie: &(dyn Fn(&R, &R) -> bool + Sync)| {
        rows.par_windows(2).any(|pair| is_tie(&pair[0], &pair[1]))
    };
    let mut other_keys = None;
    if !has_ties(&has_same_bits) {
        // All keys are different.
    } else if layout.is_complete() {
        if tie_order == TieOrder::RayonUnstable {
            let items = reorder_ties(rows, row_bits, has_same_bits);
            return items
                .into_par_iter()
                .map(|item| item as u32 as IdxSize)
                .collect();
        }
    } else {
        // Sorts rows that are equal in the bits that were packed by the rest of their keys.
        let keys = &*other_keys.insert(OtherKeys::new(blocks, &offsets, ranges, layout));
        rows.par_chunk_by_mut(has_same_bits).for_each(|rows| {
            if rows.len() > 1 {
                rows.par_sort_unstable_by(|a, b| {
                    let (a, b) = (a.row(row_bits), b.row(row_bits));
                    keys.compare(a, b).then(a.cmp(&b))
                });
            }
        });
        if tie_order == TieOrder::RayonUnstable {
            let is_tie = |a: &R, b: &R| {
                has_same_bits(a, b) && keys.compare(a.row(row_bits), b.row(row_bits)).is_eq()
            };
            if rows.par_windows(2).any(|pair| is_tie(&pair[0], &pair[1])) {
                let items = reorder_ties(rows, row_bits, is_tie);
                drop(other_keys);
                return items
                    .into_par_iter()
                    .map(|item| item as u32 as IdxSize)
                    .collect();
            }
        }
    }
    drop(other_keys);
    let numbers = rows.par_iter().map(|row| row.row(row_bits) as IdxSize);
    numbers.collect()
}

/// Puts rows with equal keys in the order in which Rayon's unstable sort leaves them. That order
/// only depends on the results of the comparisons, so it is enough to sort numbers that compare
/// like the keys. Returns items that have the row in their lower 32 bits.
fn reorder_ties<R: PackedRow>(
    rows: Vec<R>,
    row_bits: u32,
    is_tie: impl Fn(&R, &R) -> bool + Sync,
) -> Vec<u64> {
    // The position of the first row that has the same keys identifies them.
    let starts_group = |i: usize| i == 0 || !is_tie(&rows[i - 1], &rows[i]);
    let num_tasks = rows.len().div_ceil(ROWS_PER_TASK);
    let task_range = |task: usize| task * ROWS_PER_TASK..rows.len().min((task + 1) * ROWS_PER_TASK);
    let mut group = 0;
    let first_groups: Vec<usize> = (0..num_tasks)
        .into_par_iter()
        .map(|task| task_range(task).rev().find(|i| starts_group(*i)))
        .collect::<Vec<_>>()
        .into_iter()
        .map(|last| {
            let first = group;
            group = last.unwrap_or(group);
            first
        })
        .collect();

    let mut items = vec![0u64; rows.len()];
    let out = unsafe { SyncPtr::new(items.as_mut_ptr()) };
    first_groups
        .into_par_iter()
        .enumerate()
        .for_each(|(task, mut group)| {
            for i in task_range(task) {
                if starts_group(i) {
                    group = i;
                }
                let row = rows[i].row(row_bits);
                // SAFETY: every row occurs once.
                unsafe {
                    out.get()
                        .add(row)
                        .write(((group as u64) << 32) | row as u64)
                };
            }
        });
    drop(rows);
    items.par_sort_unstable_by_key(|item| item >> 32);
    items
}

/// The keys that were not packed completely.
struct OtherKeys<'a> {
    offsets: &'a [usize],
    parts: Vec<Vec<KeyPart>>,
    keys: Vec<&'a SortKey>,
}

impl<'a> OtherKeys<'a> {
    fn new(
        blocks: &impl KeyBlocks,
        offsets: &'a [usize],
        ranges: &[(&PartRange, &'a SortKey)],
        layout: &KeyLayout,
    ) -> Self {
        let first = layout.num_complete;
        Self {
            offsets,
            parts: (0..offsets.len())
                .into_par_iter()
                .map(|block| blocks.parts(block).split_off(first))
                .collect(),
            keys: ranges[first..].iter().map(|(_, key)| *key).collect(),
        }
    }

    fn compare(&self, a: usize, b: usize) -> Ordering {
        let find = |row| {
            let block = self.offsets.partition_point(|offset| *offset <= row) - 1;
            (&self.parts[block], row - self.offsets[block])
        };
        let ((a_parts, i), (b_parts, j)) = (find(a), find(b));
        for ((a, b), key) in a_parts.iter().zip(b_parts).zip(&self.keys) {
            let order = match (a.is_null(i), b.is_null(j)) {
                (true, true) => Ordering::Equal,
                (false, false) if key.descending => b.compare(j, a, i),
                (false, false) => a.compare(i, b, j),
                (a_is_null, _) if a_is_null == key.nulls_last => Ordering::Greater,
                _ => Ordering::Less,
            };
            if order.is_ne() {
                return order;
            }
        }
        Ordering::Equal
    }
}
