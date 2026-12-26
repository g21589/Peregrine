//! Counts the distinct values of large groups.
//!
//! This is faster than sorting them or putting them in a hash table, as it does not branch on the
//! values. All of them are written to the slot of their hash, whether it is free or not. Then the
//! values that find another one in their slot are left for the next round. The slots that were
//! written to are the distinct values that this round counts.

use polars_arrow::array::{Array, BinaryViewArray, PrimitiveArray};
use polars_arrow::bitmap::Bitmap;
use polars_arrow::datatypes::PhysicalType;
use polars_arrow::types::PrimitiveType;
use polars_utils::IdxSize;
use polars_utils::float16::pf16;
use polars_utils::hashing::folded_multiply;
use polars_utils::total_ord::{canonical_f16, canonical_f32, canonical_f64};

/// More values than this are divided by their hash first, so that all slots stay in the cache.
const MAX_VALUES: usize = 1 << 16;
const PART_VALUES: usize = 1 << 13;
const MAX_PART_BITS: u32 = 10;

/// The values that tell whether they repeat, and the slots for them.
const SAMPLE: usize = 1 << 10;
const SAMPLE_SLOTS: usize = 1 << 12;

/// The number of slots for a round of so many distinct values.
fn num_slots(num_values: usize) -> usize {
    (num_values + num_values / 4).next_power_of_two()
}

/// The slots that a round wrote to.
#[derive(Default)]
struct Used(Vec<u64>);

impl Used {
    fn reset(&mut self, num_slots: usize) {
        self.0.clear();
        self.0.resize(num_slots.div_ceil(64), 0);
    }

    #[inline(always)]
    fn insert(&mut self, slot: usize) {
        self.0[slot / 64] |= 1 << (slot % 64);
    }

    fn count(&self) -> usize {
        self.0.iter().map(|bits| bits.count_ones() as usize).sum()
    }
}

/// Values that are equal if their bits are.
trait Key: Copy + Eq + Default {
    /// A hash that is another one in every round.
    fn hash(self, round: u32) -> u64;
}

const SEEDS: [u64; 2] = [0x9E37_79B9_7F4A_7C15, 0xC2B2_AE3D_27D4_EB4F];

impl Key for u64 {
    #[inline(always)]
    fn hash(self, round: u32) -> u64 {
        folded_multiply(self, SEEDS[0].rotate_left(7 * round))
    }
}

impl Key for u128 {
    #[inline(always)]
    fn hash(self, round: u32) -> u64 {
        let [low, high] = [self as u64, (self >> 64) as u64];
        folded_multiply(low ^ SEEDS[0].rotate_left(7 * round), high ^ SEEDS[1])
    }
}

/// Counts distinct keys. Keeps its memory for the next group.
#[derive(Default)]
struct KeyCounter<K> {
    keys: Vec<K>,
    /// The keys by their part.
    divided: Vec<K>,
    slots: Vec<K>,
    used: Used,
}

impl<K: Key> KeyCounter<K> {
    /// The number of distinct values in `self.keys`, which this changes.
    fn count(&mut self) -> usize {
        let Self {
            keys,
            divided,
            slots,
            used,
        } = self;
        let mut keys = &mut keys[..];
        let (mut count, mut round) = (0, 0);
        if keys.len() > SAMPLE_SLOTS {
            used.reset(SAMPLE_SLOTS);
            for key in &keys[..SAMPLE] {
                used.insert(key.hash(0) as usize % SAMPLE_SLOTS);
            }
            let num_used = used.count();
            if num_used <= SAMPLE / 4 {
                // There are probably not many more. If there are, most keys are left.
                (count, keys) = count_round(keys, 2 * num_used, 0, slots, used);
                round = 1;
            }
        }
        if keys.len() <= MAX_VALUES {
            return count + count_keys(keys, round, slots, used);
        }

        let bits = (keys.len() / PART_VALUES).ilog2().min(MAX_PART_BITS);
        // The rounds use the lower bits.
        let part = |key: K| (key.hash(0) >> (u64::BITS - bits)) as usize;
        let mut ends = vec![0; 1 << bits];
        for key in &*keys {
            ends[part(*key)] += 1;
        }
        let mut end = 0;
        for start in &mut ends {
            // Becomes the end as the part is filled.
            end += std::mem::replace(start, end);
        }
        divided.resize(keys.len(), K::default());
        for key in &*keys {
            let end = &mut ends[part(*key)];
            divided[*end] = *key;
            *end += 1;
        }
        let mut start = 0;
        let counts = ends.iter().map(|end| {
            let keys = &mut divided[std::mem::replace(&mut start, *end)..*end];
            count_keys(keys, round, slots, used)
        });
        count + counts.sum::<usize>()
    }
}

/// Counts the distinct keys in rounds, the first of which is `round`.
fn count_keys<K: Key>(
    mut keys: &mut [K],
    mut round: u32,
    slots: &mut Vec<K>,
    used: &mut Used,
) -> usize {
    let mut count = 0;
    while !keys.is_empty() {
        let (counted, left) = count_round(keys, keys.len(), round, slots, used);
        count += counted;
        keys = left;
        round += 1;
    }
    count
}

/// Counts some of the distinct keys, of which there are about `num_distinct`. Also returns all keys
/// that are different from those.
fn count_round<'a, K: Key>(
    keys: &'a mut [K],
    num_distinct: usize,
    round: u32,
    slots: &mut Vec<K>,
    used: &mut Used,
) -> (usize, &'a mut [K]) {
    let num_slots = num_slots(num_distinct.min(MAX_VALUES));
    if slots.len() < num_slots {
        slots.resize(num_slots, K::default());
    }
    // Tells the compiler that all slots are in-bounds.
    let slots = &mut slots[..num_slots];
    let slot = |key: K| key.hash(round) as usize & (num_slots - 1);
    used.reset(num_slots);
    for key in &*keys {
        slots[slot(*key)] = *key;
        used.insert(slot(*key));
    }
    let mut num_left = 0;
    for i in 0..keys.len() {
        let key = keys[i];
        keys[num_left] = key;
        num_left += (slots[slot(key)] != key) as usize;
    }
    (used.count(), &mut keys[..num_left])
}

/// Counts the distinct values of one group after the other.
#[derive(Default)]
pub struct DistinctCounter {
    keys: KeyCounter<u64>,
    wide_keys: KeyCounter<u128>,
}

impl DistinctCounter {
    /// The number of distinct values in these rows, null included. Fails for types that have no
    /// fast way to count, and for strings that are not in their views.
    ///
    /// # Safety
    /// The rows must be in-bounds.
    pub unsafe fn count(
        &mut self,
        values: &dyn Array,
        rows: impl ExactSizeIterator<Item = IdxSize> + Clone,
    ) -> Option<IdxSize> {
        let validity = values.validity().filter(|v| v.unset_bits() > 0);
        let num_rows = rows.len();

        macro_rules! count {
            ($counter:ident, $t:ty, $key:expr) => {{
                let values = values
                    .as_any()
                    .downcast_ref::<PrimitiveArray<$t>>()?
                    .values();
                let counter = &mut self.$counter;
                // SAFETY: function invariant.
                unsafe {
                    gather(&mut counter.keys, rows, validity, |row| {
                        let key: fn($t) -> _ = $key;
                        key(*values.get_unchecked(row))
                    });
                }
                (counter.keys.len(), counter.count())
            }};
        }
        let (num_valid, num_values) = match values.dtype().to_physical_type() {
            PhysicalType::Primitive(PrimitiveType::Int8) => count!(keys, i8, |v| v as u64),
            PhysicalType::Primitive(PrimitiveType::Int16) => count!(keys, i16, |v| v as u64),
            PhysicalType::Primitive(PrimitiveType::Int32) => count!(keys, i32, |v| v as u64),
            PhysicalType::Primitive(PrimitiveType::Int64) => count!(keys, i64, |v| v as u64),
            PhysicalType::Primitive(PrimitiveType::UInt8) => count!(keys, u8, |v| v as u64),
            PhysicalType::Primitive(PrimitiveType::UInt16) => count!(keys, u16, |v| v as u64),
            PhysicalType::Primitive(PrimitiveType::UInt32) => count!(keys, u32, |v| v as u64),
            PhysicalType::Primitive(PrimitiveType::UInt64) => count!(keys, u64, |v| v),
            PhysicalType::Primitive(PrimitiveType::Int128) => {
                count!(wide_keys, i128, |v| v as u128)
            },
            PhysicalType::Primitive(PrimitiveType::UInt128) => count!(wide_keys, u128, |v| v),
            PhysicalType::Primitive(PrimitiveType::Float16) => {
                count!(keys, pf16, |v| canonical_f16(v).0.to_bits() as u64)
            },
            PhysicalType::Primitive(PrimitiveType::Float32) => {
                count!(keys, f32, |v| canonical_f32(v).to_bits() as u64)
            },
            PhysicalType::Primitive(PrimitiveType::Float64) => {
                count!(keys, f64, |v| canonical_f64(v).to_bits())
            },
            PhysicalType::BinaryView => {
                let views = values.as_any().downcast_ref::<BinaryViewArray>()?.views();
                let counter = &mut self.wide_keys;
                // SAFETY: function invariant.
                let is_inline =
                    |row: IdxSize| unsafe { views.get_unchecked(row as usize) }.is_inline();
                // Mostly tells at once.
                if !rows.clone().take(16).all(is_inline) {
                    return None;
                }
                let mut is_inline = true;
                // SAFETY: function invariant.
                unsafe {
                    gather(&mut counter.keys, rows, validity, |row| {
                        let view = *views.get_unchecked(row);
                        is_inline &= view.is_inline();
                        view.as_u128()
                    });
                }
                if !is_inline {
                    return None;
                }
                // The views have the whole values.
                (counter.keys.len(), counter.count())
            },
            _ => return None,
        };
        let has_null = num_valid < num_rows;
        Some((num_values + has_null as usize) as IdxSize)
    }
}

/// Replaces `out` with the keys of the rows that are not null.
///
/// # Safety
/// The rows must be in-bounds of the validity.
#[inline(always)]
unsafe fn gather<K>(
    out: &mut Vec<K>,
    rows: impl ExactSizeIterator<Item = IdxSize>,
    validity: Option<&Bitmap>,
    mut key: impl FnMut(usize) -> K,
) {
    out.clear();
    match validity {
        None => out.extend(rows.map(|row| key(row as usize))),
        Some(validity) => {
            let is_valid = |row: &usize| unsafe { validity.get_bit_unchecked(*row) };
            out.extend(rows.map(|row| row as usize).filter(is_valid).map(key));
        },
    }
}

#[cfg(test)]
mod tests {
    use polars_utils::aliases::{InitHashMaps, PlHashSet};

    use super::*;

    /// Compares counts of rows in no order with those of a hash set.
    fn check(counter: &mut DistinctCounter, values: &dyn Array, key: impl Fn(usize) -> String) {
        let len = values.len();
        for num_rows in [0, 1, len / 3, len] {
            let rows = (0..num_rows).map(|i| (i * 7919 % len.max(1)) as IdxSize);
            let mut expected = PlHashSet::new();
            for row in rows.clone() {
                expected.insert((!values.is_null(row as usize)).then(|| key(row as usize)));
            }
            let count = unsafe { counter.count(values, rows) };
            assert_eq!(count, Some(expected.len() as IdxSize));
        }
    }

    #[test]
    fn counts() {
        let counter = &mut DistinctCounter::default();
        for len in [1usize, 100, 5000, 80_000] {
            for num_values in [1, 3, 600, 50_000, 1 << 40] {
                for has_nulls in [false, true] {
                    let value = |i: usize| {
                        let value = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 20;
                        (!has_nulls || i % 7 != 3).then_some(value % num_values)
                    };
                    let ints: PrimitiveArray<i64> =
                        (0..len).map(|i| value(i).map(|v| v as i64 - 2)).collect();
                    check(counter, &ints, |i| ints.value(i).to_string());
                    let ints: PrimitiveArray<i8> =
                        (0..len).map(|i| value(i).map(|v| v as i8)).collect();
                    check(counter, &ints, |i| ints.value(i).to_string());
                    let wide: PrimitiveArray<i128> = (0..len)
                        .map(|i| value(i).map(|v| (v as i128 - 2) << 60))
                        .collect();
                    check(counter, &wide, |i| wide.value(i).to_string());
                    let floats: PrimitiveArray<f64> =
                        (0..len).map(|i| value(i).map(|v| v as f64 / 4.0)).collect();
                    check(counter, &floats, |i| floats.value(i).to_string());
                    let strings = |prefix: &str| {
                        let string = |v| format!("{prefix}{}", v % 1_000_000_000);
                        let strings: Vec<_> = (0..len).map(|i| value(i).map(string)).collect();
                        BinaryViewArray::from_slice(strings)
                    };
                    let short = strings("id-");
                    check(counter, &short, |i| format!("{:?}", short.value(i)));
                    // These are not in their views.
                    let long = strings("a longer prefix ");
                    let count = unsafe { counter.count(&long, 0..len as IdxSize) };
                    assert_eq!(count, None);
                }
            }
        }
    }

    #[test]
    fn starts_with_equal_values() {
        let counter = &mut DistinctCounter::default();
        for num_equal in [1000, 5000] {
            let values = (0..200_000).map(|i: i64| (i - num_equal).max(0));
            let array = PrimitiveArray::from_vec(values.collect());
            let count = unsafe { counter.count(&array, 0..200_000) };
            assert_eq!(count, Some(200_000 - num_equal as IdxSize));
        }
    }

    #[test]
    fn floats() {
        let counter = &mut DistinctCounter::default();
        let values = [0.0, -0.0, f64::NAN, -f64::NAN, 1.0, f64::INFINITY, 1.0];
        let array = PrimitiveArray::from_vec(values.to_vec());
        assert_eq!(unsafe { counter.count(&array, 0..7) }, Some(4));
        let array = PrimitiveArray::from_vec(values.map(|v| v as f32).to_vec());
        assert_eq!(unsafe { counter.count(&array, 0..7) }, Some(4));
        let array = PrimitiveArray::from([None, Some(0u32), None]);
        assert_eq!(unsafe { counter.count(&array, 0..3) }, Some(2));
        let array = BinaryViewArray::from_slice([Some(""), None, Some("\0"), Some("")]);
        assert_eq!(unsafe { counter.count(&array, 0..4) }, Some(3));
    }
}
