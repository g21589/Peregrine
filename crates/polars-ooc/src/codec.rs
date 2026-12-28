//! A compact format for arrays in memory of which any value can be read without reading others.
//!
//! It is made for speed: most columns are integers that need far fewer bits than their type
//! has. Integers are packed in blocks of [`BLOCK`] values as offsets from the smallest one, or
//! from a line where they ascend or descend. Floats that are short decimals are packed as
//! integers, as are strings that differ only in some digits, such as dates or padded numbers.
//! Strings that repeat are packed as numbers in a dictionary, and all others are compressed with
//! FSST.

use std::hash::BuildHasher;
use std::mem::MaybeUninit;
use std::ops::Range;
use std::sync::{Arc, Mutex};

use fsst::{Compressor, Decompressor, Symbol};
use polars_arrow::array::{Array, BinaryViewArray, PrimitiveArray, View};
use polars_arrow::bitmap::{Bitmap, BitmapBuilder};
use polars_arrow::datatypes::ArrowDataType;
use polars_arrow::types::NativeType;
use polars_buffer::Buffer;
use polars_parquet::parquet::encoding::bitpacked::{Unpackable, encode};
use polars_utils::aliases::PlRandomState;
use polars_utils::hashing::folded_multiply;
use polars_utils::mem::prefetch::prefetch_l1;
use polars_utils::vec::PushUnchecked;

const BLOCK_BITS: usize = 10;
const BLOCK: usize = 1 << BLOCK_BITS;
/// The values that are packed together.
const PACK: usize = 64;
/// So that eight bytes can be read from the position of any value.
const PADDING: usize = 8;

/// When rows are read in no order, their values are not in the cache. These are the rows ahead to
/// load the place of a value, and the value itself.
const PREFETCH_PLACE: usize = 32;
const PREFETCH_VALUE: usize = 16;

/// The place of a row in a list of chunks.
#[derive(Clone, Copy, Debug)]
pub struct RowRef {
    pub chunk: u32,
    pub row: u32,
}

/// Rows to read from a list of chunks.
#[derive(Clone, Copy, Debug)]
pub enum Rows<'a> {
    /// Rows in no order.
    Single(&'a [RowRef]),
    /// Numbers of rows in their chunks, of which many that follow each other are in the same chunk.
    /// This is faster.
    Runs(&'a [u32], &'a [RowRun]),
}

/// Rows that are in the same chunk.
#[derive(Clone, Copy, Debug)]
pub struct RowRun {
    pub chunk: u32,
    /// The number of rows up to the end of this run.
    pub end: u32,
}

impl Rows<'_> {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Single(rows) => rows.len(),
            Self::Runs(rows, _) => rows.len(),
        }
    }

    /// Calls `f` with the number of the chunk, the chunk and the number of the row there, for every
    /// row. Loads the values of the rows after it into the cache, which are in these integers.
    ///
    /// # Safety
    /// The rows must be in-bounds.
    #[inline(always)]
    unsafe fn for_each<T>(
        &self,
        chunks: &[&T],
        ints: impl Fn(&T) -> &Ints,
        mut f: impl FnMut(usize, &T, usize),
    ) {
        match self {
            Self::Single(rows) => {
                for (i, at) in rows.iter().enumerate() {
                    unsafe {
                        prefetch(rows, i, |chunk| ints(chunks.get_unchecked(chunk)));
                        let chunk = at.chunk as usize;
                        f(chunk, chunks.get_unchecked(chunk), at.row as usize);
                    }
                }
            },
            Self::Runs(rows, runs) => {
                let mut start = 0;
                for run in *runs {
                    let rows = &rows[start..run.end as usize];
                    start = run.end as usize;
                    let chunk = unsafe { chunks.get_unchecked(run.chunk as usize) };
                    let ints = ints(chunk);
                    for (i, row) in rows.iter().enumerate() {
                        if let Some(row) = rows.get(i + PREFETCH_VALUE) {
                            // The place is in the cache already, as few blocks are used.
                            unsafe { ints.prefetch_value(*row as usize) };
                        }
                        f(run.chunk as usize, chunk, *row as usize);
                    }
                }
            },
        }
    }
}

/// Integers of up to 64 bits, by their bits.
pub struct Ints {
    len: usize,
    blocks: Vec<IntBlock>,
    /// Ends with [`PADDING`].
    data: Vec<u8>,
}

/// Value `i` of a block is `base + slope * i / 2^SLOPE_BITS + packed[i]`.
#[derive(Clone, Copy)]
struct IntBlock {
    base: u64,
    slope: i64,
    /// Where the packed values start in the data.
    start: usize,
    num_bits: u8,
    /// If this is not [`NOT_DECIMAL`], the values are `float * 10^num_decimals`.
    num_decimals: u8,
}

const NOT_DECIMAL: u8 = u8::MAX;
const SLOPE_BITS: u32 = BLOCK_BITS as u32;
/// The largest difference between the values of a block that has a slope.
const MAX_SLOPE_RANGE: u64 = 1 << 40;

fn num_bits(value: u64) -> u8 {
    (64 - value.leading_zeros()) as u8
}

impl IntBlock {
    #[inline(always)]
    fn line(&self, i: usize) -> u64 {
        self.base
            .wrapping_add(((self.slope * i as i64) >> SLOPE_BITS) as u64)
    }
}

impl Ints {
    fn new(len: usize) -> Self {
        Self {
            len,
            blocks: Vec::with_capacity(len.div_ceil(BLOCK)),
            data: Vec::new(),
        }
    }

    /// Adds a block, which has [`BLOCK`] values unless it is the last one.
    fn push(&mut self, values: &mut [u64], num_decimals: u8) {
        let (mut min, mut max) = (u64::MAX, 0);
        for &value in &*values {
            min = min.min(value);
            max = max.max(value);
        }
        let mut block = IntBlock {
            base: min,
            slope: 0,
            start: self.data.len(),
            num_bits: num_bits(max - min),
            num_decimals,
        };

        let last = values.len() - 1;
        let step = values[last].wrapping_sub(values[0]) as i64;
        if block.num_bits > 1
            && max - min < MAX_SLOPE_RANGE
            && step.unsigned_abs() >= (max - min) / 2
        {
            let line = IntBlock {
                base: values[0],
                slope: (step << SLOPE_BITS) / last as i64,
                ..block
            };
            let (mut min, mut max) = (i64::MAX, i64::MIN);
            for (i, &value) in values.iter().enumerate() {
                let offset = value.wrapping_sub(line.line(i)) as i64;
                min = min.min(offset);
                max = max.max(offset);
            }
            let num_bits = num_bits(max.wrapping_sub(min) as u64);
            if num_bits < block.num_bits {
                block = IntBlock {
                    base: line.base.wrapping_add(min as u64),
                    num_bits,
                    ..line
                };
            }
        }

        // Then every value is in the eight bytes from the one that it starts in.
        if block.num_bits > 56 {
            block.num_bits = 64;
        }
        if block.num_bits > 0 {
            if block.slope == 0 {
                values.iter_mut().for_each(|value| *value -= block.base);
            } else {
                for (i, value) in values.iter_mut().enumerate() {
                    *value = value.wrapping_sub(block.line(i));
                }
            }
            let num_packs = values.len().div_ceil(PACK);
            let size = num_packs * PACK / 8 * block.num_bits as usize;
            self.reserve_for(size);
            self.data.resize(block.start + size, 0);
            encode(
                values,
                block.num_bits as usize,
                &mut self.data[block.start..],
            );
        }
        self.blocks.push(block);
    }

    /// Makes room for the data of the next block. Also for the ones after it, as if they were like
    /// those so far: columns are compressed in small parts, and growing in many steps takes as long
    /// as the compression.
    fn reserve_for(&mut self, size: usize) {
        let (len, capacity) = (self.data.len(), self.data.capacity());
        if len + size <= capacity {
            return;
        }
        let num_blocks = self.len.div_ceil(BLOCK);
        let expected = (len + size) * num_blocks / (self.blocks.len() + 1);
        let expected = (expected + expected / 16).max(capacity + capacity / 4);
        self.data.reserve_exact(expected + PADDING - len);
    }

    fn from_values(mut values: Vec<u64>) -> Self {
        let mut out = Self::new(values.len());
        for block in values.chunks_mut(BLOCK) {
            out.push(block, NOT_DECIMAL);
        }
        out.finish()
    }

    fn finish(mut self) -> Self {
        self.data.resize(self.data.len() + PADDING, 0);
        self.data.shrink_to_fit();
        self
    }

    fn size(&self) -> usize {
        self.data.len() + self.blocks.len() * size_of::<IntBlock>()
    }

    /// The bits of a value and the decimals that they have.
    ///
    /// # Safety
    /// `i` must be in-bounds.
    #[inline(always)]
    unsafe fn get_unchecked(&self, i: usize) -> (u64, u8) {
        debug_assert!(i < self.len);
        let block = unsafe { self.blocks.get_unchecked(i >> BLOCK_BITS) };
        let i = i & (BLOCK - 1);
        let num_bits = block.num_bits as usize;
        let bit = i * num_bits;
        // SAFETY: the data is padded.
        let bytes = unsafe {
            let start = self.data.as_ptr().add(block.start + bit / 8);
            start.cast::<[u8; 8]>().read()
        };
        let mask = !u64::MAX.checked_shl(num_bits as u32).unwrap_or(0);
        let packed = (u64::from_le_bytes(bytes) >> (bit % 8)) & mask;
        (block.line(i).wrapping_add(packed), block.num_decimals)
    }

    /// Loads where the value is into the cache.
    #[inline(always)]
    fn prefetch_place(&self, i: usize) {
        prefetch_l1(self.blocks.as_ptr().wrapping_add(i >> BLOCK_BITS).cast());
    }

    /// Loads the value into the cache.
    ///
    /// # Safety
    /// `i` must be in-bounds.
    #[inline(always)]
    unsafe fn prefetch_value(&self, i: usize) {
        debug_assert!(i < self.len);
        let block = unsafe { self.blocks.get_unchecked(i >> BLOCK_BITS) };
        let bit = (i & (BLOCK - 1)) * block.num_bits as usize;
        prefetch_l1(self.data.as_ptr().wrapping_add(block.start + bit / 8));
    }

    /// Calls `f` with these values, block by block.
    fn for_each(&self, rows: Range<usize>, mut f: impl FnMut(&[u64], u8)) {
        assert!(rows.start <= rows.end && rows.end <= self.len);
        if rows.is_empty() {
            return;
        }
        let mut values = [0u64; BLOCK];
        for i in rows.start / BLOCK..rows.end.div_ceil(BLOCK) {
            let block = &self.blocks[i];
            let first = i * BLOCK;
            let len = (rows.end - first).min(BLOCK);
            let num_bits = block.num_bits as usize;
            if num_bits == 0 {
                values = [0; BLOCK];
            } else {
                let packs = values[..len.next_multiple_of(PACK)].chunks_exact_mut(PACK);
                let data = self.data[block.start..].chunks_exact(PACK / 8 * num_bits);
                for (values, packed) in packs.zip(data) {
                    u64::unpack(packed, num_bits, values.try_into().unwrap());
                }
            }
            if block.slope == 0 {
                values[..len]
                    .iter_mut()
                    .for_each(|value| *value = value.wrapping_add(block.base));
            } else {
                for (i, value) in values[..len].iter_mut().enumerate() {
                    *value = value.wrapping_add(block.line(i));
                }
            }
            f(
                &values[rows.start.saturating_sub(first)..len],
                block.num_decimals,
            );
        }
    }
}

/// A type that [`Ints`] can store.
pub trait Packable: NativeType {
    /// Maps values to integers, so that close values are close integers.
    fn to_bits(self) -> u64;
    fn from_bits(bits: u64) -> Self;

    /// The number of decimals of all `values`, if it is worth storing them as decimals.
    fn num_decimals(_values: &[Self]) -> Option<u8> {
        None
    }
    /// Writes the values as decimals to `out`, of which the first are as long as `values`. Returns
    /// whether all are exact.
    fn write_decimals(_values: &[Self], _factor: f64, _out: &mut [u64]) -> bool {
        false
    }
    fn decode(bits: u64, _num_decimals: u8) -> Self {
        Self::from_bits(bits)
    }
}

macro_rules! packable {
    ($t:ty, $unsigned:ty, $flip:expr) => {
        impl Packable for $t {
            #[inline(always)]
            fn to_bits(self) -> u64 {
                (self as $unsigned ^ $flip) as u64
            }

            #[inline(always)]
            fn from_bits(bits: u64) -> Self {
                (bits as $unsigned ^ $flip) as $t
            }
        }
    };
}

packable!(u8, u8, 0);
packable!(u16, u16, 0);
packable!(u32, u32, 0);
packable!(u64, u64, 0);
packable!(i8, u8, 1 << 7);
packable!(i16, u16, 1 << 15);
packable!(i32, u32, 1 << 31);
packable!(i64, u64, 1 << 63);

const MAX_DECIMALS: u8 = 6;
const FACTORS: [f64; MAX_DECIMALS as usize + 1] = [1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6];
/// Integers up to this size and their neighbors are exact in a float.
const MAX_DECIMAL: f64 = (1u64 << 51) as f64;
/// The sum of this and an integer up to that size has the integer in its last bits. Other than
/// casts, this works for four values at a time.
const INTEGER_OFFSET: f64 = (3u64 << 51) as f64;
/// From the bits of such a sum to an unsigned integer that has the same order as the signed one.
const TO_UNSIGNED: u64 = (1u64 << 63).wrapping_sub(INTEGER_OFFSET.to_bits());

macro_rules! packable_float {
    ($t:ty) => {
        impl Packable for $t {
            #[inline(always)]
            fn to_bits(self) -> u64 {
                <$t>::to_bits(self) as u64
            }

            #[inline(always)]
            fn from_bits(bits: u64) -> Self {
                <$t>::from_bits(bits as _)
            }

            fn num_decimals(values: &[Self]) -> Option<u8> {
                let mut decimals = [0; BLOCK];
                (0..=MAX_DECIMALS)
                    .find(|n| Self::write_decimals(values, FACTORS[*n as usize], &mut decimals))
            }

            fn write_decimals(values: &[Self], factor: f64, out: &mut [u64]) -> bool {
                let mut are_exact = true;
                for (out, value) in out.iter_mut().zip(values) {
                    // The addition makes negative zero positive, so that it is not exact.
                    let decimal = (*value as f64 * factor).round_ties_even() + 0.0;
                    // Fails for NaN too.
                    are_exact &= (decimal.abs() <= MAX_DECIMAL)
                        & (<$t>::to_bits((decimal / factor) as $t) == <$t>::to_bits(*value));
                    *out = (decimal + INTEGER_OFFSET)
                        .to_bits()
                        .wrapping_add(TO_UNSIGNED);
                }
                are_exact
            }

            #[inline(always)]
            fn decode(bits: u64, num_decimals: u8) -> Self {
                match FACTORS.get(num_decimals as usize) {
                    Some(factor) => {
                        let sum = f64::from_bits(bits.wrapping_sub(TO_UNSIGNED));
                        ((sum - INTEGER_OFFSET) / factor) as $t
                    },
                    None => <Self as Packable>::from_bits(bits),
                }
            }
        }
    };
}

packable_float!(f32);
packable_float!(f64);

impl Ints {
    fn compress<T: Packable>(values: &[T], validity: Option<&Bitmap>) -> Self {
        let mut out = Self::new(values.len());
        let mut buffer = [0u64; BLOCK];
        // Whether the last block had decimals, to not try in vain time and again.
        let mut num_decimals = T::num_decimals(&values[..values.len().min(PACK)]);
        for (i, block) in values.chunks(BLOCK).enumerate() {
            let mut filled = [T::default(); BLOCK];
            let mut block = block;
            if let Some(validity) = validity {
                // The values under nulls can be anything.
                let validity = validity.clone().sliced(i * BLOCK, block.len());
                let mut last = validity
                    .iter()
                    .position(|v| v)
                    .map_or(T::default(), |i| block[i]);
                for ((out, value), is_valid) in filled.iter_mut().zip(block).zip(validity.iter()) {
                    if is_valid {
                        last = *value;
                    }
                    *out = last;
                }
                block = &filled[..block.len()];
            }

            let buffer = &mut buffer[..block.len()];
            if let Some(n) = num_decimals {
                if T::write_decimals(block, FACTORS[n as usize], buffer) {
                    out.push(buffer, n);
                    continue;
                }
                num_decimals = T::num_decimals(block);
            }
            for (out, value) in buffer.iter_mut().zip(block) {
                *out = value.to_bits();
            }
            out.push(buffer, NOT_DECIMAL);
        }
        out.finish()
    }

    fn decompress<T: Packable>(&self, rows: Range<usize>) -> Vec<T> {
        let mut out = Vec::with_capacity(rows.len());
        self.for_each(rows, |values, num_decimals| {
            if num_decimals == NOT_DECIMAL {
                out.extend(values.iter().map(|v| T::from_bits(*v)))
            } else {
                // Known before the loop, this divides four values at a time.
                assert!(num_decimals <= MAX_DECIMALS);
                out.extend(values.iter().map(|v| T::decode(*v, num_decimals)))
            }
        });
        out
    }
}

/// Loads the values for some of the rows after row `i` into the cache.
///
/// # Safety
/// The rows must be in-bounds.
#[inline(always)]
unsafe fn prefetch<'a>(rows: &[RowRef], i: usize, ints: impl Fn(usize) -> &'a Ints) {
    if let Some(at) = rows.get(i + PREFETCH_PLACE) {
        ints(at.chunk as usize).prefetch_place(at.row as usize);
        // This one is in the list as well.
        let at = unsafe { rows.get_unchecked(i + PREFETCH_VALUE) };
        unsafe { ints(at.chunk as usize).prefetch_value(at.row as usize) };
    }
}

/// At most so many values tell whether they repeat.
const MAX_SAMPLED_NUMBERS: usize = 1024;
/// With random values from a set, fewer that are in the sample again are from too large a set.
const MIN_REPEATED_NUMBERS: usize = 24;
/// Fewer values are not worth a dictionary.
const MIN_NUMBERS: usize = 4096;

pub struct CompressedPrimitive {
    /// The values, or their numbers in `dictionary`.
    values: Ints,
    /// The bits of different values, if they repeat and are hard to pack, such as the mean of its
    /// group in every row.
    dictionary: Option<Box<[u64]>>,
    validity: Option<Bitmap>,
}

impl CompressedPrimitive {
    pub fn new<T: Packable>(array: &PrimitiveArray<T>) -> Self {
        let validity = array.validity().filter(|v| v.unset_bits() > 0);
        let mut values = Ints::compress(array.values(), validity);
        let mut dictionary = None;
        // Few bits for a value cannot get much fewer.
        let max_size = values.size() / 4 * 3;
        if size_of::<T>() >= 4
            && values.size() > 2 * array.len()
            && let Some((numbers, different)) =
                Self::to_dictionary(array.values(), validity, max_size)
            && numbers.size() + size_of_val(&*different) < max_size
        {
            values = numbers;
            dictionary = Some(different);
        }
        Self {
            values,
            dictionary,
            validity: validity.map(compact),
        }
    }

    /// Finds the numbers of the values if they repeat. Nulls get any number. Does not try if the
    /// result is likely to be larger than `max_size`.
    fn to_dictionary<T: Packable>(
        values: &[T],
        validity: Option<&Bitmap>,
        max_size: usize,
    ) -> Option<(Ints, Box<[u64]>)> {
        if values.len() < MIN_NUMBERS {
            return None;
        }
        // If there are `n` different values, about `k * k / (2 * n)` of `k` in the sample repeat.
        // This `k` finds up to a sixth as many different values as there are values.
        let num_sampled = (8 * values.len()).isqrt().min(MAX_SAMPLED_NUMBERS);
        let hash = |bits: u64| {
            folded_multiply(bits ^ 0x9E37_79B9_7F4A_7C15, 0xC2B2_AE3D_27D4_EB4F) as usize
        };
        // Not always the same place in the steps, as values can repeat at some distance.
        let step = values.len() / num_sampled;
        let mut sample: Vec<u64> = (0..num_sampled)
            .map(|i| values[i * step + hash(i as u64) % step].to_bits())
            .collect();
        sample.sort_unstable();
        sample.dedup();
        let num_repeated = num_sampled - sample.len();
        if num_repeated < MIN_REPEATED_NUMBERS {
            return None;
        }
        let num_different = if num_repeated < num_sampled / 4 {
            num_sampled * num_sampled / (2 * num_repeated)
        } else {
            sample.len()
        };
        let min_bits = num_different.ilog2() as usize;
        if values.len() * min_bits / 8 + sample.len() * size_of::<u64>() > max_size {
            return None;
        }

        let mut different = Vec::new();
        // The numbers of the values from the place on where their hash points to. At least half of
        // the slots are free.
        let mut slots = vec![NO_VALUE; 4 * MAX_SAMPLED_NUMBERS];
        let mut numbers = Vec::with_capacity(values.len());
        for (i, value) in values.iter().enumerate() {
            if validity.is_some_and(|validity| !validity.get_bit(i)) {
                numbers.push(numbers.last().copied().unwrap_or(0));
                continue;
            }
            let bits = value.to_bits();
            let mut slot = hash(bits) & (slots.len() - 1);
            let number = loop {
                let number = slots[slot];
                if number == NO_VALUE {
                    break different.len() as u32;
                }
                if different[number as usize] == bits {
                    break number;
                }
                slot = (slot + 1) & (slots.len() - 1);
            };
            if number as usize == different.len() {
                different.push(bits);
                slots[slot] = number;
                if different.len() > values.len() / 4 {
                    return None;
                }
                if slots.len() < 2 * different.len() {
                    slots = vec![NO_VALUE; 2 * slots.len()];
                    for (number, bits) in different.iter().enumerate() {
                        let mut slot = hash(*bits) & (slots.len() - 1);
                        while slots[slot] != NO_VALUE {
                            slot = (slot + 1) & (slots.len() - 1);
                        }
                        slots[slot] = number as u32;
                    }
                }
            }
            numbers.push(number as u64);
        }
        (!different.is_empty()).then(|| (Ints::from_values(numbers), different.into()))
    }

    pub fn decompress<T: Packable>(
        &self,
        dtype: ArrowDataType,
        rows: Range<usize>,
    ) -> PrimitiveArray<T> {
        let values: Vec<T> = match &self.dictionary {
            None => self.values.decompress(rows.clone()),
            Some(different) => {
                let mut out = Vec::with_capacity(rows.len());
                self.values.for_each(rows.clone(), |numbers, _| {
                    let values = numbers.iter().map(|number| different[*number as usize]);
                    out.extend(values.map(T::from_bits));
                });
                out
            },
        };
        PrimitiveArray::new(
            dtype,
            values.into(),
            slice_validity(self.validity.as_ref(), rows),
        )
    }

    /// Reads rows from chunks of the same type.
    ///
    /// # Safety
    /// The rows must be in-bounds.
    pub unsafe fn take<T: Packable>(
        chunks: &[&Self],
        rows: Rows,
        dtype: ArrowDataType,
    ) -> PrimitiveArray<T> {
        let mut values: Vec<T> = Vec::with_capacity(rows.len());
        unsafe {
            rows.for_each(
                chunks,
                |chunk| &chunk.values,
                |_, chunk, row| {
                    let (bits, num_decimals) = chunk.values.get_unchecked(row);
                    values.push_unchecked(match &chunk.dictionary {
                        None => T::decode(bits, num_decimals),
                        // The values of nulls are in the dictionary too, if there is any.
                        Some(different) => {
                            T::from_bits(different.get(bits as usize).copied().unwrap_or(0))
                        },
                    });
                },
            )
        };
        let validity = unsafe { take_validity(chunks, rows, |chunk| chunk.validity.as_ref()) };
        PrimitiveArray::new(dtype, values.into(), validity)
    }

    /// The bits of the last value. Panics if there is none.
    pub fn last(&self) -> u64 {
        // SAFETY: it is in-bounds, as this checks.
        let last = self.values.len.checked_sub(1).unwrap();
        let (bits, _) = unsafe { self.values.get_unchecked(last) };
        match &self.dictionary {
            None => bits,
            Some(different) => different[bits as usize],
        }
    }

    pub fn size(&self) -> usize {
        self.values.size()
            + self.dictionary.as_deref().map_or(0, size_of_val)
            + validity_size(self.validity.as_ref())
    }
}

/// Copies a bitmap that can be a slice of a large one.
pub fn compact(bitmap: &Bitmap) -> Bitmap {
    let mut out = BitmapBuilder::with_capacity(bitmap.len());
    out.extend_from_bitmap(bitmap);
    out.freeze()
}

/// The validity of some of the rows.
pub fn slice_validity(validity: Option<&Bitmap>, rows: Range<usize>) -> Option<Bitmap> {
    let validity = validity?.clone().sliced(rows.start, rows.len());
    (validity.unset_bits() > 0).then_some(validity)
}

pub fn validity_size(validity: Option<&Bitmap>) -> usize {
    validity.map_or(0, |v| v.len().div_ceil(8))
}

/// # Safety
/// The rows must be in-bounds.
pub unsafe fn take_validity<T>(
    chunks: &[&T],
    rows: Rows,
    validity: impl Fn(&T) -> Option<&Bitmap>,
) -> Option<Bitmap> {
    let validities: Vec<_> = chunks.iter().map(|chunk| validity(chunk)).collect();
    if validities.iter().all(|v| v.is_none()) {
        return None;
    }
    let out = unsafe { take_bits(&validities, rows) };
    (out.unset_bits() > 0).then_some(out)
}

/// Reads rows of bitmaps. Those that are missing have only ones.
///
/// # Safety
/// The rows must be in-bounds.
pub unsafe fn take_bits(chunks: &[Option<&Bitmap>], rows: Rows) -> Bitmap {
    match rows {
        Rows::Single(rows) => {
            let bit = |at: &RowRef| unsafe {
                chunks[at.chunk as usize].is_none_or(|v| v.get_bit_unchecked(at.row as usize))
            };
            rows.iter().map(bit).collect()
        },
        Rows::Runs(rows, runs) => {
            let mut out = BitmapBuilder::with_capacity(rows.len());
            let mut start = 0;
            for run in runs {
                let rows = &rows[start..run.end as usize];
                start = run.end as usize;
                match chunks[run.chunk as usize] {
                    None => out.extend_constant(rows.len(), true),
                    Some(bits) => {
                        for row in rows {
                            // SAFETY: there is space for all rows.
                            unsafe { out.push_unchecked(bits.get_bit_unchecked(*row as usize)) };
                        }
                    },
                }
            }
            out.freeze()
        },
    }
}

/// Strings or binary values.
pub struct CompressedBinary {
    len: usize,
    values: BinaryValues,
    validity: Option<Bitmap>,
}

enum BinaryValues {
    /// Positions of the values in a dictionary.
    Dictionary(Ints, BinaryViewArray),
    /// Values that are the same except for some digits, which are stored as a number.
    Numbers(Template, Ints),
    /// The offset of every value and of the end, in bytes that are compressed if there are
    /// symbols.
    Bytes(Ints, Vec<u8>, Option<Arc<Symbols>>),
}

impl BinaryValues {
    /// What is read first for a value.
    #[inline(always)]
    fn ints(&self) -> &Ints {
        match self {
            Self::Dictionary(ints, _) | Self::Numbers(_, ints) | Self::Bytes(ints, _, _) => ints,
        }
    }
}

struct Symbols {
    symbols: [Symbol; 255],
    lengths: [u8; 255],
}

impl Symbols {
    /// Adds the value to `out`.
    #[inline(always)]
    fn decompress(&self, value: &[u8], out: &mut ViewBuilder) {
        let decompressor = Decompressor::new(&self.symbols, &self.lengths);
        // It writes whole words.
        let max_len = decompressor.max_decompression_capacity(value) + WORD;
        out.push_with(max_len, |bytes| decompressor.decompress_into(value, bytes));
    }
}

/// Symbols for the values of several columns. To find new ones for a column that is as small as the
/// sample takes much longer than to compress it.
#[derive(Default)]
pub struct SharedSymbols(Mutex<Option<Arc<FoundSymbols>>>);

struct FoundSymbols {
    compressor: Compressor,
    symbols: Arc<Symbols>,
    /// The size of the column that they were found for, relative to that before compression.
    ratio: f64,
}

impl FoundSymbols {
    fn new(values: &Vec<&[u8]>, num_bytes: usize) -> (Self, CompressedValues) {
        let compressor = Compressor::train(values);
        let mut symbols = Symbols {
            symbols: [Symbol::ZERO; 255],
            lengths: [1; 255],
        };
        let table = compressor.symbol_table();
        symbols.symbols[..table.len()].copy_from_slice(table);
        symbols.lengths[..table.len()].copy_from_slice(compressor.symbol_lengths());
        let mut found = Self {
            compressor,
            symbols: Arc::new(symbols),
            ratio: 1.0,
        };
        let compressed = found.compress(values, num_bytes);
        found.ratio = compressed.bytes.len() as f64 / num_bytes as f64;
        (found, compressed)
    }

    fn compress(&self, values: &[&[u8]], num_bytes: usize) -> CompressedValues {
        let mut offsets = Vec::with_capacity(values.len() + 1);
        offsets.push(0u64);
        let mut bytes: Vec<u8> = Vec::with_capacity(num_bytes / 2);
        for value in values {
            // The largest size after compression, with room for a whole word at the end.
            bytes.reserve(2 * value.len() + 8);
            let start = bytes.len();
            // SAFETY: enough space is reserved.
            unsafe {
                let len = (self.compressor).compress_into(value, bytes.spare_capacity_mut());
                bytes.set_len(start + len);
            }
            offsets.push(bytes.len() as u64);
        }
        CompressedValues { offsets, bytes }
    }
}

struct CompressedValues {
    offsets: Vec<u64>,
    bytes: Vec<u8>,
}

impl SharedSymbols {
    /// Finds symbols if there are none, or if they do not fit these values.
    fn compress(&self, values: &Vec<&[u8]>, num_bytes: usize) -> (CompressedValues, Arc<Symbols>) {
        /// How much larger the result can be than with symbols of its own.
        const TOLERANCE: f64 = 1.1;

        let found = self.0.lock().unwrap().clone();
        if let Some(found) = found {
            let compressed = found.compress(values, num_bytes);
            if compressed.bytes.len() as f64 <= TOLERANCE * found.ratio * num_bytes as f64 {
                return (compressed, found.symbols.clone());
            }
        }
        let (found, compressed) = FoundSymbols::new(values, num_bytes);
        let symbols = found.symbols.clone();
        *self.0.lock().unwrap() = Some(Arc::new(found));
        (compressed, symbols)
    }
}

/// The bytes that are read and written at once.
const WORD: usize = size_of::<u64>();

/// The same byte in a whole word.
const fn repeat(byte: u8) -> u64 {
    u64::from_ne_bytes([byte; WORD])
}

/// Digits that follow each other, at most [`WORD`], and the word of the value that has them.
struct Digits {
    /// Where the word starts.
    start: usize,
    /// The word is shifted by this many bits, so that the digits are at its end.
    shift: u32,
    /// The places of the digits after the shift.
    mask: u64,
    /// 10 to the power of the number of digits.
    limit: u64,
}

impl Digits {
    /// The number that a word of a value has here, if there are digits.
    #[inline(always)]
    fn parse(&self, word: u64) -> Option<u64> {
        let digits = ((word << self.shift) ^ repeat(b'0')) & self.mask;
        // Every byte is at most 9.
        if (digits | digits.wrapping_add(repeat(0x7F - 9))) & repeat(0x80) != 0 {
            return None;
        }
        // Adds up neighbors: digits, then pairs, then groups of four.
        let pairs = (digits.wrapping_mul(1 + (10 << 8)) >> 8) & 0x00FF_00FF_00FF_00FF;
        let fours = (pairs.wrapping_mul(1 + (100 << 16)) >> 16) & 0x0000_FFFF_0000_FFFF;
        Some(fours.wrapping_mul(1 + (10_000 << 32)) >> 32)
    }

    /// The word that has this number here and is zero elsewhere.
    #[inline(always)]
    fn format(&self, number: u64) -> u64 {
        debug_assert!(number < self.limit);
        // Divides into groups of four digits, then pairs, then digits. The first is the lowest.
        let fours = (number / 10_000) | ((number % 10_000) << 32);
        let hundreds = ((fours * 10_486) >> 20) & repeat_u32(0x7F);
        let pairs = hundreds | ((fours - hundreds * 100) << 16);
        let tens = ((pairs * 103) >> 10) & repeat_u16(0xF);
        let digits = tens | ((pairs - tens * 10) << 8);
        ((digits | repeat(b'0')) & self.mask) >> self.shift
    }
}

const fn repeat_u16(value: u16) -> u64 {
    value as u64 * 0x0001_0001_0001_0001
}

const fn repeat_u32(value: u32) -> u64 {
    value as u64 * 0x0000_0001_0000_0001
}

/// What values that differ only in digits have in common.
struct Template {
    /// One of the values, with zeros in place of the digits.
    bytes: Box<[u8]>,
    /// These bytes, if the values are stored in their views.
    block: u128,
    digits: Box<[Digits]>,
}

impl Template {
    /// Fails if there are no or too many digits.
    fn new(value: &[u8], is_digit: &[bool]) -> Option<Self> {
        let mut digits = Vec::new();
        let mut end = 0;
        while let Some(i) = is_digit[end..].iter().position(|v| *v) {
            let first = end + i;
            let len = is_digit[first..]
                .iter()
                .take(WORD)
                .take_while(|v| **v)
                .count();
            end = first + len;
            let start = first.min(value.len().saturating_sub(WORD));
            digits.push(Digits {
                start,
                shift: 8 * (start + WORD - end) as u32,
                mask: u64::MAX << (8 * (WORD - len)),
                limit: 10u64.pow(len as u32),
            });
        }
        let num_digits = is_digit.iter().filter(|v| **v).count();
        if num_digits == 0 || num_digits > MAX_DIGITS {
            return None;
        }
        let bytes: Box<[u8]> = (value.iter().zip(is_digit))
            .map(|(byte, is_digit)| if *is_digit { 0 } else { *byte })
            .collect();
        let mut block = [0; 16];
        if bytes.len() <= View::MAX_INLINE_SIZE as usize {
            block[..bytes.len()].copy_from_slice(&bytes);
        }
        Some(Self {
            bytes,
            block: u128::from_le_bytes(block),
            digits: digits.into(),
        })
    }

    /// The number of a value of the same length, if it has only digits in the places of digits.
    /// The value must be from [`padded_value`].
    #[inline(always)]
    fn parse(&self, value: &[u8]) -> Option<u64> {
        let (first, others) = self.digits.split_first().unwrap();
        let mut number = first.parse(read_word(value, first.start))?;
        for digits in others {
            number = number * digits.limit + digits.parse(read_word(value, digits.start))?;
        }
        Some(number)
    }

    /// Calls `write` with the starts of words that have the digits of this number and are zero
    /// elsewhere.
    #[inline(always)]
    fn format(&self, mut number: u64, mut write: impl FnMut(usize, u64)) {
        let (first, others) = self.digits.split_first().unwrap();
        for digits in others.iter().rev() {
            write(digits.start, digits.format(number % digits.limit));
            number /= digits.limit;
        }
        write(first.start, first.format(number));
    }

    /// Whether the values are stored in their views.
    fn is_inline(&self) -> bool {
        self.bytes.len() <= View::MAX_INLINE_SIZE as usize
    }

    /// For values that are stored in their views.
    #[inline(always)]
    fn inline_view(&self, number: u64) -> View {
        let mut block = self.block;
        self.format(number, |start, word| {
            block |= (word as u128) << (8 * start as u32)
        });
        View::new_inline_from_block(block.to_le_bytes(), self.bytes.len())
    }

    /// Writes the digits of this number to a value that is a copy of `self.bytes`.
    #[inline(always)]
    fn write_digits(&self, number: u64, value: &mut [u8]) {
        self.format(number, |start, word| {
            let bytes = &mut value[start..start + WORD];
            let word = word | read_word(bytes, 0);
            bytes.copy_from_slice(&word.to_le_bytes());
        });
    }

    /// All values together must fit in a buffer.
    fn decompress(&self, numbers: &Ints, rows: Range<usize>) -> ViewBuilder {
        let num_rows = rows.len();
        let mut out = ViewBuilder::new(num_rows);
        let len = self.bytes.len();
        if self.is_inline() {
            numbers.for_each(rows, |numbers, _| {
                let views = numbers.iter().map(|number| self.inline_view(*number));
                out.views.extend(views);
            });
        } else if num_rows > 0 {
            let mut bytes = Vec::with_capacity(num_rows * len);
            bytes.extend_from_slice(&self.bytes);
            while bytes.len() < num_rows * len {
                let missing = num_rows * len - bytes.len();
                bytes.extend_from_within(..missing.min(bytes.len()));
            }
            let mut values = bytes.chunks_exact_mut(len);
            let mut offset = 0;
            numbers.for_each(rows, |numbers, _| {
                out.views.extend(numbers.iter().map(|number| {
                    let value = values.next().unwrap();
                    self.write_digits(*number, value);
                    let view = View::new_from_bytes(value, 0, offset as u32);
                    offset += len;
                    view
                }));
            });
            out.buffers.push(bytes.into());
        }
        out.total_len = num_rows * len;
        out
    }
}

#[inline(always)]
fn read_word(bytes: &[u8], start: usize) -> u64 {
    u64::from_le_bytes(bytes[start..start + WORD].try_into().unwrap())
}

/// The bytes of a value that is not null. Values that are in their views are followed by zeros, so
/// that all have at least a word.
#[inline(always)]
fn padded_value(array: &BinaryViewArray, i: usize) -> &[u8] {
    let view = &array.views()[i];
    if view.is_inline() {
        const LEN: usize = View::MAX_INLINE_SIZE as usize;
        const { assert!(LEN >= WORD) };
        // SAFETY: the bytes of the value follow its length.
        unsafe {
            let bytes = std::ptr::from_ref(view).cast::<u8>().add(size_of::<u32>());
            std::slice::from_raw_parts(bytes, LEN)
        }
    } else {
        // SAFETY: indexing the views checked the bounds.
        unsafe { array.value_unchecked(i) }
    }
}

/// Finds the numbers of different values.
struct DictionaryBuilder<'a> {
    array: &'a BinaryViewArray,
    /// The views of the values.
    values: Vec<View>,
    /// The numbers of the values from the one on where their hash points to, or [`NO_VALUE`]. At
    /// least half of them are free.
    slots: Vec<u32>,
    random_state: PlRandomState,
}

const NO_VALUE: u32 = u32::MAX;

impl<'a> DictionaryBuilder<'a> {
    fn new(array: &'a BinaryViewArray) -> Self {
        Self {
            array,
            values: Vec::new(),
            slots: vec![NO_VALUE; 4 * SAMPLE],
            random_state: PlRandomState::default(),
        }
    }

    /// # Safety
    /// The view must be from the array.
    #[inline(always)]
    unsafe fn first_slot(&self, view: &View) -> usize {
        let hash = if view.is_inline() {
            // The view has the whole value.
            let bits = view.as_u128();
            folded_multiply(
                bits as u64 ^ 0x9E37_79B9_7F4A_7C15,
                (bits >> 64) as u64 ^ 0xC2B2_AE3D_27D4_EB4F,
            )
        } else {
            let value = unsafe { view.get_slice_unchecked(self.array.data_buffers()) };
            self.random_state.hash_one(value)
        };
        hash as usize & (self.slots.len() - 1)
    }

    /// The number of a value.
    ///
    /// # Safety
    /// The view must be from the array.
    #[inline(always)]
    unsafe fn insert(&mut self, view: View) -> u32 {
        let mut slot = unsafe { self.first_slot(&view) };
        loop {
            let number = self.slots[slot];
            if number == NO_VALUE {
                return unsafe { self.push(slot, view) };
            }
            let other = &self.values[number as usize];
            let is_equal = if view.is_inline() {
                view.as_u128() == other.as_u128()
            } else {
                (view.length, view.prefix) == (other.length, other.prefix) && {
                    let buffers = self.array.data_buffers();
                    unsafe {
                        view.get_slice_unchecked(buffers) == other.get_slice_unchecked(buffers)
                    }
                }
            };
            if is_equal {
                return number;
            }
            slot = (slot + 1) & (self.slots.len() - 1);
        }
    }

    /// # Safety
    /// The view must be from the array.
    #[cold]
    unsafe fn push(&mut self, slot: usize, view: View) -> u32 {
        let number = self.values.len() as u32;
        self.values.push(view);
        self.slots[slot] = number;
        if self.slots.len() < 2 * self.values.len() {
            self.slots = vec![NO_VALUE; 2 * self.slots.len()];
            for (number, view) in self.values.iter().enumerate() {
                let mut slot = unsafe { self.first_slot(view) };
                while self.slots[slot] != NO_VALUE {
                    slot = (slot + 1) & (self.slots.len() - 1);
                }
                self.slots[slot] = number as u32;
            }
        }
        number
    }

    fn finish(self) -> BinaryViewArray {
        let buffers = self.array.data_buffers();
        // SAFETY: the views are from this array.
        let values = self.values.iter();
        let values: Vec<_> = values
            .map(|view| unsafe { view.get_slice_unchecked(buffers) })
            .collect();
        BinaryViewArray::from_slice_values(values)
    }
}

/// The rows that tell whether values repeat.
const SAMPLE: usize = 1024;
/// Fits in a `u64`.
const MAX_DIGITS: usize = 18;
/// Compressing less is not worth a table of symbols.
const MIN_COMPRESS_BYTES: usize = 16 * 1024;

/// The length and bytes of every value, where nulls are empty.
fn values_iter(array: &BinaryViewArray) -> impl Iterator<Item = &[u8]> {
    (0..array.len()).map(|i| {
        if array.is_null(i) {
            &[]
        } else {
            array.value(i)
        }
    })
}

impl CompressedBinary {
    pub fn new(array: &BinaryViewArray, symbols: &SharedSymbols) -> Self {
        let validity = array.validity().filter(|v| v.unset_bits() > 0);
        let values = Self::to_dictionary(array)
            .or_else(|| Self::to_numbers(array))
            .unwrap_or_else(|| Self::to_bytes(array, symbols));
        Self {
            len: array.len(),
            values,
            validity: validity.map(compact),
        }
    }

    fn to_dictionary(array: &BinaryViewArray) -> Option<BinaryValues> {
        let validity = array.validity().filter(|v| v.unset_bits() > 0);
        let mut dictionary = DictionaryBuilder::new(array);
        let mut codes = Vec::with_capacity(array.len());
        for views in array.views().chunks(SAMPLE) {
            match validity {
                None => {
                    // SAFETY: the views are from the array.
                    codes.extend(
                        views
                            .iter()
                            .map(|v| unsafe { dictionary.insert(*v) } as u64),
                    );
                },
                Some(validity) => {
                    let start = codes.len();
                    codes.extend(views.iter().enumerate().map(|(i, view)| {
                        let is_valid = validity.get_bit(start + i);
                        // Nulls are empty.
                        let view = if is_valid { *view } else { View::default() };
                        // SAFETY: the view is from the array, or empty.
                        unsafe { dictionary.insert(view) as u64 }
                    }));
                },
            }
            let (num_rows, num_values) = (codes.len(), dictionary.values.len());
            let max_values = match num_rows <= SAMPLE {
                // One value alone can be a very long one, which is stored as it is.
                true => (num_rows / 2).max(1),
                false => SAMPLE.max(num_rows / 4),
            };
            if num_values > max_values {
                return None;
            }
        }
        Some(BinaryValues::Dictionary(
            Ints::from_values(codes),
            dictionary.finish(),
        ))
    }

    fn to_numbers(array: &BinaryViewArray) -> Option<BinaryValues> {
        let validity = array.validity().filter(|v| v.unset_bits() > 0);
        let is_valid = |i| validity.is_none_or(|v| v.get_bit(i));
        let first = (0..array.len()).find(|i| is_valid(*i))?;
        let len = array.views()[first].length as usize;
        let mut views = array.views().iter().enumerate();
        if views.any(|(i, view)| is_valid(i) && view.length as usize != len) {
            return None;
        }
        let first = padded_value(array, first);

        // The bits in which the values differ, by words that together have all bytes.
        let last = len.saturating_sub(WORD);
        let mut differences: Vec<(usize, u64)> = (0..last)
            .step_by(WORD)
            .chain([last])
            .map(|start| (start, 0))
            .collect();
        for i in 0..array.len() {
            if !is_valid(i) {
                continue;
            }
            let value = padded_value(array, i);
            for (start, bits) in &mut differences {
                *bits |= read_word(first, *start) ^ read_word(value, *start);
            }
            // All digits have the same upper half.
            if i % SAMPLE == 0 && differences.iter().any(|(_, bits)| bits & repeat(0xF0) != 0) {
                return None;
            }
        }
        let mut is_digit = vec![false; len];
        for (start, bits) in differences {
            for (i, bits) in bits.to_le_bytes().into_iter().enumerate() {
                if bits != 0 {
                    is_digit[start + i] = true;
                }
            }
        }

        let template = Template::new(&first[..len], &is_digit)?;
        let mut numbers = Vec::with_capacity(array.len());
        for i in 0..array.len() {
            numbers.push(match is_valid(i) {
                true => template.parse(padded_value(array, i))?,
                false => 0,
            });
        }
        Some(BinaryValues::Numbers(
            template,
            Ints::compress(&numbers, validity),
        ))
    }

    fn to_bytes(array: &BinaryViewArray, symbols: &SharedSymbols) -> BinaryValues {
        let num_bytes: usize = values_iter(array).map(|value| value.len()).sum();
        if num_bytes >= MIN_COMPRESS_BYTES {
            let values: Vec<&[u8]> = values_iter(array).collect();
            let (mut compressed, symbols) = symbols.compress(&values, num_bytes);
            if compressed.bytes.len() < num_bytes - num_bytes / 8 {
                compressed.bytes.shrink_to_fit();
                return BinaryValues::Bytes(
                    Ints::compress(&compressed.offsets, None),
                    compressed.bytes,
                    Some(symbols),
                );
            }
        }

        let mut offsets = Vec::with_capacity(array.len() + 1);
        offsets.push(0u64);
        let mut bytes = Vec::with_capacity(num_bytes);
        for value in values_iter(array) {
            bytes.extend_from_slice(value);
            offsets.push(bytes.len() as u64);
        }
        BinaryValues::Bytes(Ints::compress(&offsets, None), bytes, None)
    }

    pub fn decompress(&self, rows: Range<usize>) -> BinaryViewArray {
        assert!(rows.start <= rows.end && rows.end <= self.len);
        let validity = slice_validity(self.validity.as_ref(), rows.clone());
        let out = match &self.values {
            BinaryValues::Dictionary(codes, dictionary) => {
                let mut out = ViewBuilder::new(rows.len());
                out.push_buffers(dictionary.data_buffers());
                let values = dictionary.views();
                codes.for_each(rows, |codes, _| {
                    out.views.extend(codes.iter().map(|code| {
                        let view = values[*code as usize];
                        out.total_len += view.length as usize;
                        view
                    }));
                });
                out
            },
            BinaryValues::Numbers(template, numbers) => {
                if rows.len() * template.bytes.len() > MAX_BUFFER_LEN {
                    // This is the way that can use several buffers.
                    let rows =
                        (rows.start as u32..rows.end as u32).map(|row| RowRef { chunk: 0, row });
                    // SAFETY: these are all rows.
                    let rows: Vec<_> = rows.collect();
                    return unsafe { Self::take(&[self], Rows::Single(&rows)) };
                }
                template.decompress(numbers, rows)
            },
            BinaryValues::Bytes(offsets, bytes, symbols) => {
                let mut out = ViewBuilder::new(rows.len());
                // SAFETY: there is an offset for the end of the last row.
                let (start, _) = unsafe { offsets.get_unchecked(rows.start) };
                let mut start = start as usize;
                offsets.for_each(rows.start + 1..rows.end + 1, |offsets, _| {
                    for end in offsets {
                        let value = &bytes[start..*end as usize];
                        start = *end as usize;
                        match symbols {
                            None => out.push_value(value),
                            Some(symbols) => symbols.decompress(value, &mut out),
                        }
                    }
                });
                out
            },
        };
        out.finish(validity)
    }

    /// Reads rows from chunks.
    ///
    /// # Safety
    /// The rows must be in-bounds.
    pub unsafe fn take(chunks: &[&Self], rows: Rows) -> BinaryViewArray {
        let validity = unsafe { take_validity(chunks, rows, |chunk| chunk.validity.as_ref()) };
        let mut out = ViewBuilder::new(rows.len());
        // The position in the output of the first buffer of the dictionary of a chunk.
        let mut first_buffer: Vec<Option<u32>> = vec![None; chunks.len()];
        let push = |chunk: usize, this: &Self, i: usize| match &this.values {
            BinaryValues::Dictionary(codes, dictionary) => unsafe {
                let (code, _) = codes.get_unchecked(i);
                let mut view = *dictionary.views().get_unchecked(code as usize);
                if !view.is_inline() {
                    view.buffer_idx += *first_buffer[chunk]
                        .get_or_insert_with(|| out.push_buffers(dictionary.data_buffers()));
                }
                out.push_view(view);
            },
            BinaryValues::Numbers(template, numbers) => {
                let (number, _) = unsafe { numbers.get_unchecked(i) };
                if template.is_inline() {
                    out.push_view(template.inline_view(number));
                } else {
                    let len = template.bytes.len();
                    out.push_with(len, |bytes| {
                        let value = bytes.write_copy_of_slice(&template.bytes);
                        template.write_digits(number, value);
                        len
                    });
                }
            },
            BinaryValues::Bytes(offsets, bytes, symbols) => {
                let value = unsafe {
                    let (start, _) = offsets.get_unchecked(i);
                    let (end, _) = offsets.get_unchecked(i + 1);
                    bytes.get_unchecked(start as usize..end as usize)
                };
                match symbols {
                    None => out.push_value(value),
                    Some(symbols) => symbols.decompress(value, &mut out),
                }
            },
        };
        unsafe { rows.for_each(chunks, |chunk| chunk.values.ints(), push) };
        out.finish(validity)
    }

    pub fn size(&self) -> usize {
        let values = match &self.values {
            BinaryValues::Dictionary(codes, dictionary) => {
                codes.size() + dictionary.len() * size_of::<View>() + dictionary.total_buffer_len()
            },
            BinaryValues::Numbers(_, numbers) => numbers.size(),
            BinaryValues::Bytes(offsets, bytes, symbols) => {
                // Others can have the same symbols.
                let size_of_symbols =
                    |s: &Arc<Symbols>| size_of::<Symbols>() / Arc::strong_count(s);
                offsets.size() + bytes.len() + symbols.as_ref().map_or(0, size_of_symbols)
            },
        };
        values + validity_size(self.validity.as_ref())
    }

    /// About how many bytes the values take up when they are not compressed.
    pub fn decompressed_size(&self) -> usize {
        let views = self.len * size_of::<View>();
        match &self.values {
            // The values that are the same share their bytes.
            BinaryValues::Dictionary(..) => views,
            BinaryValues::Numbers(template, _) if template.is_inline() => views,
            BinaryValues::Numbers(template, _) => views + self.len * template.bytes.len(),
            // Symbols usually make text half as long.
            BinaryValues::Bytes(_, bytes, symbols) => {
                views + bytes.len() * (1 + symbols.is_some() as usize)
            },
        }
    }
}

struct ViewBuilder {
    views: Vec<View>,
    /// The first ones are followed by `bytes`, once it is full.
    buffers: Vec<Buffer<u8>>,
    /// The position of `bytes` in the buffers.
    bytes_idx: Option<usize>,
    bytes: Vec<u8>,
    total_len: usize,
}

/// Views have offsets of 32 bits.
const MAX_BUFFER_LEN: usize = u32::MAX as usize;

impl ViewBuilder {
    fn new(capacity: usize) -> Self {
        Self {
            views: Vec::with_capacity(capacity),
            buffers: Vec::new(),
            bytes_idx: None,
            bytes: Vec::new(),
            total_len: 0,
        }
    }

    /// Returns the position of the first one.
    fn push_buffers(&mut self, buffers: &[Buffer<u8>]) -> u32 {
        let first = self.buffers.len() as u32;
        self.buffers.extend(buffers.iter().cloned());
        first
    }

    #[inline(always)]
    fn push_view(&mut self, view: View) {
        self.total_len += view.length as usize;
        self.views.push(view);
    }

    #[inline(always)]
    fn push_value(&mut self, value: &[u8]) {
        self.push_with(value.len(), |bytes| {
            bytes.write_copy_of_slice(value);
            value.len()
        });
    }

    /// Adds a value of at most `max_len` bytes that `write` writes, returning its length.
    #[inline(always)]
    fn push_with(&mut self, max_len: usize, write: impl FnOnce(&mut [MaybeUninit<u8>]) -> usize) {
        if self.bytes.capacity() - self.bytes.len() < max_len || self.bytes_idx.is_none() {
            self.reserve(max_len);
        }
        let start = self.bytes.len();
        let len = write(&mut self.bytes.spare_capacity_mut()[..max_len]);
        assert!(len <= max_len);
        // SAFETY: `write` wrote this many bytes.
        unsafe { self.bytes.set_len(start + len) };
        let view = View::new_from_bytes(
            &self.bytes[start..],
            self.bytes_idx.unwrap() as u32,
            start as u32,
        );
        if view.is_inline() {
            self.bytes.truncate(start);
        }
        self.push_view(view);
    }

    #[cold]
    fn reserve(&mut self, max_len: usize) {
        if self.bytes.len() + max_len > MAX_BUFFER_LEN {
            self.finish_bytes();
        }
        if self.bytes_idx.is_none() {
            self.bytes_idx = Some(self.buffers.len());
            self.buffers.push(Buffer::new());
        }
        // Assumes that the other values are about as long.
        let num_rows = self.views.len();
        let left = self.views.capacity() - num_rows;
        let expected = match num_rows {
            0 => 0,
            _ => (self.bytes.len() as u64 * left as u64 / num_rows as u64) as usize,
        };
        self.bytes.reserve(max_len.max(expected));
    }

    fn finish_bytes(&mut self) {
        if let Some(idx) = self.bytes_idx.take() {
            self.buffers[idx] = std::mem::take(&mut self.bytes).into();
        }
    }

    fn finish(mut self, validity: Option<Bitmap>) -> BinaryViewArray {
        self.bytes.shrink_to_fit();
        self.finish_bytes();
        let total_buffer_len = self.buffers.iter().map(|buffer| buffer.len()).sum();
        // SAFETY: all views are from valid arrays, or were created from the bytes in a buffer.
        unsafe {
            BinaryViewArray::new_unchecked(
                ArrowDataType::BinaryView,
                self.views.into(),
                self.buffers.into_iter().collect(),
                validity,
                Some(self.total_len),
                total_buffer_len,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Row numbers in two chunks, in no order.
    fn some_rows(lens: [usize; 2]) -> Vec<RowRef> {
        (0..2 * (lens[0] + lens[1]))
            .filter_map(|i| {
                let chunk = i % 2;
                let row = (i * 7919).checked_rem(lens[chunk])?;
                Some(RowRef {
                    chunk: chunk as u32,
                    row: row as u32,
                })
            })
            .collect()
    }

    /// The same rows in runs, and as places.
    fn some_runs(lens: [usize; 2]) -> (Vec<RowRef>, Vec<u32>, Vec<RowRun>) {
        let mut rows = some_rows(lens);
        for (i, rows) in rows.chunks_mut(1000).enumerate() {
            rows.sort_unstable_by_key(|at| ((at.chunk + i as u32) % 2, at.row));
        }
        let mut runs: Vec<RowRun> = Vec::new();
        for (i, at) in rows.iter().enumerate() {
            let end = i as u32 + 1;
            match runs.last_mut() {
                Some(run) if run.chunk == at.chunk => run.end = end,
                _ => runs.push(RowRun {
                    chunk: at.chunk,
                    end,
                }),
            }
        }
        let numbers = rows.iter().map(|at| at.row).collect();
        (rows, numbers, runs)
    }

    /// Ranges that start and end within blocks and between them.
    fn some_ranges(len: usize) -> impl Iterator<Item = Range<usize>> {
        let places = [0, 1, 7, 1000, 1023, 1024, 1025, 2048, 2500, 4999, len];
        let mut places: Vec<_> = places.into_iter().filter(|i| *i <= len).collect();
        places.sort();
        (0..places.len()).flat_map(move |i| {
            let places = places.clone();
            (i..places.len()).map(move |j| places[i]..places[j])
        })
    }

    fn roundtrip<T: Packable>(values: Vec<Option<T>>) -> usize {
        let array = PrimitiveArray::from_iter(values);
        let compressed = CompressedPrimitive::new(&array);
        let result: PrimitiveArray<T> =
            compressed.decompress(array.dtype().clone(), 0..array.len());
        // Compares the bits of floats.
        let bits =
            |array: &PrimitiveArray<T>, i| (!array.is_null(i)).then(|| array.value(i).to_bits());
        assert_eq!(result.len(), array.len());
        for i in 0..array.len() {
            assert_eq!(bits(&result, i), bits(&array, i));
        }
        for rows in some_ranges(array.len()) {
            let part: PrimitiveArray<T> =
                compressed.decompress(array.dtype().clone(), rows.clone());
            assert_eq!(part.len(), rows.len());
            for (i, row) in rows.enumerate() {
                assert_eq!(bits(&part, i), bits(&array, row));
            }
        }

        let other = array.clone().sliced(array.len() / 3, array.len() / 2);
        let chunks = [&compressed, &CompressedPrimitive::new(&other)];
        let lens = [array.len(), other.len()];
        let check = |places: &[RowRef], rows: Rows| {
            let taken: PrimitiveArray<T> =
                unsafe { CompressedPrimitive::take(&chunks, rows, array.dtype().clone()) };
            assert_eq!(taken.len(), places.len());
            for (i, at) in places.iter().enumerate() {
                let expected = [&array, &other][at.chunk as usize];
                assert_eq!(bits(&taken, i), bits(expected, at.row as usize));
            }
        };
        let rows = some_rows(lens);
        check(&rows, Rows::Single(&rows));
        let (places, rows, runs) = some_runs(lens);
        check(&places, Rows::Runs(&rows, &runs));
        compressed.size()
    }

    #[test]
    fn integers() {
        for len in [0usize, 1, 2, 63, 64, 65, 1023, 1024, 1025, 5000] {
            let line = roundtrip((0..len).map(|i| Some(i as i64 * 3 - 100)).collect());
            assert!(line <= len / 8 + 64 / 8 + len.div_ceil(1024) * 32 + PADDING);
            roundtrip((0..len).map(|i| Some(-(i as i64) * 1_000_003)).collect());
            roundtrip((0..len).map(|i| Some((i * i) as u64)).collect());
            roundtrip(
                (0..len)
                    .map(|i| Some((i * 7919 % 1000) as i32 - 500))
                    .collect(),
            );
            roundtrip((0..len).map(|i| (i % 3 != 0).then_some(i as u8)).collect());
            roundtrip::<u16>(vec![None; len]);
        }
        let extremes = [i64::MIN, i64::MAX, 0, -1, 1];
        roundtrip(extremes.map(Some).to_vec());
        roundtrip(
            extremes
                .iter()
                .cycle()
                .take(3000)
                .copied()
                .map(Some)
                .collect(),
        );
        roundtrip(vec![Some(u64::MAX), Some(0), None]);
        roundtrip(vec![Some(i8::MIN), Some(i8::MAX), None]);
        for num_bits in 1..64 {
            let value = |i: u64| (i.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> (64 - num_bits);
            roundtrip((0..1500).map(|i| Some(value(i))).collect());
        }
    }

    #[test]
    fn floats() {
        let prices = (0..5000).map(|i| Some((i * 7919 % 10_000) as f64 / 100.0));
        assert!(roundtrip(prices.collect()) < 5000 * 2);
        roundtrip((0..5000).map(|i| Some(i as f64 / 3.0)).collect());
        roundtrip((0..5000).map(|i| Some(i as f32 / 10.0)).collect());
        let special = [
            0.0,
            -0.0,
            f64::NAN,
            -f64::NAN,
            f64::INFINITY,
            f64::MIN,
            1e300,
            5e-324,
        ];
        roundtrip(special.map(Some).to_vec());
        // The largest integers that are stored as such, and larger ones.
        let large = (0..3000).map(|i| ((1i64 << 51) + i % 9 - 4) as f64);
        roundtrip(large.clone().map(Some).collect());
        roundtrip(large.map(|v| Some(-v)).collect());
        roundtrip((0..5000).map(|i| Some((1000 - i) as f32 / 4.0)).collect());
        // One value in a block of decimals that is not one.
        for value in special
            .into_iter()
            .chain([MAX_DECIMAL, -MAX_DECIMAL, 0.1 + 0.2])
        {
            let mut values = vec![Some(1.25); 3000];
            values[1500] = Some(value);
            values[2500] = None;
            roundtrip(values);
        }
    }

    #[test]
    fn repeated_numbers() {
        let mean = |i: usize| (i * 7919 % 1000) as f64 / 7.0;
        let len = 50_000;
        let size = roundtrip((0..len).map(|i| Some(mean(i))).collect());
        // Ten bits and a dictionary.
        assert!(size < len * 10 / 8 + 1000 * 8 + 4096, "{size}");
        let with_nulls = (0..len).map(|i| (i % 7 != 0).then(|| mean(i)));
        assert!(roundtrip(with_nulls.collect()) < len * 11 / 8 + 1000 * 8 + 8192);
        // Nulls before all values.
        roundtrip((0..len).map(|i| (i > 9000).then(|| mean(i))).collect());
        let large = |i: usize| (i % 3000) as i64 * 0x1234_5678_9ABC;
        assert!(roundtrip((0..len).map(|i| Some(large(i))).collect()) < len * 3);
        let hash = |i: usize| (i as u32).wrapping_mul(0x9E37_79B9);
        roundtrip((0..len).map(|i| Some(hash(i % 500))).collect());
        // These do not repeat, or more and more the later they come.
        roundtrip((0..len).map(|i| Some(i as f64 / 7.0)).collect());
        roundtrip((0..len).map(|i| Some(mean(i % (i / 9 + 1)))).collect());
        roundtrip(
            (0..len)
                .map(|i| Some(i.max(len / 2) as f64 / 7.0))
                .collect(),
        );
        roundtrip::<f64>(
            (0..len)
                .map(|i| (i % 9 == 0).then_some(1e300 / 3.0))
                .collect(),
        );
    }

    fn roundtrip_binary(values: Vec<Option<String>>) -> (usize, CompressedBinary) {
        let array = BinaryViewArray::from_slice(&values);
        let compressed = CompressedBinary::new(&array, &SharedSymbols::default());
        assert_eq!(compressed.decompress(0..array.len()), array);
        for rows in some_ranges(array.len()) {
            let part = array.clone().sliced(rows.start, rows.len());
            assert_eq!(compressed.decompress(rows), part);
        }
        let other = array.clone().sliced(array.len() / 3, array.len() / 2);
        let chunks = [
            &compressed,
            &CompressedBinary::new(&other, &SharedSymbols::default()),
        ];
        let lens = [array.len(), other.len()];
        let check = |places: &[RowRef], rows: Rows| {
            let taken = unsafe { CompressedBinary::take(&chunks, rows) };
            assert_eq!(taken.len(), places.len());
            for (i, at) in places.iter().enumerate() {
                let expected = [&array, &other][at.chunk as usize];
                assert_eq!(taken.get(i), expected.get(at.row as usize));
            }
        };
        let rows = some_rows(lens);
        check(&rows, Rows::Single(&rows));
        let (places, rows, runs) = some_runs(lens);
        check(&places, Rows::Runs(&rows, &runs));
        (array.total_bytes_len(), compressed)
    }

    #[test]
    fn strings() {
        let long = "a string that is not stored in the view";
        for num_values in [1, 7, 900, 100_000] {
            let values = (0..5000)
                .map(|i| (i % 5 != 1).then(|| format!("{}{}", i % num_values, &long[i % 30..])));
            let (size, compressed) = roundtrip_binary(values.collect());
            assert!(compressed.size() < size);
        }
        roundtrip_binary(vec![]);
        roundtrip_binary(vec![None]);
        roundtrip_binary(vec![None; 2000]);
        roundtrip_binary(vec![Some(String::new()); 3]);

        // Bytes that no table of symbols makes smaller.
        let random = |i: u64| i.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_le_bytes();
        let values: Vec<Option<[u8; 8]>> = (0..4000).map(|i| Some(random(i))).collect();
        let array = BinaryViewArray::from_slice(values);
        let compressed = CompressedBinary::new(&array, &SharedSymbols::default());
        assert!(matches!(compressed.values, BinaryValues::Bytes(_, _, None)));
        assert_eq!(compressed.decompress(0..array.len()), array);
    }

    #[test]
    fn shared_symbols() {
        let shared = SharedSymbols::default();
        let symbols = |values: &[String]| {
            let array = BinaryViewArray::from_slice_values(values);
            let compressed = CompressedBinary::new(&array, &shared);
            assert_eq!(compressed.decompress(0..array.len()), array);
            match compressed.values {
                BinaryValues::Bytes(_, _, symbols) => symbols,
                _ => unreachable!(),
            }
        };
        let texts = |text: &str, start: usize| -> Vec<_> {
            let number = |i: usize| (i + start) * 7919 % 100_003;
            (0..2000).map(|i| format!("{text} {}", number(i))).collect()
        };
        let first = symbols(&texts("some text to compress", 0)).unwrap();
        let second = symbols(&texts("some text to compress", 5000)).unwrap();
        assert!(Arc::ptr_eq(&first, &second));
        // The symbols do not fit these.
        let other = symbols(&texts("QUITE DIFFERENT VALUES", 0)).unwrap();
        assert!(!Arc::ptr_eq(&first, &other));
        let mut state = 1u64;
        let random: Vec<_> = (0..2000)
            .map(|_| {
                state = state.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
                (0..12)
                    .map(|i| char::from(33 + (state >> (5 * i)) as u8 % 90))
                    .collect()
            })
            .collect();
        assert!(symbols(&random).is_none());
        assert!(symbols(&texts("some text to compress", 0)).is_some());
    }

    #[test]
    fn numbers() {
        for prefix in ["", "id-", "a prefix that is long 7", "42"] {
            let value = |i: usize| format!("{prefix}{:09}", i * 7919);
            let values = |f: &dyn Fn(usize) -> Option<String>| (0..3000).map(f).collect::<Vec<_>>();
            let is_number = |compressed: CompressedBinary| {
                matches!(compressed.values, BinaryValues::Numbers(..))
            };
            assert!(is_number(roundtrip_binary(values(&|i| Some(value(i)))).1));
            let with_nulls = values(&|i| (i % 7 > 0).then(|| value(i)));
            assert!(is_number(roundtrip_binary(with_nulls).1));
            for other in [
                "",
                "1",
                "id_000000001",
                "id-00000000x",
                "a prefix that is long 712",
            ] {
                let values = values(&|i| Some(if i == 2000 { other.into() } else { value(i) }));
                assert!(!is_number(roundtrip_binary(values).1));
            }
        }

        let time = |i: usize| {
            let (h, m, s) = (i / 3600 % 24, i / 60 % 60, i % 60);
            Some(format!(
                "2025-01-{:02}T{h:02}:{m:02}:{s:02}.000000Z",
                1 + i / 86400
            ))
        };
        let (size, compressed) = roundtrip_binary((80_000..100_000).map(time).collect());
        assert!(matches!(compressed.values, BinaryValues::Numbers(..)));
        assert!(compressed.size() < size / 10);

        let digits = (0..2000).map(|i| Some(format!("{:030}", i * 1_000_003)));
        roundtrip_binary(digits.collect());
    }

    #[test]
    fn single_values() {
        let long: String = (0..10_000).map(|i| i.to_string()).collect();
        for value in [None, Some(""), Some("short"), Some(long.as_str())] {
            let values = [value.map(String::from)];
            roundtrip_binary(values.to_vec());
            let array = BinaryViewArray::from_slice(values);
            // Compressing a long one is slower than anything else that is done with it.
            let compressed = CompressedBinary::new(&array, &SharedSymbols::default());
            assert!(matches!(compressed.values, BinaryValues::Dictionary(..)));
        }
    }

    #[test]
    fn numbers_in_any_place() {
        for len in [5, 8, 12, 13, 17, 30] {
            for first in 0..len - 3 {
                for num_digits in [4, 7, 9, MAX_DIGITS + 1] {
                    let last = len.min(first + num_digits) - 1;
                    let value = |i: usize| {
                        let mut number = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                        let mut value = vec![b'x'; len];
                        for digit in value[first..=last].iter_mut().rev() {
                            *digit = b'0' + (number % 10) as u8;
                            number /= 10;
                        }
                        if first % 2 == 1 {
                            // Two numbers.
                            value[first + 2] = b':';
                        }
                        String::from_utf8(value).unwrap()
                    };
                    let values = (0..1500).map(|i| (i % 11 != 3).then(|| value(i)));
                    roundtrip_binary(values.collect());
                }
            }
        }
    }
}
