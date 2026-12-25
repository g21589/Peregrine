//! A compact format for arrays in memory of which any value can be read without reading others.
//!
//! It is made for speed: most columns are integers that need far fewer bits than their type
//! has. Integers are packed in blocks of [`BLOCK`] values as offsets from the smallest one, or
//! from a line where they ascend or descend. Floats that are short decimals are packed as
//! integers, as are strings that differ only in some digits, such as dates or padded numbers.
//! Strings that repeat are packed as numbers in a dictionary, and all others are compressed with
//! FSST.

use std::mem::MaybeUninit;

use fsst::{Compressor, Decompressor, Symbol};
use polars_arrow::array::{Array, BinaryViewArray, PrimitiveArray, View};
use polars_arrow::bitmap::{Bitmap, BitmapBuilder};
use polars_arrow::datatypes::ArrowDataType;
use polars_arrow::types::NativeType;
use polars_buffer::Buffer;
use polars_parquet::parquet::encoding::bitpacked::{Unpackable, encode};
use polars_utils::aliases::{InitHashMaps, PlHashMap};
use polars_utils::mem::prefetch::prefetch_l1;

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
            self.data.resize(block.start + size, 0);
            encode(
                values,
                block.num_bits as usize,
                &mut self.data[block.start..],
            );
        }
        self.blocks.push(block);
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

    /// Calls `f` with the values of each block.
    fn for_each(&self, mut f: impl FnMut(&[u64], u8)) {
        let mut values = [0u64; BLOCK];
        let mut remaining = self.len;
        for block in &self.blocks {
            let len = remaining.min(BLOCK);
            remaining -= len;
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
            f(&values[..len], block.num_decimals);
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
    fn to_decimal(self, _factor: f64) -> Option<u64> {
        None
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
                (0..=MAX_DECIMALS).find(|n| {
                    let factor = FACTORS[*n as usize];
                    values.iter().all(|v| v.to_decimal(factor).is_some())
                })
            }

            #[inline(always)]
            fn to_decimal(self, factor: f64) -> Option<u64> {
                let decimal = (self as f64 * factor).round_ties_even();
                let integer = decimal as i64;
                // Fails for NaN and negative zero too.
                (decimal.abs() <= MAX_DECIMAL
                    && <$t>::to_bits((integer as f64 / factor) as $t) == <$t>::to_bits(self))
                .then_some(integer as u64 ^ (1 << 63))
            }

            #[inline(always)]
            fn decode(bits: u64, num_decimals: u8) -> Self {
                match FACTORS.get(num_decimals as usize) {
                    Some(factor) => ((bits ^ (1 << 63)) as i64 as f64 / factor) as $t,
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
                let factor = FACTORS[n as usize];
                let mut is_exact = true;
                for (out, value) in buffer.iter_mut().zip(block) {
                    let decimal = value.to_decimal(factor);
                    is_exact &= decimal.is_some();
                    *out = decimal.unwrap_or(0);
                }
                if is_exact {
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

    fn decompress<T: Packable>(&self) -> Vec<T> {
        let mut out = Vec::with_capacity(self.len);
        self.for_each(|values, num_decimals| {
            if num_decimals == NOT_DECIMAL {
                out.extend(values.iter().map(|v| T::from_bits(*v)))
            } else {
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

pub struct CompressedPrimitive {
    values: Ints,
    validity: Option<Bitmap>,
}

impl CompressedPrimitive {
    pub fn new<T: Packable>(array: &PrimitiveArray<T>) -> Self {
        let validity = array.validity().filter(|v| v.unset_bits() > 0);
        Self {
            values: Ints::compress(array.values(), validity),
            validity: validity.map(compact),
        }
    }

    pub fn decompress<T: Packable>(&self, dtype: ArrowDataType) -> PrimitiveArray<T> {
        PrimitiveArray::new(
            dtype,
            self.values.decompress().into(),
            self.validity.clone(),
        )
    }

    /// Reads rows from chunks of the same type.
    ///
    /// # Safety
    /// The rows must be in-bounds.
    pub unsafe fn take<T: Packable>(
        chunks: &[&Self],
        rows: &[RowRef],
        dtype: ArrowDataType,
    ) -> PrimitiveArray<T> {
        let values: Vec<T> = rows
            .iter()
            .enumerate()
            .map(|(i, at)| unsafe {
                prefetch(rows, i, |chunk| &chunks.get_unchecked(chunk).values);
                let chunk = chunks.get_unchecked(at.chunk as usize);
                let (bits, num_decimals) = chunk.values.get_unchecked(at.row as usize);
                T::decode(bits, num_decimals)
            })
            .collect();
        let validity = unsafe { take_validity(chunks, rows, |chunk| chunk.validity.as_ref()) };
        PrimitiveArray::new(dtype, values.into(), validity)
    }

    pub fn size(&self) -> usize {
        self.values.size() + validity_size(self.validity.as_ref())
    }
}

/// Copies a bitmap that can be a slice of a large one.
pub fn compact(bitmap: &Bitmap) -> Bitmap {
    let mut out = BitmapBuilder::with_capacity(bitmap.len());
    out.extend_from_bitmap(bitmap);
    out.freeze()
}

pub fn validity_size(validity: Option<&Bitmap>) -> usize {
    validity.map_or(0, |v| v.len().div_ceil(8))
}

/// # Safety
/// The rows must be in-bounds.
pub unsafe fn take_validity<T>(
    chunks: &[&T],
    rows: &[RowRef],
    validity: impl Fn(&T) -> Option<&Bitmap>,
) -> Option<Bitmap> {
    let validities: Vec<_> = chunks.iter().map(|chunk| validity(chunk)).collect();
    if validities.iter().all(|v| v.is_none()) {
        return None;
    }
    let is_valid = |at: &RowRef| unsafe {
        validities[at.chunk as usize].is_none_or(|v| v.get_bit_unchecked(at.row as usize))
    };
    let out: Bitmap = rows.iter().map(is_valid).collect();
    (out.unset_bits() > 0).then_some(out)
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
    Numbers {
        /// One of the values.
        template: Box<[u8]>,
        /// Where the digits are.
        digits: Box<[u32]>,
        numbers: Ints,
    },
    /// The offset of every value and of the end, in bytes that are compressed if there are
    /// symbols.
    Bytes(Ints, Vec<u8>, Option<Box<Symbols>>),
}

impl BinaryValues {
    /// What is read first for a value.
    #[inline(always)]
    fn ints(&self) -> &Ints {
        match self {
            Self::Dictionary(ints, _)
            | Self::Numbers { numbers: ints, .. }
            | Self::Bytes(ints, _, _) => ints,
        }
    }
}

struct Symbols {
    symbols: [Symbol; 255],
    lengths: [u8; 255],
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
    pub fn new(array: &BinaryViewArray) -> Self {
        let validity = array.validity().filter(|v| v.unset_bits() > 0);
        let values = Self::to_dictionary(array)
            .or_else(|| Self::to_numbers(array))
            .unwrap_or_else(|| Self::to_bytes(array));
        Self {
            len: array.len(),
            values,
            validity: validity.map(compact),
        }
    }

    fn to_dictionary(array: &BinaryViewArray) -> Option<BinaryValues> {
        // Short values are found by their view, which is faster.
        let mut short: PlHashMap<u128, u32> = PlHashMap::new();
        let mut long: PlHashMap<&[u8], u32> = PlHashMap::new();
        let mut dictionary = Vec::new();
        let mut codes = Vec::with_capacity(array.len());
        for (i, value) in values_iter(array).enumerate() {
            if i == SAMPLE && dictionary.len() > SAMPLE / 2 || dictionary.len() > SAMPLE.max(i / 4)
            {
                return None;
            }
            let next = dictionary.len() as u32;
            let code = if value.len() <= View::MAX_INLINE_SIZE as usize {
                let key = View::new_inline(value).as_u128();
                *short.entry(key).or_insert(next)
            } else {
                *long.entry(value).or_insert(next)
            };
            if code == next {
                dictionary.push(value);
            }
            codes.push(code);
        }
        Some(BinaryValues::Dictionary(
            Ints::compress(&codes, None),
            BinaryViewArray::from_slice_values(dictionary),
        ))
    }

    fn to_numbers(array: &BinaryViewArray) -> Option<BinaryValues> {
        let template = array.iter().flatten().next()?;
        // The bits in which the values differ.
        let mut differences = vec![0u8; template.len()];
        for (i, value) in array.iter().enumerate() {
            let Some(value) = value else {
                continue;
            };
            if value.len() != template.len() {
                return None;
            }
            for ((bits, a), b) in differences.iter_mut().zip(template).zip(value) {
                *bits |= a ^ b;
            }
            // All digits have the same upper half.
            if i % SAMPLE == 0 && differences.iter().any(|bits| *bits > 0xF) {
                return None;
            }
        }
        let digits: Vec<u32> = (0..template.len() as u32)
            .filter(|i| differences[*i as usize] != 0)
            .collect();
        if digits.len() > MAX_DIGITS {
            return None;
        }

        let mut numbers = Vec::with_capacity(array.len());
        for i in 0..array.len() {
            if array.is_null(i) {
                numbers.push(0);
                continue;
            }
            let value = array.value(i);
            let mut number = 0u64;
            let mut is_number = true;
            for position in &digits {
                let digit = value[*position as usize].wrapping_sub(b'0');
                is_number &= digit <= 9;
                number = number.wrapping_mul(10).wrapping_add(digit as u64);
            }
            if !is_number {
                return None;
            }
            numbers.push(number);
        }
        Some(BinaryValues::Numbers {
            template: template.into(),
            digits: digits.into(),
            numbers: Ints::compress(&numbers, array.validity()),
        })
    }

    fn to_bytes(array: &BinaryViewArray) -> BinaryValues {
        let num_bytes: usize = values_iter(array).map(|value| value.len()).sum();
        let mut offsets = Vec::with_capacity(array.len() + 1);
        offsets.push(0u64);

        if num_bytes >= MIN_COMPRESS_BYTES {
            let values: Vec<&[u8]> = values_iter(array).collect();
            let compressor = Compressor::train(&values);
            let mut bytes: Vec<u8> = Vec::with_capacity(num_bytes / 2);
            for value in values {
                // The largest size after compression, with room for a whole word at the end.
                bytes.reserve(2 * value.len() + 8);
                let start = bytes.len();
                // SAFETY: enough space is reserved.
                unsafe {
                    let len = compressor.compress_into(value, bytes.spare_capacity_mut());
                    bytes.set_len(start + len);
                }
                offsets.push(bytes.len() as u64);
            }
            if bytes.len() < num_bytes - num_bytes / 8 {
                bytes.shrink_to_fit();
                let mut symbols = Symbols {
                    symbols: [Symbol::ZERO; 255],
                    lengths: [1; 255],
                };
                let table = compressor.symbol_table();
                symbols.symbols[..table.len()].copy_from_slice(table);
                symbols.lengths[..table.len()].copy_from_slice(compressor.symbol_lengths());
                return BinaryValues::Bytes(
                    Ints::compress(&offsets, None),
                    bytes,
                    Some(Box::new(symbols)),
                );
            }
            offsets.truncate(1);
        }

        let mut bytes = Vec::with_capacity(num_bytes);
        for value in values_iter(array) {
            bytes.extend_from_slice(value);
            offsets.push(bytes.len() as u64);
        }
        BinaryValues::Bytes(Ints::compress(&offsets, None), bytes, None)
    }

    pub fn decompress(&self) -> BinaryViewArray {
        let rows: Vec<RowRef> = (0..self.len as u32)
            .map(|row| RowRef { chunk: 0, row })
            .collect();
        // SAFETY: these are all rows.
        unsafe { Self::take(&[self], &rows) }
    }

    /// Reads rows from chunks.
    ///
    /// # Safety
    /// The rows must be in-bounds.
    pub unsafe fn take(chunks: &[&Self], rows: &[RowRef]) -> BinaryViewArray {
        let validity = unsafe { take_validity(chunks, rows, |chunk| chunk.validity.as_ref()) };
        let mut out = ViewBuilder::new(rows.len());
        // The position in the output of the first buffer of the dictionary of a chunk.
        let mut first_buffer: Vec<Option<u32>> = vec![None; chunks.len()];
        for (row, at) in rows.iter().enumerate() {
            unsafe { prefetch(rows, row, |chunk| chunks.get_unchecked(chunk).values.ints()) };
            let (chunk, i) = (at.chunk as usize, at.row as usize);
            match unsafe { &chunks.get_unchecked(chunk).values } {
                BinaryValues::Dictionary(codes, dictionary) => unsafe {
                    let (code, _) = codes.get_unchecked(i);
                    let mut view = *dictionary.views().get_unchecked(code as usize);
                    if !view.is_inline() {
                        view.buffer_idx += *first_buffer[chunk]
                            .get_or_insert_with(|| out.push_buffers(dictionary.data_buffers()));
                    }
                    out.push_view(view);
                },
                BinaryValues::Numbers {
                    template,
                    digits,
                    numbers,
                } => {
                    let (mut number, _) = unsafe { numbers.get_unchecked(i) };
                    out.push_with(template.len(), |bytes| {
                        bytes.write_copy_of_slice(template);
                        for position in digits.iter().rev() {
                            bytes[*position as usize].write(b'0' + (number % 10) as u8);
                            number /= 10;
                        }
                        template.len()
                    });
                },
                BinaryValues::Bytes(offsets, bytes, symbols) => {
                    let value = unsafe {
                        let (start, _) = offsets.get_unchecked(i);
                        let (end, _) = offsets.get_unchecked(i + 1);
                        bytes.get_unchecked(start as usize..end as usize)
                    };
                    match symbols {
                        None => out.push_with(value.len(), |bytes| {
                            bytes[..value.len()].write_copy_of_slice(value);
                            value.len()
                        }),
                        Some(symbols) => {
                            let decompressor =
                                Decompressor::new(&symbols.symbols, &symbols.lengths);
                            let max_len = decompressor.max_decompression_capacity(value) + 8;
                            out.push_with(max_len, |bytes| {
                                decompressor.decompress_into(value, bytes)
                            });
                        },
                    }
                },
            }
        }
        out.finish(validity)
    }

    pub fn size(&self) -> usize {
        let values = match &self.values {
            BinaryValues::Dictionary(codes, dictionary) => {
                codes.size() + dictionary.len() * size_of::<View>() + dictionary.total_buffer_len()
            },
            BinaryValues::Numbers { numbers, .. } => numbers.size(),
            BinaryValues::Bytes(offsets, bytes, symbols) => {
                offsets.size() + bytes.len() + symbols.as_ref().map_or(0, |_| size_of::<Symbols>())
            },
        };
        values + validity_size(self.validity.as_ref())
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

    fn roundtrip<T: Packable>(values: Vec<Option<T>>) -> usize {
        let array = PrimitiveArray::from_iter(values);
        let compressed = CompressedPrimitive::new(&array);
        let result: PrimitiveArray<T> = compressed.decompress(array.dtype().clone());
        // Compares the bits of floats.
        let bits =
            |array: &PrimitiveArray<T>, i| (!array.is_null(i)).then(|| array.value(i).to_bits());
        assert_eq!(result.len(), array.len());
        for i in 0..array.len() {
            assert_eq!(bits(&result, i), bits(&array, i));
        }

        let other = array.clone().sliced(array.len() / 3, array.len() / 2);
        let chunks = [&compressed, &CompressedPrimitive::new(&other)];
        let rows = some_rows([array.len(), other.len()]);
        let taken: PrimitiveArray<T> =
            unsafe { CompressedPrimitive::take(&chunks, &rows, array.dtype().clone()) };
        for (i, at) in rows.iter().enumerate() {
            let expected = [&array, &other][at.chunk as usize];
            assert_eq!(bits(&taken, i), bits(expected, at.row as usize));
        }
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
        // One value in a block of decimals that is not one.
        for value in special {
            let mut values = vec![Some(1.25); 3000];
            values[1500] = Some(value);
            values[2500] = None;
            roundtrip(values);
        }
    }

    fn roundtrip_binary(values: Vec<Option<String>>) -> (usize, CompressedBinary) {
        let array = BinaryViewArray::from_slice(&values);
        let compressed = CompressedBinary::new(&array);
        assert_eq!(compressed.decompress(), array);
        let other = array.clone().sliced(array.len() / 3, array.len() / 2);
        let chunks = [&compressed, &CompressedBinary::new(&other)];
        let rows = some_rows([array.len(), other.len()]);
        let taken = unsafe { CompressedBinary::take(&chunks, &rows) };
        for (i, at) in rows.iter().enumerate() {
            let expected = [&array, &other][at.chunk as usize];
            assert_eq!(taken.get(i), expected.get(at.row as usize));
        }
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
        let compressed = CompressedBinary::new(&array);
        assert!(matches!(compressed.values, BinaryValues::Bytes(_, _, None)));
        assert_eq!(compressed.decompress(), array);
    }

    #[test]
    fn numbers() {
        for prefix in ["", "id-", "a prefix that is long 7", "42"] {
            let value = |i: usize| format!("{prefix}{:09}", i * 7919);
            let values = |f: &dyn Fn(usize) -> Option<String>| (0..3000).map(f).collect::<Vec<_>>();
            let is_number = |compressed: CompressedBinary| {
                matches!(compressed.values, BinaryValues::Numbers { .. })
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
        assert!(matches!(compressed.values, BinaryValues::Numbers { .. }));
        assert!(compressed.size() < size / 10);

        let digits = (0..2000).map(|i| Some(format!("{:030}", i * 1_000_003)));
        roundtrip_binary(digits.collect());
    }
}
