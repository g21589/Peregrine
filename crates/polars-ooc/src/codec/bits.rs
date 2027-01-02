//! Bitmaps in blocks: of the values that are not null, and of booleans.
//!
//! Most blocks have only ones or only zeros, and need no more than a header. Where there are a few of
//! one kind, their places in each quarter of the block are stored, which take a byte each. Others are
//! stored as they are.

use std::ops::Range;

use polars_arrow::bitmap::bitmask::BitMask;
use polars_arrow::bitmap::{Bitmap, BitmapBuilder};
use polars_utils::mem::prefetch::prefetch_l1;

use super::rows::{Prefetch, Rows, Split, for_each_run, for_each_single};

const BLOCK_BITS: usize = 10;
const BLOCK: usize = 1 << BLOCK_BITS;
const WORDS: usize = BLOCK / 64;
/// The values whose places are stored relative to the same one.
const PART: usize = 256;
const PARTS: usize = BLOCK / PART;
/// The bytes that are compared at once.
const LANES: usize = 32;
/// At most so many places are stored, which take up to a quarter of what the bits take. To find a bit is
/// faster than to find a place.
const MAX_PLACES: usize = BLOCK / 8 / 4 - PARTS;

/// Where the data of a block starts, in units of four bytes, and its kind in the lowest bits.
#[derive(Clone, Copy)]
struct Block(u32);

/// All are zeros, or all are ones.
const ZEROS: u32 = 0;
const ONES: u32 = 1;
/// The number of places up to the end of each part, and then the places of the ones, or of the zeros.
const SOME_ONES: u32 = 2;
const SOME_ZEROS: u32 = 3;
/// The data are the bits.
const BITS: u32 = 4;
const KIND_BITS: u32 = 3;
const UNIT: usize = size_of::<u32>();

impl Block {
    #[inline(always)]
    fn kind(self) -> u32 {
        self.0 & ((1 << KIND_BITS) - 1)
    }

    #[inline(always)]
    fn start(self) -> usize {
        (self.0 >> KIND_BITS) as usize * UNIT
    }
}

/// A bitmap of which any bit can be read.
pub struct CompressedBits {
    len: usize,
    blocks: Vec<Block>,
    /// Ends with [`LANES`] bytes that are not used.
    data: Vec<u8>,
}

/// The bits of a block. Those after the end are zeros.
fn words(bits: BitMask) -> [u64; WORDS] {
    let word = |i| bits.get_u32(i) as u64 | (bits.get_u32(i + 32) as u64) << 32;
    std::array::from_fn(|i| match 64 * i < bits.len() {
        true => word(64 * i),
        false => 0,
    })
}

impl CompressedBits {
    pub fn new(bitmap: &Bitmap) -> Self {
        let len = bitmap.len();
        let bits = BitMask::from_bitmap(bitmap);
        let mut blocks = Vec::with_capacity(len.div_ceil(BLOCK));
        let mut data = Vec::new();
        for start in (0..len).step_by(BLOCK) {
            let len = (len - start).min(BLOCK);
            let mut words = words(bits.sliced(start, len));
            let num_ones: u32 = words.iter().map(|word| word.count_ones()).sum();
            let num_ones = num_ones as usize;
            let num_zeros = len - num_ones;
            let kind = match (num_ones, num_zeros) {
                (_, 0) => ONES,
                (0, _) => ZEROS,
                (..=MAX_PLACES, _) => SOME_ONES,
                (_, ..=MAX_PLACES) => SOME_ZEROS,
                _ => BITS,
            };
            let at = u32::try_from(data.len() / UNIT).unwrap();
            blocks.push(Block(at << KIND_BITS | kind));
            match kind {
                SOME_ONES | SOME_ZEROS => {
                    if kind == SOME_ZEROS {
                        words.iter_mut().for_each(|word| *word = !*word);
                        // Not those after the end.
                        if len < BLOCK {
                            words[len / 64] &= (1 << (len % 64)) - 1;
                            words[len / 64 + 1..].fill(0);
                        }
                    }
                    let first = data.len();
                    data.extend_from_slice(&[0; PARTS]);
                    for (i, words) in words.chunks(WORDS / PARTS).enumerate() {
                        for (j, word) in words.iter().enumerate() {
                            let mut word = *word;
                            while word != 0 {
                                data.push((64 * j) as u8 + word.trailing_zeros() as u8);
                                word &= word - 1;
                            }
                        }
                        data[first + i] = (data.len() - first - PARTS) as u8;
                    }
                    data.resize(data.len().next_multiple_of(UNIT), 0);
                },
                BITS => data.extend(words.iter().flat_map(|word| word.to_le_bytes())),
                _ => {},
            }
        }
        if !data.is_empty() {
            data.extend_from_slice(&[0; LANES]);
            data.shrink_to_fit();
        }
        Self { len, blocks, data }
    }

    /// As [`new`](Self::new), if any value is null.
    pub fn of_validity(validity: Option<&Bitmap>) -> Option<Self> {
        validity.filter(|v| v.unset_bits() > 0).map(Self::new)
    }

    pub fn size(&self) -> usize {
        size_of_val(&*self.blocks) + self.data.len()
    }

    /// # Safety
    /// `i` must be in-bounds.
    #[inline(always)]
    pub unsafe fn get_unchecked(&self, i: usize) -> bool {
        debug_assert!(i < self.len);
        let block = unsafe { *self.blocks.get_unchecked(i >> BLOCK_BITS) };
        let kind = block.kind();
        if kind <= ONES {
            return kind == ONES;
        }
        let i = i & (BLOCK - 1);
        // SAFETY: the data of a block has what is read here, and the padding after it.
        unsafe {
            let data = self.data.as_ptr().add(block.start());
            if kind == BITS {
                return data.add(i / 8).read() >> (i % 8) & 1 == 1;
            }
            let part = i / PART;
            let ends = data.cast::<[u8; PARTS]>().read();
            let first = if part == 0 {
                0
            } else {
                ends[part - 1] as usize
            };
            let places = data.add(PARTS + first);
            let is_found = contains(places, ends[part] as usize - first, i as u8);
            is_found == (kind == SOME_ONES)
        }
    }

    /// The bits of a block.
    fn words(&self, i: usize) -> [u64; WORDS] {
        let block = self.blocks[i];
        let data = &self.data[block.start().min(self.data.len())..];
        let kind = block.kind();
        match kind {
            ZEROS => [0; WORDS],
            ONES => [u64::MAX; WORDS],
            BITS => {
                std::array::from_fn(|i| u64::from_le_bytes(data[8 * i..][..8].try_into().unwrap()))
            },
            _ => {
                let mut words = [0; WORDS];
                let (ends, places) = data.split_at(PARTS);
                let mut first = 0;
                for (part, end) in ends.iter().enumerate() {
                    for place in &places[first..*end as usize] {
                        let i = part * PART + *place as usize;
                        words[i / 64] |= 1 << (i % 64);
                    }
                    first = *end as usize;
                }
                if kind == SOME_ZEROS {
                    words.iter_mut().for_each(|word| *word = !*word);
                }
                words
            },
        }
    }

    pub fn decompress(&self, rows: Range<usize>) -> Bitmap {
        assert!(rows.start <= rows.end && rows.end <= self.len);
        if rows.is_empty() {
            return Bitmap::new();
        }
        let first = rows.start / BLOCK;
        let blocks = first..rows.end.div_ceil(BLOCK);
        let len = blocks.len() * BLOCK;
        let mut bytes = Vec::with_capacity(len / 8);
        for i in blocks {
            bytes.extend(self.words(i).iter().flat_map(|word| word.to_le_bytes()));
        }
        Bitmap::from_u8_vec(bytes, len).sliced(rows.start - first * BLOCK, rows.len())
    }

    /// Divides the bits.
    pub fn split(&self, split: Split) -> Vec<Self> {
        let bits = self.decompress(0..self.len);
        let (bytes, offset, _) = bits.as_slice();
        assert_eq!(offset, 0);
        let parts = split.parts().map(|rows| {
            let mut out = Vec::with_capacity(rows.len().next_multiple_of(64) / 8);
            for rows in rows.chunks(64) {
                let mut word = 0u64;
                for (i, row) in rows.iter().enumerate() {
                    assert!((*row as usize) < self.len);
                    word |= ((bytes[*row as usize / 8] >> (row % 8) & 1) as u64) << i;
                }
                out.extend_from_slice(&word.to_le_bytes());
            }
            Self::new(&Bitmap::from_u8_vec(out, rows.len()))
        });
        parts.collect()
    }

    pub fn split_validity(this: Option<&Self>, split: Split) -> Vec<Option<Self>> {
        match this {
            None => std::iter::repeat_with(|| None).take(split.len()).collect(),
            Some(this) => this.split(split).into_iter().map(Some).collect(),
        }
    }

    /// Which rows are not null.
    pub fn slice_validity(this: Option<&Self>, rows: Range<usize>) -> Option<Bitmap> {
        let validity = this?.decompress(rows);
        (validity.unset_bits() > 0).then_some(validity)
    }

    pub fn size_of_validity(this: Option<&Self>) -> usize {
        this.map_or(0, Self::size)
    }

    /// Reads rows of bitmaps. Those that are missing have only ones.
    ///
    /// # Safety
    /// The rows must be in-bounds.
    pub unsafe fn take(chunks: &[Option<&Self>], rows: Rows) -> Bitmap {
        let mut out = BitmapBuilder::with_capacity(rows.len());
        match rows {
            Rows::Ranges(ranges, _) => {
                for range in ranges {
                    match chunks[range.chunk as usize] {
                        None => out.extend_constant(range.rows().len(), true),
                        Some(bits) => out.extend_from_bitmap(&bits.decompress(range.rows())),
                    }
                }
            },
            Rows::Runs(rows, runs) => for_each_run(rows, runs, |chunk, rows| match chunks[chunk] {
                None => out.extend_constant(rows.len(), true),
                // SAFETY: there is space for all rows.
                Some(bits) => unsafe { bits.take_run(rows, &mut out) },
            }),
            Rows::Single(rows) => {
                let chunks: Vec<_> = chunks.iter().map(|bits| MaybeBits(*bits)).collect();
                let chunks: Vec<_> = chunks.iter().collect();
                // SAFETY: as above.
                unsafe {
                    for_each_single(
                        &chunks,
                        rows,
                        |bits| bits,
                        |bits, row| {
                            out.push_unchecked(bits.0.is_none_or(|bits| bits.get_unchecked(row)));
                        },
                    );
                }
            },
        }
        out.freeze()
    }

    /// # Safety
    /// The rows must be in-bounds, and there has to be space for them.
    unsafe fn take_run(&self, rows: &[u32], out: &mut BitmapBuilder) {
        /// It is faster to unpack a whole block if so many bits are needed.
        const MIN_UNPACKED: usize = 32;

        let mut i = 0;
        while i < rows.len() {
            let block = rows[i] as usize >> BLOCK_BITS;
            let is_same = |row: &&u32| **row as usize >> BLOCK_BITS == block;
            let is_unpacked = rows.get(i + MIN_UNPACKED - 1).as_ref().is_some_and(is_same);
            if !is_unpacked {
                unsafe { out.push_unchecked(self.get_unchecked(rows[i] as usize)) };
                i += 1;
                continue;
            }
            let words = self.words(block);
            // The rows do not have to ascend.
            for row in rows[i..].iter().take_while(is_same) {
                let bit = *row as usize % BLOCK;
                unsafe { out.push_unchecked(words[bit / 64] >> (bit % 64) & 1 == 1) };
                i += 1;
            }
        }
    }

    /// # Safety
    /// The rows must be in-bounds.
    pub unsafe fn take_validity<T>(
        chunks: &[&T],
        rows: Rows,
        validity: impl Fn(&T) -> Option<&Self>,
    ) -> Option<Bitmap> {
        let chunks: Vec<_> = chunks.iter().map(|chunk| validity(chunk)).collect();
        if chunks.iter().all(|bits| bits.is_none()) {
            return None;
        }
        let out = unsafe { Self::take(&chunks, rows) };
        (out.unset_bits() > 0).then_some(out)
    }
}

/// Whether a value is in the first `len` bytes.
///
/// # Safety
/// [`LANES`] bytes after these have to exist too.
#[inline(always)]
unsafe fn contains(bytes: *const u8, len: usize, value: u8) -> bool {
    let mut is_found = false;
    for start in (0..len).step_by(LANES) {
        // The compiler compares them all at once.
        let bytes = unsafe { bytes.add(start).cast::<[u8; LANES]>().read() };
        let mut found = 0u32;
        for (i, byte) in bytes.iter().enumerate() {
            found |= ((*byte == value) as u32) << i;
        }
        let num_used = (len - start).min(LANES);
        is_found |= found << (LANES - num_used) != 0;
    }
    is_found
}

struct MaybeBits<'a>(Option<&'a CompressedBits>);

impl Prefetch for MaybeBits<'_> {
    #[inline(always)]
    fn prefetch_place(&self, row: usize) {
        if let Some(bits) = self.0 {
            prefetch_l1(bits.blocks.as_ptr().wrapping_add(row >> BLOCK_BITS).cast());
        }
    }

    #[inline(always)]
    unsafe fn prefetch_value(&self, row: usize) {
        if let Some(bits) = self.0 {
            let block = unsafe { *bits.blocks.get_unchecked(row >> BLOCK_BITS) };
            if block.kind() > ONES {
                // Places take up to two lines of the cache, and bits exactly these.
                let start = bits.data.as_ptr().wrapping_add(block.start());
                prefetch_l1(start);
                prefetch_l1(start.wrapping_add(BLOCK / 8 / 2));
            }
        }
    }
}
