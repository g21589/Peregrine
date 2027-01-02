//! Integers of up to 64 bits in blocks, each in the format that takes the fewest bits.
//!
//! Value `i` of a block is `base + factor * delta(i)`, or `base - factor * delta(i)`. The base is
//! that of the block, and the factor that of all blocks, such as 1,000,000 for times in microseconds
//! that are whole seconds. The deltas are numbers from zero on. They are stored as
//!
//! - [`Kind::Flat`]: packed into as few bits as the largest one needs,
//! - [`Kind::Line`]: as `Flat`, plus the height of a line, for values that go up or down evenly,
//! - [`Kind::Steps`]: for values that never go down, or never up. The lower bits of every delta are
//!   packed, and the upper ones are the number of zeros before its one in a bitmap. This takes
//!   about two bits more than an average step has, however much the steps differ,
//! - [`Kind::Runs`]: the deltas of runs of equal values, and where the runs start.
//!
//! Values that would make all others take more bits are patches, which are stored on their own.

use std::hint::select_unpredictable;
use std::mem::MaybeUninit;
use std::ops::Range;

use polars_arrow::bitmap::Bitmap;
use polars_arrow::bitmap::bitmask::BitMask;
use polars_utils::mem::prefetch::prefetch_l1;

use super::numbers::{
    Decimals, Factor, MIN_BITS, Meaning, Numbers, Packable, decode_near, rotate_back,
};
use super::rows::{PREFETCH_VALUE, Prefetch, Split};
use super::simd::{self, Add, AddProduct, Order, PADDING, get, mask, pack, packed_len};

pub const BLOCK_BITS: usize = 10;
pub const BLOCK: usize = 1 << BLOCK_BITS;
/// The bytes of a word, of which the data consists.
const WORD: usize = size_of::<u64>();

/// Deltas that are unpacked eight at a time.
pub type Buffer = [u64; BLOCK + 8];

/// How the deltas of a block are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Kind {
    Flat,
    Line,
    Steps,
    Runs,
}

/// The header of a block.
#[derive(Clone, Copy)]
pub struct Block {
    pub base: u64,
    /// Where its deltas start in the data, in words. Its patches are before that.
    start: u32,
    kind: Kind,
    pub meaning: Meaning,
    num_bits: u8,
    flags: u8,
}

const _: () = assert!(size_of::<Block>() == 16);

/// There are patches.
const PATCHED: u8 = 1;
/// There are patches, and only values with the largest delta that the bits can hold can have one.
const MARKED: u8 = 2;
/// The deltas are subtracted from the base.
const DOWN: u8 = 4;

/// Integers, or the numbers that other values are made of.
pub struct Ints {
    len: usize,
    blocks: Vec<Block>,
    /// Ends with [`PADDING`].
    data: Vec<u64>,
    /// What the numbers stand for in blocks of [`Meaning::Numbers`].
    numbers: Numbers,
}

// The layout of the patches, which end where the deltas start: the packed values, the positions in
// the block as `u16`, the base of the values, and the number of patches and of bits.
const PATCH_HEADER: usize = 2;

/// Patches of a block.
#[derive(Clone, Copy)]
struct Patches<'a> {
    positions: &'a [u16],
    values: *const u8,
    base: u64,
    num_bits: usize,
}

impl Patches<'_> {
    /// The value at a position in the block, if it has a patch.
    #[inline]
    fn find(&self, position: usize) -> Option<u64> {
        let i = self.positions.partition_point(|p| (*p as usize) < position);
        (self.positions.get(i) == Some(&(position as u16))).then(|| self.value(i))
    }

    #[inline(always)]
    fn value(&self, i: usize) -> u64 {
        // SAFETY: there is a value for every position, and they are followed by the header.
        self.base
            .wrapping_add(unsafe { get(self.values, self.num_bits, i) })
    }
}

// The layout of steps: positions in the bitmap of every 64th one (of which the first is zero, so
// that the length of the bitmap is there), the bitmap, and the packed lower bits.
const STEPS_PER_SAMPLE: usize = 64;
const SAMPLE_WORDS: usize = BLOCK / STEPS_PER_SAMPLE * size_of::<u16>() / WORD;

// The layout of runs: their number and where they start as `u16`, or if there are more, the number of
// runs that start before the second, third and fourth 256 values, and a bitmap of the starts. Then the
// packed deltas of the runs.
const MAX_LISTED_RUNS: usize = 63;
const BITMAP_WORDS: usize = BLOCK / 64;

fn words_of_list(num_runs: usize) -> usize {
    (1 + num_runs).div_ceil(4)
}

/// The position of one number `n` in a word.
#[inline(always)]
fn select(word: u64, n: u32) -> u32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    // SAFETY: the instruction exists.
    return unsafe { std::arch::x86_64::_pdep_u64(1 << n, word) }.trailing_zeros();
    #[allow(unreachable_code)]
    {
        let mut word = word;
        for _ in 0..n {
            word &= word - 1;
        }
        word.trailing_zeros()
    }
}

/// Calls `f` with the position of every one, from the lowest on.
#[inline(always)]
pub fn for_each_one(words: impl Iterator<Item = u64>, mut f: impl FnMut(usize)) {
    for (i, mut word) in words.enumerate() {
        while word != 0 {
            f(64 * i + word.trailing_zeros() as usize);
            word &= word - 1;
        }
    }
}

// Packing.

/// What is known about the neighbors in a block.
struct Changes {
    /// The pairs that are not equal. Not exact if most of them are not.
    len: usize,
    never_down: bool,
    never_up: bool,
}

impl Changes {
    fn of(values: &[u64]) -> Self {
        // Most blocks are in no order, which shows after a few values.
        const SAMPLES: usize = 32;
        if values.len() >= 8 * SAMPLES {
            let places = [0, 1, 2, 3].map(|i| i * (values.len() - SAMPLES - 1) / 3);
            let (up, down) = places.iter().fold((0, 0), |(up, down), i| {
                let (more_up, more_down) = simd::count_changes(&values[*i..][..SAMPLES + 1]);
                (up + more_up, down + more_down)
            });
            if up > 0 && down > 0 && up + down >= 4 * SAMPLES * 7 / 8 {
                return Self {
                    len: values.len() - 1,
                    never_down: false,
                    never_up: false,
                };
            }
        }
        let (up, down) = simd::count_changes(values);
        Self {
            len: up + down,
            never_down: down == 0,
            never_up: up == 0,
        }
    }
}

#[inline(always)]
pub fn bits_of(value: u64) -> usize {
    (64 - value.leading_zeros()) as usize
}

/// A set of positions in a block.
#[derive(Clone, Default)]
pub struct Positions {
    words: [u64; BITMAP_WORDS],
    len: usize,
}

impl Positions {
    #[inline(always)]
    pub fn insert(&mut self, i: usize) {
        self.len += (self.words[i / 64] >> (i % 64) & 1 == 0) as usize;
        self.words[i / 64] |= 1 << (i % 64);
    }

    /// After more were added to the words.
    fn count(&mut self) {
        self.len = self
            .words
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum();
    }
}

/// What to do with a flat block to leave out values that are far from the others.
#[derive(Clone, Copy)]
struct Cut {
    base: u64,
    num_bits: usize,
    cost: usize,
}

/// Finds whether most of the values are in a range that takes fewer bits.
fn find_cut(values: &[u64], min: u64, range: u64, patch_bits: usize) -> Option<Cut> {
    let num_bits = bits_of(range);
    if values.len() < 64 || num_bits < 2 {
        return None;
    }
    let (low, high) = simd::common_range(values);
    // For numbers that are not far from each other, the range of most of them is a bit smaller.
    if bits_of(high - low) + 1 >= num_bits {
        return None;
    }
    let margin = 2 * (high - low) + 1;
    let within = (
        low.saturating_sub(margin).max(min),
        high.saturating_add(margin),
    );
    let (low, high) = simd::min_max_within(values, within);
    let inner_bits = bits_of(high - low);
    let base = if bits_of(high - min) <= inner_bits {
        min
    } else {
        low
    };
    // Tries a few widths at once.
    let first = (inner_bits + 1).saturating_sub(simd::WIDTHS);
    let limits = std::array::from_fn(|i| mask(first + i));
    // The largest delta marks the patches.
    let (num_outside, num_values) = simd::count_from(values, base, limits);
    let costs = (num_outside.iter().enumerate())
        .map(|(i, num)| (first + i, *num as usize))
        .filter(|(width, num)| *width < num_bits && (*width > 0 || *num < num_values))
        .map(|(width, num)| (width, num * values.len() / num_values))
        .map(|(width, num)| (width, 128 + values.len() * width + num * patch_bits));
    let (num_bits, cost) = costs.min_by_key(|(_, cost)| *cost)?;
    Some(Cut {
        base,
        num_bits,
        cost,
    })
}

impl Ints {
    pub fn new(len: usize, numbers: Numbers) -> Self {
        Self {
            len,
            blocks: Vec::with_capacity(len.div_ceil(BLOCK)),
            data: Vec::new(),
            numbers,
        }
    }

    /// Makes room for some more words, and returns where they start. Also for the blocks after this
    /// one, as if they were like those so far: columns are compressed in small parts, and growing in
    /// many steps takes as long as the compression.
    fn reserve(&mut self, num_words: usize) {
        const PADDING_WORDS: usize = PADDING / WORD;
        let (len, capacity) = (self.data.len(), self.data.capacity());
        if len + num_words + PADDING_WORDS <= capacity {
            return;
        }
        // This can be called before or after the block is added.
        let (num_blocks, num_done) = (self.len.div_ceil(BLOCK), self.blocks.len().max(1));
        let expected = (len + num_words) * num_blocks.max(num_done) / num_done;
        let expected = (expected + expected / 16).max(capacity + capacity / 4);
        self.data.reserve_exact(expected + PADDING_WORDS - len);
    }

    /// Adds packed values.
    fn push_packed(&mut self, values: &[u64], base: u64, num_bits: usize) {
        let num_words = packed_len(values.len(), num_bits).div_ceil(WORD);
        self.reserve(num_words);
        let len = self.data.len();
        // SAFETY: there is room for the values and the padding. All words up to the new length are
        // written.
        unsafe {
            pack(
                values,
                base,
                num_bits,
                self.data.as_mut_ptr().add(len).cast(),
            );
            self.data.set_len(len + num_words);
        }
    }

    /// Adds integers of 16 bits, and fills up the last word.
    fn push_shorts(&mut self, shorts: impl Iterator<Item = u16>, len: usize) {
        let num_words = len.div_ceil(WORD / 2);
        self.reserve(num_words);
        let start = self.data.len();
        self.data.resize(start + num_words, 0);
        let (_, words, _) = unsafe { self.data[start..].align_to_mut::<u16>() };
        words
            .iter_mut()
            .zip(shorts)
            .for_each(|(to, from)| *to = from);
    }

    /// Adds patches with the bits of values at some positions.
    fn push_patches<T: Packable>(&mut self, patches: &Positions, values: &[T]) {
        let positions = || {
            let mut positions = Vec::with_capacity(patches.len);
            for_each_one(patches.words.iter().copied(), |i| positions.push(i as u16));
            positions
        };
        let positions = positions();
        let numbers = positions.iter().map(|i| values[*i as usize].to_ordered());
        let numbers: Vec<u64> = numbers.collect();
        let min = *numbers.iter().min().unwrap();
        let num_bits = bits_of(numbers.iter().max().unwrap() - min);
        self.push_packed(&numbers, min, num_bits);
        self.push_shorts(positions.iter().copied(), positions.len());
        self.reserve(PATCH_HEADER);
        self.data.push(min.wrapping_add(T::ORDERED_TO_BITS));
        self.data.push((positions.len() | num_bits << 16) as u64);
    }

    /// Adds a block, which has [`BLOCK`] values unless it is the last one. `numbers` are what the
    /// `values` are made of. Where there are `patches`, they can be anything, but are best close to
    /// the others.
    #[inline(never)]
    pub fn push<T: Packable>(
        &mut self,
        numbers: &mut [u64],
        mut meaning: Meaning,
        mut patches: Positions,
        values: &[T],
    ) {
        let len = numbers.len();
        // From here on, numbers are at least `min`, and only their distance from it counts.
        let order = match &self.numbers {
            Numbers::Decimals(_) if meaning == Meaning::Numbers => Order::Floats,
            _ if T::BITS <= 32 && !T::IS_FLOAT => Order::Halves,
            _ => Order::Any,
        };
        let (mut min, max) = simd::min_max(numbers, order);
        let base = min;
        let mut range = max - min;
        let mut factor = Factor::ONE;
        if meaning == Meaning::Numbers
            && range > 0
            && let Numbers::Multiples(multiples) = &self.numbers
            && !multiples.is_one()
        {
            if multiples.divide(numbers, min, range) {
                factor = *multiples;
                range = factor.divide_one(range);
                min = 0;
            } else {
                meaning = Meaning::Bits;
            }
        }

        let flat_bits = bits_of(range);
        let mut kind = Kind::Flat;
        let mut best = len * flat_bits;
        let mut consider = |cost: usize, other: Kind| {
            if cost < best {
                (best, kind) = (cost, other);
            }
        };
        // For steps.
        let mut changes = None;
        let low_bits = (range / len as u64).checked_ilog2().unwrap_or(0) as usize;
        // For lines.
        let mut line = Line::default();
        let mut cut = None;
        if flat_bits > 1 {
            let changes = changes.insert(Changes::of(numbers));
            let is_monotone = changes.never_down || changes.never_up;
            let first_to_last = numbers[len - 1].wrapping_sub(numbers[0]) as i64;
            if range < MAX_LINE_RANGE && first_to_last.unsigned_abs() >= range / 2 {
                let slope = (first_to_last << BLOCK_BITS) / (len as i64 - 1);
                // Most blocks that take less in another way are far from the line somewhere here.
                let limit = match is_monotone {
                    true => 8 * (range / len as u64 + 1),
                    false => range / 8,
                };
                let is_close = (1..8).all(|i| {
                    let i = i * len / 8;
                    let distance = numbers[i]
                        .wrapping_sub(numbers[0])
                        .wrapping_sub(height(slope, i));
                    (distance as i64).unsigned_abs() <= limit
                });
                if is_close {
                    line = Line::find(numbers, slope);
                    consider(64 + len * line.num_bits, Kind::Line);
                }
            }
            if is_monotone {
                let num_words = (len + (range >> low_bits) as usize).div_ceil(64);
                consider(
                    64 * (SAMPLE_WORDS + num_words) + len * low_bits,
                    Kind::Steps,
                );
            }
            let num_runs = changes.len + 1;
            let num_words = match num_runs <= MAX_LISTED_RUNS {
                true => words_of_list(num_runs),
                false => 1 + BITMAP_WORDS,
            };
            consider(64 * num_words + num_runs * flat_bits, Kind::Runs);
            if !is_monotone {
                let patch_bits = 16 + T::BITS.min(flat_bits + factor.shift as usize + 8);
                cut = find_cut(numbers, min, range, patch_bits).filter(|cut| cut.cost < best);
            }
        }

        // The distance of the first delta from the smallest number.
        let mut offset = 0u64;
        let mut flags = 0;
        let mut num_bits = flat_bits;
        if let Some(cut) = cut {
            kind = Kind::Flat;
            num_bits = cut.num_bits;
            offset = cut.base - min;
            simd::cut_off(numbers, cut.base, mask(num_bits), &mut patches.words);
            patches.count();
            min = 0;
        } else {
            match kind {
                Kind::Flat | Kind::Runs => {},
                Kind::Line => {
                    let first = numbers[0].wrapping_add(line.lowest);
                    let base = 0u64.wrapping_sub(first);
                    simd::add_line(numbers, line.slope, BLOCK_BITS as u32, base, true);
                    offset = first.wrapping_sub(min);
                    num_bits = line.num_bits;
                },
                Kind::Steps => {
                    if !changes.as_ref().unwrap().never_down {
                        // From the largest one down.
                        offset = range;
                        flags |= DOWN;
                    }
                    num_bits = low_bits;
                },
            }
        }

        if patches.len > 0 {
            flags |= PATCHED;
            self.push_patches(&patches, values);
            // Unless another value has this delta.
            let limit = mask(num_bits);
            if kind == Kind::Flat && (cut.is_some() || range < limit) {
                flags |= MARKED;
                for_each_one(patches.words.iter().copied(), |i| numbers[i] = min + limit);
            }
        }
        let mut base = base.wrapping_add(factor.multiply(offset));
        if !T::IS_FLOAT {
            base = base.wrapping_add(T::ORDERED_TO_BITS);
        }
        self.blocks.push(Block {
            base,
            start: u32::try_from(self.data.len()).unwrap(),
            kind,
            meaning,
            num_bits: num_bits as u8,
            flags,
        });
        match kind {
            Kind::Flat => self.push_packed(numbers, min, num_bits),
            Kind::Line => {
                self.reserve(1);
                self.data.push(line.slope as u64);
                self.push_packed(numbers, 0, num_bits);
            },
            Kind::Steps if flags & DOWN == 0 => {
                self.push_steps(numbers, |number| number - min, num_bits);
            },
            Kind::Steps => self.push_steps(numbers, |number| min + range - number, num_bits),
            Kind::Runs => self.push_runs(numbers, changes.unwrap().len + 1, min, num_bits),
        }
    }

    /// Adds numbers as steps of the deltas that a function returns.
    #[inline(always)]
    fn push_steps(&mut self, numbers: &mut [u64], delta: impl Fn(u64) -> u64, low_bits: usize) {
        let len = numbers.len();
        let position = |numbers: &[u64], i: usize| i + (delta(numbers[i]) >> low_bits) as usize;
        let num_words = (position(numbers, len - 1) + 1).div_ceil(64);
        self.reserve(SAMPLE_WORDS + num_words);
        let start = self.data.len();
        self.data.resize(start + SAMPLE_WORDS + num_words, 0);
        let (samples, bitmap) = self.data[start..].split_at_mut(SAMPLE_WORDS);
        // Writes the word each time, which is faster than to read it again or to guess if it is full.
        let (mut at, mut word) = (0, 0u64);
        for i in 0..len {
            let position = position(numbers, i);
            word = if position / 64 == at { word } else { 0 };
            at = position / 64;
            word |= 1 << (position % 64);
            bitmap[at] = word;
        }
        let sample = |i: usize| match i * STEPS_PER_SAMPLE {
            0 => num_words as u64,
            i if i < len => position(numbers, i) as u64,
            _ => 0,
        };
        for (i, word) in samples.iter_mut().enumerate() {
            *word = (0..4).fold(0, |word, j| word | sample(4 * i + j) << (16 * j));
        }
        if low_bits > 0 {
            let mask = mask(low_bits);
            numbers
                .iter_mut()
                .for_each(|number| *number = delta(*number) & mask);
            self.push_packed(numbers, 0, low_bits);
        }
    }

    fn push_runs(&mut self, deltas: &mut [u64], num_runs: usize, min: u64, num_bits: usize) {
        let mut bitmap = [0u64; BITMAP_WORDS];
        simd::find_changes(deltas, &mut bitmap);
        let mut starts = [0u16; BLOCK];
        let mut run = 0;
        for_each_one(bitmap.iter().copied(), |i| {
            // At or after the run, so no later value is lost.
            deltas[run] = deltas[i];
            starts[run] = i as u16;
            run += 1;
        });
        debug_assert_eq!(run, num_runs);
        if num_runs <= MAX_LISTED_RUNS {
            let starts = std::iter::once(num_runs as u16).chain(starts[..num_runs].iter().copied());
            self.push_shorts(starts, 1 + num_runs);
        } else {
            let mut counts = num_runs as u64;
            let mut count = 0;
            for (i, words) in bitmap.chunks(4).take(3).enumerate() {
                count += words
                    .iter()
                    .map(|word| word.count_ones() as u64)
                    .sum::<u64>();
                counts |= count << (16 * (i + 1));
            }
            self.reserve(1 + BITMAP_WORDS);
            self.data.push(counts);
            self.data.extend_from_slice(&bitmap);
        }
        self.push_packed(&deltas[..num_runs], min, num_bits);
    }

    pub fn finish(mut self) -> Self {
        self.data.resize(self.data.len() + PADDING / WORD, 0);
        self.data.shrink_to_fit();
        self
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn size(&self) -> usize {
        size_of_val(&*self.data) + size_of_val(&*self.blocks)
    }
}

/// Integers that take less memory, of which any range can be read.
pub struct CompressedNumbers(Ints);

impl CompressedNumbers {
    /// This is best for numbers that go up, or are close to each other.
    pub fn new(numbers: &[u64]) -> Self {
        Self(Ints::compress_plain(numbers))
    }

    /// Calls `f` with the numbers of a range, some at a time.
    pub fn for_each(&self, range: Range<usize>, f: impl FnMut(&[u64])) {
        self.0.for_each::<u64>(range, f);
    }

    pub fn size(&self) -> usize {
        self.0.size()
    }
}

/// The largest difference between the values of a block that has a line.
const MAX_LINE_RANGE: u64 = 1 << 40;

/// A line from the first value on, and how far the others are from it.
#[derive(Default)]
struct Line {
    /// In `1 / BLOCK` per value.
    slope: i64,
    /// The distance of the value that is the furthest below it, which is negative.
    lowest: u64,
    num_bits: usize,
}

impl Line {
    #[inline(never)]
    fn find(numbers: &[u64], slope: i64) -> Self {
        // The distances are small, so they can be compared as floats.
        const ZERO: u64 = simd::INTEGER_OFFSET.to_bits();
        let mut distances = [0u64; BLOCK];
        let distances = &mut distances[..numbers.len()];
        distances.copy_from_slice(numbers);
        let base = ZERO.wrapping_sub(numbers[0]);
        simd::add_line(distances, slope, BLOCK_BITS as u32, base, true);
        let (min, max) = simd::min_max(distances, Order::Floats);
        Self {
            slope,
            lowest: min.wrapping_sub(ZERO),
            num_bits: bits_of(max - min),
        }
    }
}

/// The height of a line at a value.
#[inline(always)]
fn height(slope: i64, i: usize) -> u64 {
    (slope.wrapping_mul(i as i64) >> BLOCK_BITS) as u64
}

// Unpacking.

impl Ints {
    #[inline(always)]
    fn start_of(&self, block: &Block) -> *const u64 {
        self.data.as_ptr().wrapping_add(block.start as usize)
    }

    /// # Safety
    /// The block has to have patches.
    #[inline(always)]
    unsafe fn patches(&self, block: &Block) -> Patches<'_> {
        // SAFETY: see `push_patches`.
        unsafe {
            let end = self.start_of(block).sub(PATCH_HEADER);
            let info = end.add(1).read() as usize;
            let (len, num_bits) = (info & 0xFFFF, info >> 16);
            let positions = end.sub(len.div_ceil(WORD / 2));
            let values = positions.sub(packed_len(len, num_bits).div_ceil(WORD));
            Patches {
                positions: std::slice::from_raw_parts(positions.cast(), len),
                values: values.cast(),
                base: end.read(),
                num_bits,
            }
        }
    }

    /// The bits of a value.
    ///
    /// # Safety
    /// `i` must be in-bounds, and `T` the type of the values.
    #[inline(always)]
    pub unsafe fn get_unchecked<T: Packable>(&self, i: usize) -> u64 {
        debug_assert!(i < self.len);
        unsafe {
            let block = self.blocks.get_unchecked(i >> BLOCK_BITS);
            let i = i & (BLOCK - 1);
            let num_bits = block.num_bits as usize;
            if block.kind != Kind::Flat {
                return self.get_other::<T>(block, i);
            }
            let delta = get(self.start_of(block).cast(), num_bits, i);
            if block.flags != 0
                && (block.flags & MARKED == 0 || delta == mask(num_bits))
                && let Some(value) = self.patches(block).find(i)
            {
                return value;
            }
            self.value_of::<T>(block, delta)
        }
    }

    /// The bits of a value and the one after it.
    ///
    /// # Safety
    /// Both must be in-bounds, and `T` the type of the values.
    #[inline(always)]
    pub unsafe fn get_two<T: Packable>(&self, i: usize) -> (u64, u64) {
        debug_assert!(i + 1 < self.len);
        unsafe {
            let block = self.blocks.get_unchecked(i >> BLOCK_BITS);
            let place = i & (BLOCK - 1);
            if block.kind == Kind::Steps && place < BLOCK - 1 && block.flags & PATCHED == 0 {
                let num_bits = block.num_bits as usize;
                let (bitmap, low, mut at, mut word, bit) = self.find_step(block, place);
                let first = 64 * at + bit as usize;
                // The next one.
                word &= (u64::MAX << bit) << 1;
                while word == 0 {
                    at += 1;
                    word = bitmap.add(at).read();
                }
                let second = 64 * at + word.trailing_zeros() as usize;
                let value = |place: usize, position: usize| {
                    let delta = ((position - place) as u64) << num_bits | get(low, num_bits, place);
                    self.value_of::<T>(block, delta)
                };
                return (value(place, first), value(place + 1, second));
            }
            (self.get_unchecked::<T>(i), self.get_unchecked::<T>(i + 1))
        }
    }

    /// The bitmap of a block of steps, its packed lower bits, and the word with the one of a value, of
    /// which the bits before the sampled one are zero, and where it is there.
    ///
    /// # Safety
    /// The value must be in-bounds.
    #[inline(always)]
    unsafe fn find_step(
        &self,
        block: &Block,
        i: usize,
    ) -> (*const u64, *const u8, usize, u64, u32) {
        unsafe {
            let start = self.start_of(block);
            let samples = start.cast::<u16>();
            let num_words = samples.read() as usize;
            let sample = i / STEPS_PER_SAMPLE;
            let first = match sample {
                0 => 0,
                _ => samples.add(sample).read() as usize,
            };
            let bitmap = start.add(SAMPLE_WORDS);
            // The number of ones before the one to find, from the sampled one on.
            let mut left = (i % STEPS_PER_SAMPLE) as u32;
            let mut at = first / 64;
            let mut word = bitmap.add(at).read() & (u64::MAX << (first % 64));
            if at + 4 <= num_words {
                // Nearly always the one is in four words. Looks at all of them, as the processor would
                // often guess wrong where to stop.
                let words = [
                    word,
                    bitmap.add(at + 1).read(),
                    bitmap.add(at + 2).read(),
                    bitmap.add(at + 3).read(),
                ];
                let one = words[0].count_ones();
                let two = one + words[1].count_ones();
                let three = two + words[2].count_ones();
                let skipped =
                    (left >= one) as usize + (left >= two) as usize + (left >= three) as usize;
                left -= [0, one, two, three][skipped];
                word = words[skipped];
                at += skipped;
            }
            while left >= word.count_ones() {
                left -= word.count_ones();
                at += 1;
                word = bitmap.add(at).read();
            }
            (
                bitmap,
                bitmap.add(num_words).cast(),
                at,
                word,
                select(word, left),
            )
        }
    }

    /// For blocks that are not flat.
    ///
    /// # Safety
    /// As for [`get_unchecked`](Self::get_unchecked).
    #[inline(never)]
    unsafe fn get_other<T: Packable>(&self, block: &Block, i: usize) -> u64 {
        unsafe {
            if block.flags & PATCHED != 0
                && let Some(value) = self.patches(block).find(i)
            {
                return value;
            }
            let num_bits = block.num_bits as usize;
            let start = self.start_of(block);
            let delta = match block.kind {
                Kind::Flat => unreachable!(),
                Kind::Line => {
                    let slope = start.read() as i64;
                    get(start.add(1).cast(), num_bits, i).wrapping_add(height(slope, i))
                },
                Kind::Steps => {
                    let (_, low, at, _, bit) = self.find_step(block, i);
                    let position = 64 * at + bit as usize;
                    ((position - i) as u64) << num_bits | get(low, num_bits, i)
                },
                Kind::Runs => {
                    let counts = start.cast::<u16>();
                    let num_runs = counts.read() as usize;
                    if num_runs <= MAX_LISTED_RUNS {
                        let starts = std::slice::from_raw_parts(counts.add(1), num_runs);
                        let run = starts.iter().map(|start| (*start as usize <= i) as u16);
                        let run = run.sum::<u16>() as usize - 1;
                        get(start.add(words_of_list(num_runs)).cast(), num_bits, run)
                    } else {
                        let quarter = i / 256;
                        let mut run = match quarter {
                            0 => 0,
                            _ => counts.add(quarter).read() as u32,
                        };
                        let bitmap = start.add(1);
                        for word in 4 * quarter..i / 64 {
                            run += bitmap.add(word).read().count_ones();
                        }
                        // With the one of this run.
                        let word = bitmap.add(i / 64).read() << (63 - i % 64);
                        run += word.count_ones();
                        get(
                            start.add(1 + BITMAP_WORDS).cast(),
                            num_bits,
                            run as usize - 1,
                        )
                    }
                },
            };
            self.value_of::<T>(block, delta)
        }
    }

    /// The bits of the value with this delta.
    #[inline(always)]
    fn value_of<T: Packable>(&self, block: &Block, delta: u64) -> u64 {
        let number = |delta: u64| match block.flags & DOWN == 0 {
            true => block.base.wrapping_add(delta),
            false => block.base.wrapping_sub(delta),
        };
        if block.meaning == Meaning::Numbers {
            match &self.numbers {
                Numbers::Multiples(factor) => number(factor.multiply(delta)),
                Numbers::Decimals(decimals) => {
                    T::from_f64(decimals.decode(number(delta))).to_word()
                },
                Numbers::NearDecimals(decimals, num_bits) => {
                    decode_near::<T>(decimals, *num_bits, number(delta))
                },
            }
        } else if block.meaning == Meaning::Bits {
            number(delta)
        } else {
            rotate_back::<T>(number(delta))
        }
    }

    /// Writes the bits of all values of a block to `out`.
    ///
    /// # Safety
    /// `i` must be in-bounds, and `T` the type of the values. `out` needs room for as many values as
    /// [`BLOCK`] and eight.
    pub unsafe fn unpack_block<T: Packable>(&self, i: usize, out: *mut u64) {
        let block = unsafe { self.blocks.get_unchecked(i) };
        let len = (self.len - i * BLOCK).min(BLOCK);
        let num_bits = block.num_bits as usize;
        let start = self.start_of(block);
        // SAFETY: the formats have as many values.
        unsafe {
            match block.kind {
                Kind::Flat => self.unpack_values::<T>(block, start, len, out),
                Kind::Line => {
                    let slope = start.read() as i64;
                    simd::unpack(start.add(1).cast(), num_bits, len, Add(0), out);
                    let deltas = std::slice::from_raw_parts_mut(out, len);
                    if self.is_plain(block) {
                        simd::add_line(deltas, slope, BLOCK_BITS as u32, block.base, false);
                        return self.put_patches(block, out);
                    }
                    for (i, delta) in deltas.iter_mut().enumerate() {
                        *delta = delta.wrapping_add(height(slope, i));
                    }
                    self.map_deltas::<T>(block, deltas);
                },
                Kind::Steps => {
                    let num_words = start.cast::<u16>().read() as usize;
                    let bitmap = start.add(SAMPLE_WORDS);
                    simd::unpack(bitmap.add(num_words).cast(), num_bits, len, Add(0), out);
                    let bitmap = std::slice::from_raw_parts(bitmap, num_words);
                    let mut zeros = [0u16; BLOCK + 8];
                    simd::zeros_before_ones(bitmap, &mut zeros);
                    let deltas = std::slice::from_raw_parts_mut(out, len);
                    let down = block.flags & DOWN != 0;
                    let is_small =
                        num_bits < 32 && (zeros[len - 1] as u64 + 1) << num_bits <= 1 << 32;
                    let factor = match &self.numbers {
                        _ if self.is_plain(block) => Some(Factor::ONE),
                        Numbers::Multiples(factor) if factor.odd >> 32 == 0 => Some(*factor),
                        _ => None,
                    };
                    if let Some(Factor { odd, shift, .. }) = factor.filter(|_| is_small)
                        && block.meaning != Meaning::Rotated
                    {
                        let flip = if down { u64::MAX } else { 0 };
                        let base = block.base ^ flip;
                        let map = simd::Steps {
                            base,
                            odd: odd as u32,
                            shift,
                            flip,
                        };
                        simd::add_steps(deltas, &zeros, num_bits, map);
                        return self.put_patches(block, out);
                    }
                    for (delta, zeros) in deltas.iter_mut().zip(&zeros) {
                        *delta |= (*zeros as u64) << num_bits;
                    }
                    self.map_deltas::<T>(block, deltas);
                },
                Kind::Runs => {
                    let counts = start.cast::<u16>();
                    let num_runs = counts.read() as usize;
                    let mut runs: Buffer = [0; BLOCK + 8];
                    let runs = runs.as_mut_ptr();
                    if num_runs <= MAX_LISTED_RUNS {
                        let packed = start.add(words_of_list(num_runs));
                        self.unpack_values::<T>(block, packed, num_runs, runs);
                        let starts = std::slice::from_raw_parts(counts.add(1), num_runs);
                        for (run, start) in starts.iter().enumerate() {
                            let end = starts.get(run + 1).map_or(len, |end| *end as usize);
                            let start = *start as usize;
                            std::slice::from_raw_parts_mut(out.add(start), end - start)
                                .fill(runs.add(run).read());
                        }
                    } else {
                        let bitmap = start.add(1);
                        self.unpack_values::<T>(block, bitmap.add(BITMAP_WORDS), num_runs, runs);
                        let bitmap = std::slice::from_raw_parts(bitmap, len.div_ceil(64));
                        simd::repeat_runs(bitmap, runs, len, out);
                    }
                },
            }
            self.put_patches(block, out);
        }
    }

    /// Writes the bits of some values of a block to `out`, maybe after others. Returns where they
    /// are.
    ///
    /// # Safety
    /// As for [`unpack_block`](Self::unpack_block), and the block must have these values.
    unsafe fn unpack_part<T: Packable>(
        &self,
        i: usize,
        part: Range<usize>,
        out: *mut u64,
    ) -> usize {
        unsafe {
            let block = self.blocks.get_unchecked(i);
            if block.kind != Kind::Flat {
                self.unpack_block::<T>(i, out);
                return part.start;
            }
            // So many values start at a byte.
            let first = part.start / UNPACKED * UNPACKED;
            let skipped = first / 8 * block.num_bits as usize;
            let packed = self.start_of(block).cast::<u8>().add(skipped).cast();
            self.unpack_values::<T>(block, packed, part.end - first, out);
            if block.flags & PATCHED != 0 {
                let patches = self.patches(block);
                let skipped = patches.positions.partition_point(|p| (*p as usize) < first);
                for (i, position) in patches.positions.iter().enumerate().skip(skipped) {
                    if *position as usize >= part.end {
                        break;
                    }
                    out.add(*position as usize - first).write(patches.value(i));
                }
            }
            part.start - first
        }
    }

    /// Whether the values of a block are its numbers.
    #[inline(always)]
    fn is_plain(&self, block: &Block) -> bool {
        match block.meaning {
            Meaning::Bits => true,
            Meaning::Rotated => false,
            Meaning::Numbers => {
                matches!(&self.numbers, Numbers::Multiples(factor) if factor.is_one())
            },
        }
    }

    /// Writes the values that have patches.
    ///
    /// # Safety
    /// There has to be room for the values of the block.
    #[inline(always)]
    unsafe fn put_patches(&self, block: &Block, out: *mut u64) {
        if block.flags & PATCHED != 0 {
            unsafe {
                let patches = self.patches(block);
                for (i, position) in patches.positions.iter().enumerate() {
                    out.add(*position as usize).write(patches.value(i));
                }
            }
        }
    }

    /// Whether [`unpack_halves`](Self::unpack_halves) can unpack the block.
    #[inline(always)]
    fn has_halves(&self, i: usize) -> bool {
        let block = &self.blocks[i];
        block.kind == Kind::Flat
            && self.is_plain(block)
            && block.num_bits as usize <= simd::MAX_HALF_BITS
    }

    /// As [`unpack_block`](Self::unpack_block), for values of 32 bits.
    ///
    /// # Safety
    /// As for that, and [`has_halves`](Self::has_halves) has to be true for the block.
    unsafe fn unpack_halves<T: Packable>(&self, i: usize, out: *mut u32) {
        unsafe {
            let block = self.blocks.get_unchecked(i);
            let len = (self.len - i * BLOCK).min(BLOCK);
            let start = self.start_of(block).cast();
            simd::unpack_halves(start, block.num_bits as usize, len, block.base as u32, out);
            if block.flags & PATCHED != 0 {
                let patches = self.patches(block);
                for (i, position) in patches.positions.iter().enumerate() {
                    out.add(*position as usize).write(patches.value(i) as u32);
                }
            }
        }
    }

    /// Unpacks deltas, and writes the bits of the values.
    ///
    /// # Safety
    /// There have to be so many, and there has to be room for them and seven more.
    #[inline(always)]
    unsafe fn unpack_values<T: Packable>(
        &self,
        block: &Block,
        packed: *const u64,
        len: usize,
        out: *mut u64,
    ) {
        let (packed, num_bits) = (packed.cast(), block.num_bits as usize);
        let base = block.base;
        unsafe {
            match (&self.numbers, block.meaning) {
                (Numbers::Multiples(factor), Meaning::Numbers) if !factor.is_one() => {
                    if num_bits <= 32 && factor.odd >> 32 == 0 {
                        let Factor { odd, shift, .. } = *factor;
                        let map = AddProduct {
                            base,
                            odd: odd as u32,
                            shift,
                        };
                        return simd::unpack(packed, num_bits, len, map, out);
                    }
                },
                (Numbers::Decimals(Decimals { factor, inverse }), Meaning::Numbers) => {
                    let map = simd::Decimal {
                        offset: base,
                        factor: *factor,
                        inverse: *inverse,
                    };
                    simd::unpack(packed, num_bits, len, map, out);
                    if T::BITS < 64 {
                        for value in std::slice::from_raw_parts_mut(out, len) {
                            *value = T::from_f64(f64::from_bits(*value)).to_word();
                        }
                    }
                    return;
                },
                (Numbers::NearDecimals(decimals, near_bits), Meaning::Numbers) if T::BITS == 64 => {
                    let Decimals { factor, inverse } = *decimals;
                    let map = simd::NearDecimal {
                        base,
                        num_bits: *near_bits,
                        decimal: simd::Decimal {
                            offset: MIN_BITS,
                            factor,
                            inverse,
                        },
                    };
                    return simd::unpack(packed, num_bits, len, map, out);
                },
                (Numbers::NearDecimals(..), Meaning::Numbers) | (_, Meaning::Rotated) => {},
                _ => return simd::unpack(packed, num_bits, len, Add(base), out),
            }
            simd::unpack(packed, num_bits, len, Add(0), out);
            self.map_deltas::<T>(block, std::slice::from_raw_parts_mut(out, len));
        }
    }

    /// Replaces deltas by the bits of the values.
    #[inline(always)]
    fn map_deltas<T: Packable>(&self, block: &Block, deltas: &mut [u64]) {
        // The compiler makes a loop for each case.
        macro_rules! map {
            ($value_of:expr) => {{
                let value_of = $value_of;
                if block.flags & DOWN == 0 {
                    for delta in &mut *deltas {
                        *delta = value_of(block.base.wrapping_add(*delta));
                    }
                } else {
                    for delta in &mut *deltas {
                        *delta = value_of(block.base.wrapping_sub(*delta));
                    }
                }
            }};
        }
        match (&self.numbers, block.meaning) {
            (_, Meaning::Rotated) => map!(rotate_back::<T>),
            (Numbers::Decimals(decimals), Meaning::Numbers) => {
                map!(|number: u64| T::from_f64(decimals.decode(number)).to_word())
            },
            (Numbers::NearDecimals(decimals, num_bits), Meaning::Numbers) => {
                map!(|number: u64| decode_near::<T>(decimals, *num_bits, number))
            },
            (Numbers::Multiples(factor), Meaning::Numbers) if !factor.is_one() => {
                deltas
                    .iter_mut()
                    .for_each(|delta| *delta = factor.multiply(*delta));
                map!(|number: u64| number)
            },
            _ => map!(|number: u64| number),
        }
    }

    /// Calls `f` with the bits of the values of some rows. This is faster if many of them that follow
    /// each other are in the same block.
    ///
    /// # Safety
    /// The rows must be in-bounds, and `T` the type of the values.
    #[inline(always)]
    pub unsafe fn take<T: Packable>(&self, rows: &[u32], mut f: impl FnMut(u64)) {
        if let [row] = rows {
            return f(unsafe { self.get_unchecked::<T>(*row as usize) });
        }
        let mut i = 0;
        while i < rows.len() {
            let block = rows[i] as usize >> BLOCK_BITS;
            let is_same = |row: &&u32| **row as usize >> BLOCK_BITS == block;
            if rows.get(i + MIN_UNPACKED - 1).as_ref().is_some_and(is_same) {
                // The rows do not have to ascend.
                let len = rows[i..].iter().take_while(is_same).count();
                if len >= MIN_UNPACKED {
                    let mut buffer = MaybeUninit::<Buffer>::uninit();
                    let buffer = buffer.as_mut_ptr().cast::<u64>();
                    unsafe {
                        self.unpack_block::<T>(block, buffer);
                        for row in &rows[i..i + len] {
                            f(buffer.add(*row as usize & (BLOCK - 1)).read());
                        }
                    }
                    i += len;
                    continue;
                }
            }
            let end = (i + PREFETCH_VALUE).min(rows.len());
            for i in i..end {
                unsafe {
                    if let Some(row) = rows.get(i + PREFETCH_VALUE) {
                        // The place is in the cache already, as few blocks are used.
                        self.prefetch_value(*row as usize);
                    }
                    f(self.get_unchecked::<T>(rows[i] as usize));
                }
            }
            i = end;
        }
    }
}

/// It is faster to unpack a whole block if so many values are needed.
const MIN_UNPACKED: usize = 64;

impl Prefetch for Ints {
    #[inline(always)]
    fn prefetch_place(&self, i: usize) {
        prefetch_l1(self.blocks.as_ptr().wrapping_add(i >> BLOCK_BITS).cast());
    }

    #[inline(always)]
    unsafe fn prefetch_value(&self, i: usize) {
        debug_assert!(i < self.len);
        let block = unsafe { self.blocks.get_unchecked(i >> BLOCK_BITS) };
        let i = i & (BLOCK - 1);
        let byte = i * block.num_bits as usize / 8;
        let start = self.start_of(block).cast::<u8>();
        if block.kind != Kind::Steps {
            // The bytes that are read can be in two lines of the cache. Where the values of runs are
            // depends on their bitmap, and on the number of runs before it.
            let is_runs = block.kind == Kind::Runs;
            let first = select_unpredictable(is_runs, WORD + i / 8, byte);
            let last = select_unpredictable(is_runs, 0, byte + WORD - 1);
            prefetch_l1(start.wrapping_add(first));
            return prefetch_l1(start.wrapping_add(last));
        }
        // The samples, and about where the bit and the lower bits are. Bitmaps have two or three bits
        // for each value.
        let bitmap = start.wrapping_add(SAMPLE_WORDS * WORD);
        prefetch_l1(start);
        prefetch_l1(bitmap.wrapping_add(i * 5 / 16));
        prefetch_l1(bitmap.wrapping_add(BLOCK * 5 / 16 + byte));
    }
}

// Whole columns.

impl Ints {
    /// Packs values. Those of nulls can be read back as anything.
    pub fn compress<T: Packable>(values: &[T], validity: Option<&Bitmap>) -> Self {
        let sample = |i: usize| {
            let is_valid = validity.is_none_or(|validity| validity.get_bit(i));
            is_valid.then(|| values[i])
        };
        Self::compress_numbers(values, validity, Numbers::find(sample, values.len()))
    }

    /// As [`compress`](Self::compress), for values that are no multiples of a number.
    pub fn compress_plain<T: Packable>(values: &[T]) -> Self {
        Self::compress_numbers(values, None, Numbers::Multiples(Factor::ONE))
    }

    fn compress_numbers<T: Packable>(
        values: &[T],
        validity: Option<&Bitmap>,
        numbers: Numbers,
    ) -> Self {
        let mut out = Self::new(values.len(), numbers);
        let mut buffer = [0u64; BLOCK];
        let mut filled = [T::default(); BLOCK];
        for (i, mut block) in values.chunks(BLOCK).enumerate() {
            if let Some(validity) = validity
                && fill_nulls(block, validity, i * BLOCK, &mut filled)
            {
                block = &filled[..block.len()];
            }
            let numbers = &mut buffer[..block.len()];
            let (meaning, patches) = out.numbers.encode(block, numbers);
            out.push(numbers, meaning, patches, block);
        }
        out.finish()
    }

    /// Divides the values.
    pub fn split<T: Packable>(&self, split: Split) -> Vec<Self> {
        let values = self.decompress::<T>(0..self.len);
        let mut of_part = Vec::new();
        let parts = split.parts().map(|rows| {
            of_part.clear();
            of_part.extend(rows.iter().map(|row| values[*row as usize]));
            Self::compress_numbers(&of_part, None, self.numbers.clone())
        });
        parts.collect()
    }

    pub fn decompress<T: Packable>(&self, rows: Range<usize>) -> Vec<T> {
        let mut out = Vec::with_capacity(rows.len() + UNPACKED);
        self.extend(rows, &mut out);
        out
    }

    /// Adds the values of some rows to `out`.
    pub fn extend<T: Packable>(&self, rows: Range<usize>, out: &mut Vec<T>) {
        out.reserve(rows.len() + UNPACKED);
        self.for_each_block::<T>(rows, |values| {
            // SAFETY: there is room for all of them, and for more that are written.
            unsafe {
                let len = out.len();
                let to = out.as_mut_ptr().add(len);
                match values {
                    BlockValues::Whole(i, len) if T::BITS == 32 && self.has_halves(i) => {
                        self.unpack_halves::<T>(i, to.cast());
                        out.set_len(out.len() + len);
                    },
                    BlockValues::Whole(i, len) if T::BITS == 64 => {
                        self.unpack_block::<T>(i, to.cast());
                        out.set_len(out.len() + len);
                    },
                    values => values.read::<T>(self, |values| {
                        for (i, value) in values.iter().enumerate() {
                            to.add(i).write(T::from_word(*value));
                        }
                        out.set_len(len + values.len());
                    }),
                }
            }
        });
    }

    /// Calls `f` with the values, block by block.
    pub fn for_each<T: Packable>(&self, rows: Range<usize>, mut f: impl FnMut(&[u64])) {
        // SAFETY of the type: see the callers.
        self.for_each_block::<T>(rows, |values| values.read::<T>(self, &mut f));
    }

    /// Calls `f` with numbers of 32 bits, block by block.
    pub fn for_each_number(&self, rows: Range<usize>, mut f: impl FnMut(&[u32])) {
        let mut buffer = MaybeUninit::<[u32; BLOCK + 8]>::uninit();
        let buffer = buffer.as_mut_ptr().cast::<u32>();
        self.for_each_block::<u32>(rows, |values| match values {
            // SAFETY: there is room for a block, and this writes its values.
            BlockValues::Whole(i, len) if self.has_halves(i) => unsafe {
                self.unpack_halves::<u32>(i, buffer);
                f(std::slice::from_raw_parts(buffer, len));
            },
            values => values.read::<u32>(self, |values| {
                let values = values.iter().enumerate();
                let len = values.len();
                // SAFETY: as above.
                unsafe {
                    values.for_each(|(i, value)| buffer.add(i).write(*value as u32));
                    f(std::slice::from_raw_parts(buffer, len));
                }
            }),
        });
    }

    #[inline(always)]
    fn for_each_block<T: Packable>(&self, rows: Range<usize>, mut f: impl FnMut(BlockValues)) {
        assert!(rows.start <= rows.end && rows.end <= self.len);
        if rows.is_empty() {
            return;
        }
        for i in rows.start / BLOCK..rows.end.div_ceil(BLOCK) {
            let first = i * BLOCK;
            let len = (self.len - first).min(BLOCK);
            let part = rows.start.saturating_sub(first)..(rows.end - first).min(len);
            f(match part.len() == len {
                true => BlockValues::Whole(i, len),
                false => BlockValues::Part(i, part),
            });
        }
    }
}

/// Blocks are unpacked so many values at a time.
pub const UNPACKED: usize = 8;

/// Some of the values of a block.
enum BlockValues {
    Whole(usize, usize),
    Part(usize, Range<usize>),
}

impl BlockValues {
    #[inline(always)]
    fn read<T: Packable>(self, ints: &Ints, f: impl FnOnce(&[u64])) {
        /// It is faster to read fewer values one by one.
        const MIN_VALUES: usize = 16;

        let mut buffer = MaybeUninit::<Buffer>::uninit();
        let buffer = buffer.as_mut_ptr().cast::<u64>();
        let (block, part) = match self {
            Self::Whole(block, len) => (block, 0..len),
            Self::Part(block, part) => (block, part),
        };
        // SAFETY: the block exists and there is room for it. The values that are used were written.
        unsafe {
            if part.len() < MIN_VALUES {
                for (to, i) in part.clone().enumerate() {
                    buffer
                        .add(to)
                        .write(ints.get_unchecked::<T>(block * BLOCK + i));
                }
                return f(std::slice::from_raw_parts(buffer, part.len()));
            }
            let len = part.len();
            let first = ints.unpack_part::<T>(block, part, buffer);
            f(std::slice::from_raw_parts(buffer.add(first), len));
        }
    }
}

/// Copies a block with the value before it in place of every null, or the first value. Does nothing
/// and returns `false` if there are no nulls.
fn fill_nulls<T: Packable>(
    values: &[T],
    validity: &Bitmap,
    start: usize,
    out: &mut [T; BLOCK],
) -> bool {
    let bits = BitMask::from_bitmap(validity).sliced(start, values.len());
    // Bits after the last value are zero.
    let word = |i| bits.get_u32(i) as u64 | (bits.get_u32(i + 32) as u64) << 32;
    let words = || (0..values.len().div_ceil(64)).map(|i| word(64 * i));
    let num_valid: u32 = words().map(|word| word.count_ones()).sum();
    if num_valid as usize == values.len() {
        return false;
    }
    let out = &mut out[..values.len()];
    if num_valid == 0 {
        out.fill(T::default());
        return true;
    }
    out.copy_from_slice(values);
    let first = words().enumerate().find(|(_, word)| *word != 0).unwrap();
    let first = 64 * first.0 + first.1.trailing_zeros() as usize;
    out[..first].fill(values[first]);
    let len = values.len();
    for_each_one(words().map(|word| !word), |i| {
        if i >= first && i < len {
            out[i] = out[i - 1];
        }
    });
    true
}
