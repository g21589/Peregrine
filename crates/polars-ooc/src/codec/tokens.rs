//! Text as tokens of up to 16 bytes, which are parts that occur often.
//!
//! They are found by joining pairs of tokens that follow each other often, from single bytes on. Each
//! is stored as its number, which takes at most [`MAX_CODE_BITS`] bits. To read a value, whole tokens
//! of 16 bytes are copied, each to the place where the one before it ends.

use std::ops::Range;

use polars_utils::hashing::folded_multiply;

use super::ints::bits_of;
use super::simd::always;

/// The bytes of the longest token. So many are read and written at once.
pub const MAX_TOKEN: usize = 16;
const MAX_CODE_BITS: usize = 12;
/// As a code can be a byte.
const MIN_CODE_BITS: usize = 8;
const MAX_TOKENS: usize = 1 << MAX_CODE_BITS;
/// While tokens are searched, there can be more.
const MAX_FOUND: usize = 1 << 14;
/// The code before one of a byte that is no token.
const ESCAPE: u16 = 0;
/// The codes that are read at once.
const CODES: usize = 4;

/// No token.
const NONE: u16 = u16::MAX;

/// Tokens by their number, and some that are empty after these: one for every code there can be.
pub struct Tokens {
    bytes: Vec<u128>,
    lens: Vec<u8>,
    num_bits: u8,
    /// The lowest bit of each of the codes that are read at once.
    ones: u64,
}

impl Tokens {
    /// Copies the tokens with the codes from one number on up to another. Returns their length.
    ///
    /// # Safety
    /// The codes have to be from an encoder with these tokens, and followed by eight bytes. `out`
    /// needs room for [`MAX_TOKEN`] bytes for each code, and as many after them.
    #[inline(always)]
    pub unsafe fn decode(&self, codes: *const u8, start: usize, end: usize, out: *mut u8) -> usize {
        let num_bits = self.num_bits as usize;
        let mask = (1 << num_bits) - 1;
        let mut to = out;
        let (mut bit, end) = (start * num_bits, end * num_bits);
        unsafe {
            while bit < end {
                // At least four codes are in the word.
                let word = codes.add(bit / 8).cast::<u64>().read_unaligned();
                let word = u64::from_le(word) >> (bit % 8);
                let four: [usize; CODES] =
                    std::array::from_fn(|i| (word >> (i * num_bits) & mask) as usize);
                // Only if one of them is zero, subtracting one from each sets a highest bit that was
                // not set.
                const { assert!(ESCAPE == 0) };
                let has_escape =
                    word.wrapping_sub(self.ones) & !word & self.ones << (num_bits - 1) != 0;
                if has_escape {
                    let (code, next) = (four[0], four[1]);
                    if code == ESCAPE as usize {
                        // The next code is a byte.
                        to.write(next as u8);
                        to = to.add(1);
                        bit += 2 * num_bits;
                    } else {
                        to = self.copy(code, to);
                        bit += num_bits;
                    }
                    continue;
                }
                if end - bit >= 2 * CODES * num_bits {
                    for code in four {
                        to = self.copy(code, to);
                    }
                    bit += CODES * num_bits;
                    continue;
                }
                // Also copies tokens after the end, but the next ones are copied over these. Where
                // the end is differs all the time, so the processor would often guess it wrong.
                let mut next = to;
                for (i, code) in four.into_iter().enumerate() {
                    let after = self.copy(code, next);
                    next = if bit + i * num_bits < end {
                        after
                    } else {
                        next
                    };
                }
                to = next;
                bit += CODES * num_bits;
            }
            to.offset_from_unsigned(out)
        }
    }

    /// Copies a token, and returns where the next one starts.
    ///
    /// # Safety
    /// As for [`decode`](Self::decode).
    #[inline(always)]
    unsafe fn copy(&self, code: usize, to: *mut u8) -> *mut u8 {
        unsafe {
            to.cast::<u128>()
                .write_unaligned(*self.bytes.get_unchecked(code));
            to.add(*self.lens.get_unchecked(code) as usize)
        }
    }

    pub fn num_bits(&self) -> usize {
        self.num_bits as usize
    }

    pub fn size(&self) -> usize {
        size_of_val(&*self.bytes) + self.lens.len()
    }
}

/// Finds the longest token that text starts with.
struct Finder {
    bytes: Vec<u128>,
    lens: Vec<u8>,
    singles: [u16; 256],
    /// Numbers of tokens of two bytes or more, from the place of their hash on. At least half are free.
    slots: Vec<u16>,
    /// The lengths of tokens with two or three bytes by the first two of them, and with more by the
    /// hash of the first four. Bit `n` is for a length of `n`.
    short_lens: Vec<u8>,
    long_lens: Vec<u32>,
}

/// Of hashes of the first bytes.
const GROUP_BITS: u32 = 13;

/// The lowest bytes of a word.
#[inline(always)]
fn first_bytes(word: u128, len: usize) -> u128 {
    debug_assert!(len > 0 && len <= MAX_TOKEN);
    word & u128::MAX >> (8 * (MAX_TOKEN - len))
}

#[inline(always)]
fn hash(token: u128, len: usize) -> usize {
    let (low, high) = (token as u64, (token >> 64) as u64);
    let high = high.wrapping_add(len as u64) ^ 0xC2B2_AE3D_27D4_EB4F;
    folded_multiply(low ^ 0x9E37_79B9_7F4A_7C15, high) as usize
}

#[inline(always)]
fn middle_hash(word: u64) -> usize {
    ((word as u32).wrapping_mul(0x9E37_79B1) >> (32 - GROUP_BITS)) as usize
}

/// Of the first eight bytes.
#[inline(always)]
fn long_hash(word: u64) -> usize {
    (word.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - GROUP_BITS)) as usize
}

const THREE_BITS: u32 = 12;

#[inline(always)]
fn three_hash(word: u64) -> usize {
    ((word as u32).wrapping_shl(8).wrapping_mul(0x9E37_79B1) >> (32 - THREE_BITS)) as usize
}

impl Finder {
    fn new(max_tokens: usize) -> Self {
        Self {
            bytes: Vec::new(),
            lens: Vec::new(),
            singles: [NONE; 256],
            slots: vec![NONE; 2 * max_tokens.next_power_of_two()],
            short_lens: vec![0; 1 << 16],
            long_lens: vec![0; 1 << GROUP_BITS],
        }
    }

    fn insert(&mut self, token: u128, len: usize) {
        let code = self.bytes.len() as u16;
        self.bytes.push(token);
        self.lens.push(len as u8);
        if len < 2 {
            if len == 1 {
                self.singles[token as u8 as usize] = code;
            }
            return;
        }
        match len < 4 {
            true => self.short_lens[token as u16 as usize] |= 1 << len,
            false => self.long_lens[middle_hash(token as u64)] |= 1 << len,
        }
        let mask = self.slots.len() - 1;
        let mut slot = hash(token, len) & mask;
        while self.slots[slot] != NONE {
            slot = (slot + 1) & mask;
        }
        self.slots[slot] = code;
    }

    /// The number of a token of two bytes or more.
    #[inline(always)]
    fn find(&self, token: u128, len: usize) -> u16 {
        let mask = self.slots.len() - 1;
        let mut slot = hash(token, len) & mask;
        loop {
            // SAFETY: the slots have positions of tokens, and their number is a power of two.
            let code = unsafe { *self.slots.get_unchecked(slot & mask) };
            if code == NONE {
                return NONE;
            }
            let is_equal = unsafe {
                *self.bytes.get_unchecked(code as usize) == token
                    && *self.lens.get_unchecked(code as usize) as usize == len
            };
            if is_equal {
                return code;
            }
            slot += 1;
        }
    }

    /// The number and the length of the longest token that `word` starts with, of which at most the
    /// first `len` bytes count. If not even the first byte is one, this is [`NONE`] and 1.
    #[inline(always)]
    fn longest(&self, word: u128, len: usize) -> (u16, usize) {
        let allowed = u32::MAX >> (31 - len.min(MAX_TOKEN));
        let mut lens = self.long_lens[middle_hash(word as u64)] & allowed;
        while lens != 0 {
            let len = 31 - lens.leading_zeros() as usize;
            let code = self.find(first_bytes(word, len), len);
            if code != NONE {
                return (code, len);
            }
            lens ^= 1 << len;
        }
        let mut lens = self.short_lens[word as u16 as usize] as u32 & allowed;
        while lens != 0 {
            let len = 31 - lens.leading_zeros() as usize;
            let code = self.find(first_bytes(word, len), len);
            if code != NONE {
                return (code, len);
            }
            lens ^= 1 << len;
        }
        (self.singles[word as u8 as usize], 1)
    }
}

/// Reads bytes of which there are at least 16.
#[inline(always)]
unsafe fn read(bytes: *const u8) -> u128 {
    u128::from_le(unsafe { bytes.cast::<u128>().read_unaligned() })
}

/// The byte after every value. It is in no token of several bytes, so none goes on after the end of a
/// value. Text in UTF-8 never has it.
const END: u8 = u8::MAX;

/// Values one after another, each with [`END`] after it, and so many of these after the last one that
/// a whole token can be read from everywhere.
#[derive(Default)]
struct Text {
    bytes: Vec<u8>,
    /// Where the values end that are not empty.
    ends: Vec<u32>,
    /// The numbers of the values that are empty.
    empty: Vec<u32>,
}

impl Text {
    fn clear(&mut self) {
        self.bytes.clear();
        self.ends.clear();
        self.empty.clear();
    }

    #[inline(always)]
    fn push(&mut self, value: &[u8]) {
        if value.is_empty() {
            self.empty.push((self.ends.len() + self.empty.len()) as u32);
            return;
        }
        self.bytes.extend_from_slice(value);
        self.ends.push(self.bytes.len() as u32);
        self.bytes.push(END);
    }

    fn finish(&mut self) {
        self.bytes.extend_from_slice(&[END; MAX_TOKEN]);
    }

    /// Adds `ends`, which are for the values that are not empty, to `all`, which has one for the end
    /// of the last value before these.
    fn add_ends(&self, mut ends: &[u32], all: &mut Vec<u32>) {
        let first = all.len();
        for empty in &self.empty {
            let (before, rest) = ends.split_at(first + *empty as usize - all.len());
            all.extend_from_slice(before);
            all.push(all[all.len() - 1]);
            ends = rest;
        }
        all.extend_from_slice(ends);
    }
}

/// Some values, which tell what tokens are best for others.
#[derive(Clone, Default)]
pub struct Sample {
    bytes: Vec<u8>,
    ends: Vec<u32>,
}

impl Sample {
    /// More bytes do not find better tokens.
    pub const MAX_BYTES: usize = 1 << 19;
    const MIN_BYTES: usize = 1 << 16;

    /// Takes enough of the values, which have so many bytes in all, to find tokens for them.
    pub fn new<'a>(value: impl Fn(usize) -> &'a [u8], num_values: usize, num_bytes: usize) -> Self {
        let sample_bytes = (num_bytes / 4).clamp(Self::MIN_BYTES, Self::MAX_BYTES);
        Self::with_bytes(value, num_values, num_bytes, sample_bytes)
    }

    /// Takes about `sample_bytes` of the bytes, from everywhere.
    pub fn with_bytes<'a>(
        value: impl Fn(usize) -> &'a [u8],
        num_values: usize,
        num_bytes: usize,
        sample_bytes: usize,
    ) -> Self {
        Self::of_parts(value, num_values, num_bytes, sample_bytes, 0)
    }

    /// Takes a few values that tell how well tokens fit. Most are not in the other samples, whose values
    /// fit better than others, as the tokens are from them.
    pub fn to_check<'a>(
        value: impl Fn(usize) -> &'a [u8],
        num_values: usize,
        num_bytes: usize,
    ) -> Self {
        const BYTES: usize = 1 << 15;
        Self::of_parts(value, num_values, num_bytes, BYTES, 1)
    }

    /// Takes the same number of bytes from each part of the values, from its first value on, or from
    /// that in the middle if `half` is one.
    fn of_parts<'a>(
        value: impl Fn(usize) -> &'a [u8],
        num_values: usize,
        num_bytes: usize,
        sample_bytes: usize,
        half: usize,
    ) -> Self {
        /// Less than this would be few values.
        const PART_BYTES: usize = 256;
        const PARTS: usize = 64;
        let num_parts = match num_bytes <= sample_bytes {
            true => 1,
            false => (sample_bytes / PART_BYTES).clamp(1, PARTS),
        };
        let mut out = Self::default();
        for i in 0..num_parts {
            // In no order, so that the first ones do not take all places.
            let i = i * 37 % num_parts;
            let start = num_values * (2 * i + half) / (2 * num_parts);
            let values = start..num_values * (i + 1) / num_parts;
            let end = out.bytes.len() + sample_bytes / num_parts;
            for i in values {
                let left = end.saturating_sub(out.bytes.len());
                if left == 0 {
                    break;
                }
                // The start of a long value is enough.
                let value = value(i);
                out.bytes.extend_from_slice(&value[..value.len().min(left)]);
                out.ends.push(out.bytes.len() as u32);
            }
        }
        out
    }

    /// The bytes of the values before this one.
    fn bytes_until(&self, i: usize) -> usize {
        i.checked_sub(1).map_or(0, |last| self.ends[last] as usize)
    }

    /// The same values in another order, as the last ones may not get new tokens.
    pub fn mixed(&self) -> Self {
        /// Has no factor in common with the number of values.
        const STEP: usize = 1_000_003;
        let mut out = Self::default();
        for i in 0..self.num_values() {
            out.bytes
                .extend_from_slice(self.value(i * STEP % self.num_values()));
            out.ends.push(out.bytes.len() as u32);
        }
        out
    }

    /// Leaves out every second value.
    pub fn halve(&mut self) {
        let mut out = Self::default();
        for i in (0..self.num_values()).step_by(2) {
            out.bytes.extend_from_slice(self.value(i));
            out.ends.push(out.bytes.len() as u32);
        }
        *self = out;
    }

    pub fn add(&mut self, other: &Self) {
        let len = self.bytes.len() as u32;
        self.bytes.extend_from_slice(&other.bytes);
        self.ends.extend(other.ends.iter().map(|end| len + end));
    }

    pub fn num_bytes(&self) -> usize {
        self.bytes.len()
    }

    pub fn num_values(&self) -> usize {
        self.ends.len()
    }

    pub fn value(&self, i: usize) -> &[u8] {
        let start = if i == 0 { 0 } else { self.ends[i - 1] };
        &self.bytes[start as usize..self.ends[i] as usize]
    }
}

/// How often a pair has to occur to be a token.
const MIN_PAIRS: u8 = 4;

/// Finds the longest token that text starts with, faster than [`Finder`].
///
/// Tokens that start with the same bytes follow each other, from the longest to the shortest. There
/// are at most [`LANES`] of them, which are compared with the text at once. Those of other groups
/// after them start with other bytes, so they are never found instead.
///
/// `ROOM` is that of the [`Tables`].
pub struct Encoder<const ROOM: usize = ENCODER_ROOM> {
    tables: Box<Tables<ROOM>>,
    /// By code. Not all codes have one.
    tokens: Vec<(u128, usize)>,
    num_bits: usize,
}

/// A code, from bit 16 on the length of its token, and in bit 24 whether it is [`ESCAPE`], so that
/// the byte follows.
type Found = u32;

const IS_ESCAPE: u32 = 24;

/// The places for the tokens of an encoder that is kept. Some after the last token are read too.
const ENCODER_ROOM: usize = MAX_TOKENS + 64;
/// The places while tokens are searched.
const SEARCH_ROOM: usize = MAX_FOUND + 64;

/// Has places for `ROOM` tokens. These are in one place, so that the processor needs one register for
/// all of them.
struct Tables<const ROOM: usize> {
    found: [Found; ROOM],
    /// The first four to eight bytes of tokens that have at least four, and which these are.
    lows: [u64; ROOM],
    low_masks: [u64; ROOM],
    /// The other bytes of tokens that have at least eight. For others something that no text has.
    highs: [u64; ROOM],
    high_masks: [u64; ROOM],
    /// The first code of the tokens of eight bytes or more by the hash of the first eight.
    long: [u16; 1 << GROUP_BITS],
    /// The first code of the tokens of four to seven bytes by the hash of the first four.
    middle: [u16; 1 << GROUP_BITS],
    /// The bytes of tokens of three bytes by their hash, and in the upper half what is found.
    threes: [u64; 1 << THREE_BITS],
    /// The codes of tokens of one or two bytes by the next two bytes, or [`ESCAPE`].
    shorts: [u16; 1 << 16],
}

/// The tokens that are compared at once.
const LANES: usize = 8;

/// The values that are encoded at the same time.
///
/// Where a token starts is known when the one before it is found, which takes many steps one after
/// the other. In that time the processor can do as much for other values.
const STREAMS: usize = 4;
/// The bytes of values that each of these gets at a time.
const STREAM_BYTES: usize = 1 << 12;

/// One of the [`STREAMS`].
#[derive(Clone, Copy, Default)]
struct Stream {
    /// The next byte.
    at: usize,
    /// The value that it is from, and the one after the last one.
    value: usize,
    end: usize,
    /// Where the first code is written, and the next one.
    first: usize,
    out: usize,
}

/// Counts pairs, or about so, as others can have the same hash.
struct Pairs(Vec<(u32, u8)>);

impl Pairs {
    #[inline(always)]
    fn add(&mut self, first: u16, second: u16) -> u8 {
        let key = (first as u32) << 16 | second as u32;
        let slot = key.wrapping_mul(0x9E37_79B1) >> (32 - 15);
        let slot = &mut self.0[slot as usize];
        if slot.0 != key {
            *slot = (key, 0);
        }
        slot.1 += 1;
        slot.1
    }
}

impl Encoder {
    /// The encoder with these tokens, which are from another one. The codes are the same.
    pub fn of_tokens(tokens: &Tokens) -> Self {
        let tokens = tokens.bytes.iter().zip(&tokens.lens);
        let tokens = tokens.filter(|(_, len)| **len > 0);
        Self::new(
            tokens.map(|(token, len)| (*token, *len as usize)).collect(),
            MAX_TOKENS,
        )
    }

    /// Finds tokens for values like these, which are some of values with so many bytes.
    pub fn find(sample: &Sample, num_bytes: usize) -> Self {
        let mut text = Text::default();
        (0..sample.num_values()).for_each(|i| text.push(sample.value(i)));
        text.finish();

        let mut finder = Finder::new(MAX_FOUND);
        // Their codes are the bytes.
        for byte in 0..=u8::MAX {
            finder.insert(byte as u128, 1);
        }
        let mut pairs = Pairs(vec![(0, 0); 1 << 15]);
        let mut at = 0;
        'search: for end in &text.ends {
            let end = *end as usize;
            let mut before = (NONE, 0);
            while at < end {
                // SAFETY: there are 16 bytes after the last value.
                let word = unsafe { read(text.bytes.as_ptr().add(at)) };
                let (code, len) = finder.longest(word, end - at);
                let mut this = (code, len);
                let joined = before.1 + len;
                let has_end = code == END as u16 || before.0 == END as u16;
                if before.1 > 0
                    && !has_end
                    && joined <= MAX_TOKEN
                    && pairs.add(before.0, code) >= MIN_PAIRS
                {
                    let word = unsafe { read(text.bytes.as_ptr().add(at - before.1)) };
                    let token = first_bytes(word, joined);
                    let known = finder.find(token, joined);
                    this = (known, joined);
                    if known == NONE {
                        this.0 = finder.bytes.len() as u16;
                        finder.insert(token, joined);
                        if finder.bytes.len() == MAX_FOUND {
                            break 'search;
                        }
                    }
                }
                before = this;
                at += len;
            }
            at = end + 1;
        }

        // Most of these are used less often than it seemed, as longer ones were found later. Keeps
        // those that save the most, and looks which these are again without the others.
        let found = finder
            .bytes
            .iter()
            .zip(&finder.lens)
            .map(|(token, len)| (*token, *len as usize));
        let all = Encoder::<SEARCH_ROOM>::new(found.collect(), MAX_FOUND + 1);
        let values = 0..sample.num_values();
        let some = all.best_tokens(sample, values.clone()).0;
        let some = Encoder::<SEARCH_ROOM>::new(some, MAX_TOKENS + MAX_TOKENS / 4);
        let (tokens, _) = some.best_tokens(sample, values.clone());
        // With half as many tokens, codes take a bit less, and so do the tokens. Some of the values show
        // which is best. There can be more values later, so the tokens are for about this many bytes.
        let values = 0..values.end.div_ceil(4);
        let num_tried = sample.bytes_until(values.end).max(1);
        let tokens_per_tried = num_tried as f64 / (4 * num_bytes.max(num_tried)) as f64;
        let size_of = |this: &Self, size_of_codes: usize| {
            let size = (1 << this.num_bits) * (size_of::<u128>() + size_of::<u8>()) * 8;
            size_of_codes + (size as f64 * tokens_per_tried) as usize
        };
        let mut best = Self::new(tokens, MAX_TOKENS);
        let (mut tokens, size) = best.best_tokens(sample, values.clone());
        let mut best_size = size_of(&best, size);
        for num_bits in (MIN_CODE_BITS..best.num_bits).rev() {
            let fewer = Self::new(tokens, 1 << num_bits);
            let size;
            (tokens, size) = fewer.best_tokens(sample, values.clone());
            let size = size_of(&fewer, size);
            if size < best_size {
                (best, best_size) = (fewer, size);
            }
        }
        best
    }
}

impl<const ROOM: usize> Encoder<ROOM> {
    /// Of the first tokens, as many as can be used.
    fn new(tokens: Vec<(u128, usize)>, max_tokens: usize) -> Self {
        // Without a token that fits, a place is read that is not used.
        assert!(max_tokens + u32::BITS as usize <= ROOM);
        // In the order of their codes.
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
        enum Class {
            Escape,
            Middle(usize),
            Three(usize),
            Short,
            /// Tokens of four to seven bytes are compared with [`LANES`] ones, of which none can be a
            /// long one. These are added if there are too few between them.
            Unused,
            Long(usize),
        }
        let class = |token: u128, len: usize| match len {
            1 | 2 => Class::Short,
            3 => Class::Three(three_hash(token as u64)),
            4..8 => Class::Middle(middle_hash(token as u64)),
            _ => Class::Long(long_hash(token as u64)),
        };
        let mut nums = [(); 3].map(|_| vec![0u8; 1 << GROUP_BITS]);
        let has_place = |(token, len): &(u128, usize)| {
            let (num, max) = match class(*token, *len) {
                Class::Three(key) => (&mut nums[0][key], 1),
                Class::Middle(key) => (&mut nums[1][key], LANES as u8),
                Class::Long(key) => (&mut nums[2][key], LANES as u8),
                _ => return true,
            };
            *num = (*num + 1).min(max + 1);
            *num <= max
        };
        let tokens = tokens.into_iter().filter(has_place);
        let mut all = vec![(Class::Escape, 0, 0)];
        all.extend(
            tokens
                .take(max_tokens - 1)
                .map(|(token, len)| (class(token, len), len, token)),
        );
        let num_short = all
            .iter()
            .filter(|(_, len, _)| (1..4).contains(len))
            .count();
        let num_unused = LANES.saturating_sub(num_short);
        all.truncate(max_tokens - num_unused);
        all.extend(std::iter::repeat_n((Class::Unused, 0, 0), num_unused));
        all.sort_unstable_by_key(|(class, len, token)| (*class, std::cmp::Reverse(*len), *token));

        // SAFETY: zeros are valid for it.
        let mut tables = unsafe { Box::<Tables<ROOM>>::new_zeroed().assume_init() };
        // No tokens have a byte of these only.
        tables.threes.fill(u32::MAX as u64);
        for i in 0..all.len() + LANES {
            // Nothing is equal to these.
            (tables.lows[i], tables.low_masks[i]) = (1, 0);
            (tables.highs[i], tables.high_masks[i]) = (1, 0);
        }
        // From the last one on, so that the first one of each group is kept. Pairs are before bytes.
        for (code, (class, len, token)) in all.iter().enumerate().rev() {
            let found = code as Found | (*len as Found) << 16;
            tables.found[code] = found;
            let mask = first_bytes(u128::MAX, (*len).max(1));
            match class {
                Class::Escape => tables.found[code] = code as Found | 1 << 16 | 1 << IS_ESCAPE,
                Class::Unused => {},
                Class::Short if *len == 1 => {
                    let others = tables.shorts[*token as usize..].iter_mut().step_by(256);
                    others.for_each(|short| *short = code as u16);
                },
                Class::Short => tables.shorts[*token as usize] = code as u16,
                Class::Three(key) => tables.threes[*key] = *token as u64 | (found as u64) << 32,
                Class::Middle(key) => {
                    tables.middle[*key] = code as u16;
                    tables.lows[code] = *token as u64;
                    tables.low_masks[code] = mask as u64;
                },
                Class::Long(key) => {
                    tables.long[*key] = code as u16;
                    tables.lows[code] = *token as u64;
                    tables.highs[code] = (*token >> 64) as u64;
                    tables.high_masks[code] = (mask >> 64) as u64;
                },
            }
        }
        Self {
            tables,
            num_bits: bits_of(all.len() as u64 - 1).max(MIN_CODE_BITS),
            tokens: all.iter().map(|(_, len, token)| (*token, *len)).collect(),
        }
    }

    /// The longest token that text starts with, of which these are the next bytes.
    ///
    /// Which one that is differs all the time. So this has no branches, of which the processor would
    /// guess many wrong.
    #[inline(always)]
    fn longest(&self, low: u64, high: u64) -> Found {
        let tables = &*self.tables;
        // SAFETY: the tables have a place for every hash, and the codes in them have a place that
        // is followed by others.
        unsafe {
            let long = *tables.long.get_unchecked(long_hash(low)) as usize;
            let middle = *tables.middle.get_unchecked(middle_hash(low)) as usize;
            // One bit for each token of a group that fits.
            let (fits_long, fits_middle);
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            {
                use std::arch::x86_64::*;
                let low = _mm256_set1_epi64x(low as i64);
                let high = _mm256_set1_epi64x(high as i64);
                let load = |values: &[u64; ROOM], i: usize| {
                    _mm256_loadu_si256(values.as_ptr().add(i).cast())
                };
                let is_equal = |values: &[u64; ROOM], masks: &[u64; ROOM], word, i: usize| {
                    _mm256_cmpeq_epi64(_mm256_and_si256(load(masks, i), word), load(values, i))
                };
                let bits = |first: __m256i, second: __m256i| {
                    // The order is 0, 1, 4, 5, 2, 3, 6, 7 before.
                    let all = _mm256_packs_epi32(first, second);
                    let all = _mm256_permute4x64_epi64::<0b11_01_10_00>(all);
                    _mm256_movemask_ps(_mm256_castsi256_ps(all)) as u32
                };
                let is_long = |i: usize| {
                    let is_low = _mm256_cmpeq_epi64(load(&tables.lows, i), low);
                    _mm256_and_si256(is_low, is_equal(&tables.highs, &tables.high_masks, high, i))
                };
                let is_middle = |i: usize| is_equal(&tables.lows, &tables.low_masks, low, i);
                fits_long = bits(is_long(long), is_long(long + 4));
                fits_middle = bits(is_middle(middle), is_middle(middle + 4));
            }
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
            {
                let bits = |fits: [bool; LANES]| {
                    (0..LANES).fold(0, |bits, i| bits | (fits[i] as u32) << i)
                };
                fits_long = bits(std::array::from_fn(|i| {
                    let i = long + i;
                    (tables.lows[i] == low) & (high & tables.high_masks[i] == tables.highs[i])
                }));
                fits_middle = bits(std::array::from_fn(|i| {
                    let i = middle + i;
                    low & tables.low_masks[i] == tables.lows[i]
                }));
            }
            let first_of = |group: usize, fits: u32| {
                always(
                    *tables
                        .found
                        .get_unchecked(group + fits.trailing_zeros() as usize),
                )
            };
            let three = *tables.threes.get_unchecked(three_hash(low));
            let is_three = three as u32 == low as u32 & 0xFF_FFFF;
            use std::hint::select_unpredictable as select;
            let short = tables.shorts[low as u16 as usize] as usize;
            let found = *tables.found.get_unchecked(short);
            let found = select(is_three, (three >> 32) as Found, found);
            let found = select(fits_middle != 0, first_of(middle, fits_middle), found);
            select(fits_long != 0, first_of(long, fits_long), found)
        }
    }

    /// Writes the code of the next token of a stream.
    ///
    /// # Safety
    /// There must be one, and room for two codes.
    #[inline(always)]
    unsafe fn step(&self, text: &Text, codes: *mut u16, ends: *mut u32, stream: &mut Stream) {
        unsafe {
            let bytes = text.bytes.as_ptr().add(stream.at).cast::<u64>();
            let low = u64::from_le(bytes.read_unaligned());
            let found = self.longest(low, u64::from_le(bytes.add(1).read_unaligned()));
            codes.add(stream.out).write(found as u16);
            codes.add(stream.out + 1).write(low as u8 as u16);
            stream.out += 1 + (found >> IS_ESCAPE) as usize;
            ends.add(stream.value)
                .write((stream.out - stream.first) as u32);
            stream.at += (found >> 16) as u8 as usize;
            let is_end = stream.at == *text.ends.get_unchecked(stream.value) as usize;
            stream.at += is_end as usize;
            stream.value += is_end as usize;
        }
    }

    /// Calls `f` with the codes of some values at a time, one after another. Returns how many codes
    /// there are before each of the values and in all.
    fn for_each_codes<'a>(
        &self,
        value: impl Fn(usize) -> &'a [u8],
        values: Range<usize>,
        mut f: impl FnMut(&[u16]),
    ) -> Vec<u32> {
        let mut all_ends = Vec::with_capacity(values.len() + 1);
        all_ends.push(0);
        let mut values = values;
        let mut text = Text::default();
        let mut codes: Vec<u16> = Vec::new();
        let mut ends: Vec<u32> = Vec::new();
        while !values.is_empty() {
            text.clear();
            let mut room = 0;
            let mut streams = [Stream::default(); STREAMS];
            for stream in &mut streams {
                let (at, first) = (text.bytes.len(), text.ends.len());
                while !values.is_empty() && text.bytes.len() < at + STREAM_BYTES {
                    text.push(value(values.next().unwrap()));
                }
                *stream = Stream {
                    at,
                    value: first,
                    end: text.ends.len(),
                    first: room,
                    out: room,
                };
                // A byte can take two codes, and one is always written after the last one.
                room += 2 * (text.bytes.len() - at) + 1;
            }
            text.finish();
            codes.clear();
            codes.reserve(room);
            ends.resize(text.ends.len(), 0);
            let firsts = streams.map(|stream| stream.value);
            // SAFETY: there is room for the codes and the ends of all streams, and each of them stops
            // after its last value. All codes up to the last one are written.
            unsafe {
                let (codes, ends) = (codes.as_mut_ptr(), ends.as_mut_ptr());
                while streams.iter().all(|stream| stream.value < stream.end) {
                    for stream in &mut streams {
                        self.step(&text, codes, ends, stream);
                    }
                }
                for stream in &mut streams {
                    while stream.value < stream.end {
                        self.step(&text, codes, ends, stream);
                    }
                }
                let mut total = all_ends[all_ends.len() - 1];
                for (stream, first) in streams.iter().zip(firsts) {
                    let num_codes = stream.out - stream.first;
                    f(std::slice::from_raw_parts(
                        codes.add(stream.first),
                        num_codes,
                    ));
                    for value in first..stream.end {
                        *ends.add(value) += total;
                    }
                    total += num_codes as u32;
                }
            }
            text.add_ends(&ends, &mut all_ends);
        }
        all_ends
    }

    /// The tokens that are used in some values, from that which saves the most on, and the size of
    /// these values in bits.
    fn best_tokens(&self, sample: &Sample, values: Range<usize>) -> (Vec<(u128, usize)>, usize) {
        let mut counts = vec![0u32; self.tokens.len()];
        let mut num_codes = 0;
        self.for_each_codes(
            |i| sample.value(i),
            values,
            |codes| {
                num_codes += codes.len();
                let mut codes = codes.iter();
                while let Some(code) = codes.next() {
                    counts[*code as usize] += 1;
                    if *code == ESCAPE {
                        codes.next();
                    }
                }
            },
        );
        let used = self.tokens.iter().zip(counts).filter(|((_, len), count)| {
            // Others save less than they take.
            *len > 0 && *count >= if *len == 1 { 1 } else { 3 }
        });
        let mut used: Vec<_> = used
            .map(|(token, count)| (count as usize * token.1, *token))
            .collect();
        used.sort_unstable_by_key(|(saved, token)| (std::cmp::Reverse(*saved), *token));
        (
            used.into_iter().map(|(_, token)| token).collect(),
            num_codes * self.num_bits,
        )
    }

    pub fn tokens(&self) -> Tokens {
        let unused = (1 << self.num_bits) - self.tokens.len();
        let tokens = self.tokens.iter().copied();
        let tokens = tokens.chain(std::iter::repeat_n((0, 0), unused));
        let (bytes, lens) = tokens.map(|(token, len)| (token, len as u8)).unzip();
        Tokens {
            bytes,
            lens,
            num_bits: self.num_bits as u8,
            ones: (0..CODES).map(|i| 1 << (i * self.num_bits)).sum(),
        }
    }

    /// The codes of all values one after another, which are packed, and how many there are before
    /// each of the values and in all.
    pub fn encode<'a>(
        &self,
        value: impl Fn(usize) -> &'a [u8],
        num_values: usize,
    ) -> (Vec<u32>, Vec<u8>) {
        let num_bits = self.num_bits;
        let mut out: Vec<u8> = Vec::new();
        // Codes that are not written yet, fewer than eight.
        let mut pending: Vec<u16> = Vec::new();
        let starts = self.for_each_codes(value, 0..num_values, |mut codes| {
            out.reserve((pending.len() + codes.len()) / 8 * num_bits + PACKED);
            if !pending.is_empty() {
                let missing = (8 - pending.len()).min(codes.len());
                pending.extend_from_slice(&codes[..missing]);
                codes = &codes[missing..];
                if pending.len() < 8 {
                    return;
                }
                pack_codes(&pending, num_bits, &mut out);
                pending.clear();
            }
            let (eights, rest) = codes.split_at(codes.len() & !7);
            pack_codes(eights, num_bits, &mut out);
            pending.extend_from_slice(rest);
        });
        if !pending.is_empty() {
            pending.resize(8, 0);
            out.reserve(num_bits + PACKED);
            pack_codes(&pending, num_bits, &mut out);
        }
        // Codes are read from whole words.
        out.extend_from_slice(&[0; size_of::<u64>()]);
        out.shrink_to_fit();
        (starts, out)
    }
}

/// The bytes that are written at once for eight codes, of which fewer may be used.
const PACKED: usize = 16;

/// Packs codes, eight at a time. There has to be room for them and [`PACKED`] bytes.
fn pack_codes(codes: &[u16], num_bits: usize, out: &mut Vec<u8>) {
    debug_assert!(num_bits <= 16 && codes.len().is_multiple_of(8));
    debug_assert!(out.capacity() - out.len() >= codes.len() / 8 * num_bits + PACKED);
    for codes in codes.as_chunks::<8>().0 {
        let four = |i: usize| {
            let code = |i: usize| (codes[i] as u64) << (i % 4 * num_bits);
            code(i) | code(i + 1) | code(i + 2) | code(i + 3)
        };
        let eight = four(0) as u128 | (four(4) as u128) << (4 * num_bits);
        // SAFETY: there is room.
        unsafe {
            let len = out.len();
            out.as_mut_ptr()
                .add(len)
                .cast::<u128>()
                .write_unaligned(eight.to_le());
            out.set_len(len + num_bits);
        }
    }
}
