//! Strings that are the same except for some digits, such as dates or padded numbers, as integers.
//!
//! The digits are read in lanes of up to four that follow each other. What a lane has is a number in
//! some range, such as 1 to 12, and the integer tells which of all combinations of these the value
//! has. So dates of ten years take twelve bits, and not the 27 of a number with eight digits.

use polars_arrow::array::{Array, BinaryViewArray, View};

use super::binary::prefetch_after;

/// The bytes that are read and written at once.
const WINDOW: usize = 16;
const DIGITS: usize = 4;
/// The bytes of the template that are copied for short values, which needs no call.
const COPIED: usize = 32;
/// Of each window.
const LANES: usize = WINDOW / DIGITS;
const MAX_LANES: usize = 2 * LANES;
/// The bytes of a view before those of the value.
const VIEW_OFFSET: usize = size_of::<u32>();
const NO_BYTE: u8 = 0x80;

type Bytes = [u8; WINDOW];

/// Sixteen bytes of a value, and the lanes that are in them.
#[derive(Clone, Copy, Default)]
struct Window {
    /// Where they are in the value, or in its view.
    start: usize,
    /// The bytes that all values have here, with the digit zero in the places of digits.
    common: Bytes,
    /// Which of these are not digits.
    is_common: Bytes,
    /// Which byte is each digit of its lanes, or [`NO_BYTE`].
    to_digits: Bytes,
    /// The other way around, for the lanes of both windows, as they can have bytes in common.
    from_digits: [Bytes; 2],
}

/// A range of the numbers that a lane has.
#[derive(Clone, Copy, Default)]
struct Range {
    min: u16,
    /// How many different numbers there are.
    len: u16,
    /// `1 / len` in units of `2^-64`, rounded down.
    inverse: u64,
}

#[derive(Clone)]
pub struct Template {
    /// One of the values, and zeros up to [`COPIED`] bytes.
    bytes: Box<[u8]>,
    len: usize,
    windows: [Window; 2],
    num_windows: usize,
    /// Whether all bytes of the values are in a window.
    is_covered: bool,
    num_lanes: usize,
    ranges: [Range; MAX_LANES],
}

/// A value, or its view if that has all of it.
#[derive(Clone, Copy)]
struct Source<'a> {
    view: &'a View,
    value: &'a [u8],
}

/// The smallest and the largest number of each lane. The lanes of a value are in `N` words.
fn min_max<const N: usize>(words: &[u64]) -> [(u16, u16); MAX_LANES] {
    /// So many words are compared at once, which the compiler does with one instruction.
    const WORDS: usize = 4;
    const ALL: usize = WORDS * LANES;
    let (mut min, mut max) = ([u16::MAX; ALL], [0; ALL]);
    let mut keep = |words: &[u64; WORDS]| {
        // SAFETY: these have the same size, and can have any bits.
        let lanes: [u16; ALL] = unsafe { std::mem::transmute(words.map(u64::to_le)) };
        for i in 0..ALL {
            let lane = u16::from_le(lanes[i]);
            min[i] = min[i].min(lane);
            max[i] = max[i].max(lane);
        }
    };
    let (fours, rest) = words.as_chunks();
    fours.iter().for_each(&mut keep);
    if !rest.is_empty() {
        // With the same value again.
        keep(&std::array::from_fn(|i| {
            *rest.get(i).unwrap_or(&rest[i % N])
        }));
    }
    std::array::from_fn(|i| {
        let all = (i..ALL).step_by(N * LANES);
        let min = all.clone().map(|i| min[i]).min();
        match min.zip(all.map(|i| max[i]).max()) {
            Some(found) if i < N * LANES => found,
            _ => (0, 0),
        }
    })
}

/// Reads all bytes of a value with 8 to 16 bytes, which are followed by zeros.
#[inline(always)]
fn read_short(value: &[u8]) -> Bytes {
    let first = u64::from_le_bytes(value[..8].try_into().unwrap()) as u128;
    let last = u64::from_le_bytes(value[value.len() - 8..].try_into().unwrap()) as u128;
    (first | last << (8 * (value.len() - 8))).to_le_bytes()
}

impl Window {
    /// The sixteen bytes of a value.
    #[inline(always)]
    fn read(&self, source: Source) -> Bytes {
        let len = source.view.length as usize;
        if len <= View::MAX_INLINE_SIZE as usize {
            source.view.as_u128().to_le_bytes()
        } else if len < WINDOW {
            read_short(source.value)
        } else {
            source.value[self.start..self.start + WINDOW]
                .try_into()
                .unwrap()
        }
    }

    /// The numbers that the lanes have, as `u16`, and whether the value fits.
    #[inline(always)]
    fn parse(&self, bytes: Bytes) -> (u64, bool) {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        // SAFETY: the instructions exist, and these arrays have sixteen bytes.
        unsafe {
            use std::arch::x86_64::*;
            let load = |bytes: &Bytes| _mm_loadu_si128(bytes.as_ptr().cast());
            // Zeros and the numbers of the digits if it fits.
            let bytes = _mm_xor_si128(load(&bytes), load(&self.common));
            let others = _mm_and_si128(bytes, load(&self.is_common));
            let digits = _mm_shuffle_epi8(bytes, load(&self.to_digits));
            let wrong = _mm_or_si128(others, _mm_subs_epu8(digits, _mm_set1_epi8(9)));
            let pairs = _mm_maddubs_epi16(digits, _mm_set1_epi16(0x010A));
            let fours = _mm_madd_epi16(pairs, _mm_set1_epi32(0x0001_0064));
            let fours = _mm_packus_epi32(fours, fours);
            return (
                _mm_cvtsi128_si64(fours) as u64,
                _mm_testz_si128(wrong, wrong) == 1,
            );
        }
        #[allow(unreachable_code)]
        {
            let mut fits = true;
            let mut digits = [0; WINDOW];
            let bytes: Bytes = std::array::from_fn(|i| bytes[i] ^ self.common[i]);
            for i in 0..WINDOW {
                fits &= bytes[i] & self.is_common[i] == 0;
                if self.to_digits[i] != NO_BYTE {
                    digits[i] = bytes[self.to_digits[i] as usize];
                    fits &= digits[i] <= 9;
                }
            }
            let lanes = digits.chunks(DIGITS).rev().fold(0, |lanes, digits| {
                lanes << 16 | digits.iter().fold(0, |n, digit| 10 * n + *digit as u64)
            });
            (lanes, fits)
        }
    }

    /// Its bytes of the value with these digits.
    #[inline(always)]
    fn format(&self, digits: &[Bytes]) -> Bytes {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        // SAFETY: as above.
        unsafe {
            use std::arch::x86_64::*;
            let load = |bytes: &Bytes| _mm_loadu_si128(bytes.as_ptr().cast());
            let mut bytes = load(&self.common);
            for (digits, from) in digits.iter().zip(&self.from_digits) {
                bytes = _mm_or_si128(bytes, _mm_shuffle_epi8(load(digits), load(from)));
            }
            return std::mem::transmute::<__m128i, Bytes>(bytes);
        }
        #[allow(unreachable_code)]
        {
            let mut bytes = self.common;
            for (digits, from) in digits.iter().zip(&self.from_digits) {
                for (byte, from) in bytes.iter_mut().zip(from) {
                    *byte |= if *from == NO_BYTE {
                        0
                    } else {
                        digits[*from as usize]
                    };
                }
            }
            bytes
        }
    }
}

/// The digits of the numbers of lanes, which are less than 10,000.
#[inline(always)]
fn digits(lanes: u64) -> Bytes {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: the instructions exist.
    unsafe {
        use std::arch::x86_64::*;
        let fours = _mm_cvtepu16_epi32(_mm_cvtsi64_si128(lanes as i64));
        // Divides by 100, then by 10. The first digit is in the lowest byte.
        let hundreds = _mm_srli_epi16::<3>(_mm_mulhi_epu16(fours, _mm_set1_epi16(5243)));
        let others = _mm_sub_epi16(fours, _mm_mullo_epi16(hundreds, _mm_set1_epi16(100)));
        let pairs = _mm_or_si128(hundreds, _mm_slli_epi32::<16>(others));
        let tens = _mm_mulhi_epu16(pairs, _mm_set1_epi16(6554));
        let ones = _mm_sub_epi16(pairs, _mm_mullo_epi16(tens, _mm_set1_epi16(10)));
        let digits = _mm_or_si128(tens, _mm_slli_epi16::<8>(ones));
        return std::mem::transmute::<__m128i, Bytes>(digits);
    }
    #[allow(unreachable_code)]
    std::array::from_fn(|i| {
        let lane = lanes >> (16 * (i / DIGITS)) & 0xFFFF;
        (lane / [1000, 100, 10, 1][i % DIGITS] % 10) as u8
    })
}

/// The number of the lanes in a word, from what the first ones of two lanes and the first two lanes are
/// multiplied by.
#[inline(always)]
fn join_lanes(lanes: u64, second: u64, fourth: u64) -> u64 {
    let lane = |word: u64, i: usize| word >> (16 * i) & 0xFFFF;
    let first = lane(lanes, 0) * lane(second, 0) + lane(lanes, 1);
    let last = lane(lanes, 2) * lane(second, 2) + lane(lanes, 3);
    first * fourth + last
}

impl Template {
    /// Finds which digits differ in some of the values, all of which have this length.
    fn find(values: &[Source]) -> Option<Vec<bool>> {
        let first = values.first()?.value;
        let mut is_digit = vec![false; first.len()];
        for source in values {
            for (i, (a, b)) in first.iter().zip(source.value).enumerate() {
                if a != b {
                    if !a.is_ascii_digit() || !b.is_ascii_digit() {
                        return None;
                    }
                    is_digit[i] = true;
                }
            }
        }
        Some(is_digit)
    }

    fn with_digits(value: &[u8], is_digit: &[bool]) -> Option<Self> {
        let is_inline = value.len() <= View::MAX_INLINE_SIZE as usize;
        // The lanes, which end where others start, or where there are no more digits.
        let mut lanes: Vec<std::ops::Range<usize>> = Vec::new();
        let mut i = 0;
        while i < value.len() {
            let len = is_digit[i..]
                .iter()
                .take_while(|is_digit| **is_digit)
                .count();
            let mut start = i;
            while start < i + len {
                let left = i + len - start;
                let num_digits = (left - 1) % DIGITS + 1;
                lanes.push(start..start + num_digits);
                start += num_digits;
            }
            i += len.max(1);
        }
        if lanes.is_empty() {
            return None;
        }
        // Views have all bytes of the value.
        let window = |start: usize| start..(start + WINDOW).min(value.len());
        let num_fitting = |lanes: &[std::ops::Range<usize>], place: &std::ops::Range<usize>| {
            let fits =
                |lane: &&std::ops::Range<usize>| place.start <= lane.start && lane.end <= place.end;
            lanes.iter().take_while(fits).count().min(LANES)
        };
        let last = value.len().saturating_sub(WINDOW);
        let at_first_of = |lanes: &[std::ops::Range<usize>]| {
            window(lanes.first().map_or(0, |lane| lane.start.min(last)))
        };
        let mut places = vec![at_first_of(&lanes)];
        let others = &lanes[num_fitting(&lanes, &places[0])..];
        if !others.is_empty() {
            places.push(at_first_of(others));
            if num_fitting(others, &places[1]) < others.len() {
                return None;
            }
        }
        let num_windows = places.len();
        let is_covered = value.len() <= WINDOW;
        let num_first = num_fitting(&lanes, &places[0]);
        if num_first < lanes.len() {
            // The lanes of the second window are numbered from there on.
            lanes.splice(num_first..num_first, vec![0..0; LANES - num_first]);
        }

        let offset = if is_inline { VIEW_OFFSET } else { 0 };
        let mut windows = [Window::default(); 2];
        for (n, (window, place)) in windows.iter_mut().zip(places).enumerate() {
            window.start = place.start;
            window.to_digits = [NO_BYTE; WINDOW];
            window.from_digits = [[NO_BYTE; WINDOW]; 2];
            for (i, at) in place.clone().enumerate() {
                window.common[offset + i] = if is_digit[at] { b'0' } else { value[at] };
                window.is_common[offset + i] = if is_digit[at] { 0 } else { u8::MAX };
            }
            if is_inline {
                let len = (value.len() as u32).to_le_bytes();
                window.common[..VIEW_OFFSET].copy_from_slice(&len);
            }
            // Also the length, and the zeros after the value.
            window.is_common[..offset].fill(u8::MAX);
            window.is_common[offset + place.len()..].fill(u8::MAX);
            for (i, lane) in lanes.iter().enumerate() {
                for at in lane.clone().filter(|at| place.contains(at)) {
                    let digit = (i % LANES + 1) * DIGITS - (lane.end - at);
                    let at = offset + at - place.start;
                    window.from_digits[i / LANES][at] = digit as u8;
                    if i / LANES == n {
                        window.to_digits[digit] = at as u8;
                    }
                }
            }
        }
        let mut bytes = value.to_vec();
        bytes.resize(value.len().max(COPIED), 0);
        Some(Self {
            bytes: bytes.into(),
            len: value.len(),
            windows,
            num_windows,
            is_covered,
            num_lanes: lanes.len(),
            ranges: [Range::default(); MAX_LANES],
        })
    }

    /// The template and the numbers of values, if all fit in one. Nulls get any number.
    pub fn compress(array: &BinaryViewArray) -> Option<(Self, Vec<u64>)> {
        const SAMPLES: usize = 64;
        let num_values = array.len();
        let source = |i: usize| {
            array.is_valid(i).then(|| Source {
                view: &array.views()[i],
                value: array.value(i),
            })
        };
        let step = num_values.div_ceil(SAMPLES).max(1);
        let first = (0..num_values).find_map(source)?;
        let mut samples = vec![first];
        samples.extend((0..num_values).step_by(step).filter_map(source));
        let len = first.value.len();
        if len == 0 || samples.iter().any(|source| source.value.len() != len) {
            return None;
        }
        let mut is_digit = Self::find(&samples)?;
        // The samples can have the same digits somewhere by chance.
        const MAX_TRIES: usize = 8;
        for _ in 0..MAX_TRIES {
            let this = Self::with_digits(first.value, &is_digit)?;
            let found = match this.num_windows {
                1 => this.parse_all::<1>(array),
                _ => this.parse_all::<2>(array),
            };
            match found {
                Ok(found) => return found,
                Err(i) => {
                    let other = source(i).unwrap();
                    if other.value.len() != len {
                        return None;
                    }
                    let more = Self::find(&[first, other])?;
                    let mut is_new = false;
                    for (is_digit, more) in is_digit.iter_mut().zip(more) {
                        is_new |= more && !*is_digit;
                        *is_digit |= more;
                    }
                    if !is_new {
                        return None;
                    }
                },
            }
        }
        None
    }

    /// For a template with `N` windows. Fails with the number of a value that does not fit.
    fn parse_all<const N: usize>(
        mut self,
        array: &BinaryViewArray,
    ) -> Result<Option<(Self, Vec<u64>)>, usize> {
        let mut words = self.parse_lanes::<N>(array)?;
        let mut num_all = 1u64;
        for (range, (min, max)) in self.ranges.iter_mut().zip(min_max::<N>(&words)) {
            let len = max - min + 1;
            *range = Range {
                min,
                len,
                inverse: u64::MAX / len as u64,
            };
            match num_all.checked_mul(len as u64) {
                Some(num) if num <= 1 << 63 => num_all = num,
                _ => return Ok(None),
            }
        }
        self.to_numbers::<N>(&mut words);
        Ok(Some((self, words)))
    }

    /// The lanes of each value, in `N` words. Those of nulls are the same as in another value.
    fn parse_lanes<const N: usize>(&self, array: &BinaryViewArray) -> Result<Vec<u64>, usize> {
        let validity = array.validity().filter(|v| v.unset_bits() > 0);
        let views = &**array.views();
        let len = self.len;
        let mut words: Vec<u64> = Vec::with_capacity(views.len() * N);
        // The values before the first that is no null get the same lanes as that.
        let mut num_nulls = 0;
        for (i, view) in views.iter().enumerate() {
            if validity.is_some_and(|validity| !validity.get_bit(i)) {
                match words.len().checked_sub(N) {
                    Some(last) => words.extend_from_within(last..),
                    None => num_nulls += 1,
                }
                continue;
            }
            if view.length as usize != len {
                return Err(i);
            }
            let value: &[u8] = if view.is_inline() {
                &[]
            } else {
                prefetch_after(array, i);
                // SAFETY: the view is from this array.
                unsafe { array.value_unchecked(i) }
            };
            let source = Source { view, value };
            let mut all_fit = self.is_covered || self.fits_around(value);
            let lanes: [u64; N] = std::array::from_fn(|n| {
                let window = &self.windows[n];
                let (lanes, fits) = window.parse(window.read(source));
                all_fit &= fits;
                lanes
            });
            if !all_fit {
                return Err(i);
            }
            for _ in 0..std::mem::take(&mut num_nulls) {
                words.extend_from_slice(&lanes);
            }
            words.extend_from_slice(&lanes);
        }
        Ok(words)
    }

    /// Replaces the lanes of each value, which are in `N` words, by its number.
    fn to_numbers<const N: usize>(&self, words: &mut Vec<u64>) {
        // The number is `(a * len_b + b) * len_c + c` and so on. Joins each two lanes, then each two of
        // these, and then the two words.
        let lanes = |word: usize, lane: fn(&Range) -> u16| -> [u16; LANES] {
            std::array::from_fn(|i| lane(&self.ranges[word * LANES + i]))
        };
        let word_of = |lanes: [u16; LANES]| {
            let lanes = lanes.iter().rev();
            lanes.fold(0, |word, lane| word << 16 | *lane as u64)
        };
        // Repeated, as four words are joined at once.
        let min: [u64; 4] = std::array::from_fn(|i| word_of(lanes(i % N, |range| range.min)));
        let lens: [[u16; LANES]; 4] = std::array::from_fn(|i| lanes(i % N, |range| range.len));
        let second = lens.map(|lens| word_of([lens[1], 1, lens[3], 1]));
        let fourth = lens.map(|lens| lens[2] as u64 * lens[3] as u64);
        let last_word = lens[N - 1].iter().map(|len| *len as u64).product::<u64>();

        let (fours, rest) = words.as_chunks_mut::<4>();
        for words in fours {
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            // SAFETY: the instructions exist, and the arrays have 32 bytes. The numbers of lanes are
            // less than 10,000, and those of two lanes than 10,000^2.
            unsafe {
                use std::arch::x86_64::*;
                let load = |words: &[u64; 4]| _mm256_loadu_si256(words.as_ptr().cast());
                let lanes = _mm256_sub_epi64(load(words), load(&min));
                let twos = _mm256_madd_epi16(lanes, load(&second));
                let first = _mm256_mul_epu32(twos, load(&fourth));
                let all = _mm256_add_epi64(first, _mm256_srli_epi64::<32>(twos));
                _mm256_storeu_si256(words.as_mut_ptr().cast(), all);
                continue;
            }
            #[allow(unreachable_code)]
            for (i, word) in words.iter_mut().enumerate() {
                *word = join_lanes(*word - min[i], second[i], fourth[i]);
            }
        }
        for (i, word) in rest.iter_mut().enumerate() {
            *word = join_lanes(*word - min[i], second[i], fourth[i]);
        }
        if N > 1 {
            for i in 0..words.len() / N {
                words[i] = words[N * i] * last_word + words[N * i + 1];
            }
            words.truncate(words.len() / N);
        }
    }

    /// Whether the bytes of a value that are not in a window are the common ones.
    #[inline(always)]
    fn fits_around(&self, value: &[u8]) -> bool {
        let first = self.windows[0].start;
        let (mut start, mut fits) = (0, true);
        if value.len() <= 2 * WINDOW && self.num_windows == 1 {
            // Compares the first and the last bytes, without those in the window.
            let load = |bytes: &[u8], at: usize| {
                u128::from_le_bytes(bytes[at..at + WINDOW].try_into().unwrap())
            };
            let last = value.len() - WINDOW;
            let before = load(value, 0) ^ load(&self.bytes, 0);
            let after = load(value, last) ^ load(&self.bytes, last);
            // As many low bits as there are bytes before the window.
            let is_before = if first < WINDOW {
                !(u128::MAX << (8 * first))
            } else {
                u128::MAX
            };
            let num_after = last - first;
            let is_after = if num_after < WINDOW {
                !(u128::MAX >> (8 * num_after))
            } else {
                u128::MAX
            };
            return before & is_before | after & is_after == 0;
        }
        for window in &self.windows[..self.num_windows] {
            if start < window.start {
                fits &= value[start..window.start] == self.bytes[start..window.start];
            }
            start = window.start + WINDOW;
        }
        fits && (start >= value.len() || value[start..] == self.bytes[start..value.len()])
    }

    pub fn len(&self) -> usize {
        self.len
    }

    /// About how many bits the number of a value can have.
    pub fn num_bits(&self) -> f64 {
        let ranges = self.ranges.iter();
        ranges.map(|range| (range.len as f64).log2()).sum()
    }

    /// Whether the values are stored in their views.
    pub fn is_inline(&self) -> bool {
        self.len <= View::MAX_INLINE_SIZE as usize
    }

    /// The digits of the lanes of `N` windows.
    #[inline(always)]
    fn digits<const N: usize>(&self, mut number: u64) -> [Bytes; N] {
        let mut lane = |i: usize| {
            let Range { min, len, inverse } = self.ranges[i];
            // This is at most one less than the quotient.
            let mut quotient = ((number as u128 * inverse as u128) >> 64) as u64;
            let mut rest = number - quotient * len as u64;
            if rest >= len as u64 {
                rest -= len as u64;
                quotient += 1;
            }
            number = quotient;
            rest + min as u64
        };
        let mut lanes = [0; N];
        for (n, lanes) in lanes.iter_mut().enumerate().rev() {
            for i in (n * LANES..self.num_lanes.min((n + 1) * LANES)).rev() {
                *lanes = *lanes << 16 | lane(i);
            }
        }
        lanes.map(digits)
    }

    /// For values that are stored in their views.
    #[inline(always)]
    pub fn for_each_view(&self, numbers: &[u64], mut f: impl FnMut(View)) {
        let window = &self.windows[0];
        // SAFETY: it has the length and the bytes of a value that is stored in its view.
        let view = |bytes: Bytes| unsafe { std::mem::transmute::<Bytes, View>(bytes) };
        for number in numbers {
            f(view(window.format(&self.digits::<1>(*number))));
        }
    }

    /// Writes values one after the other.
    ///
    /// # Safety
    /// `out` needs room for them and [`PADDING`](Self::PADDING) bytes after them, which are
    /// overwritten.
    pub unsafe fn write(&self, numbers: &[u64], out: *mut u8) {
        unsafe {
            if self.num_lanes <= LANES {
                self.write_windows::<1>(numbers, out);
            } else {
                self.write_windows::<2>(numbers, out);
            }
        }
    }

    pub const PADDING: usize = COPIED;

    /// # Safety
    /// As for [`write`](Self::write).
    #[inline(always)]
    unsafe fn write_windows<const N: usize>(&self, numbers: &[u64], mut out: *mut u8) {
        unsafe {
            for number in numbers {
                let digits = self.digits::<N>(*number);
                let bytes = self.bytes.as_ptr();
                if self.len > COPIED {
                    std::ptr::copy_nonoverlapping(bytes, out, self.len);
                } else if !self.is_covered {
                    std::ptr::copy_nonoverlapping(bytes, out, COPIED);
                }
                for window in &self.windows[..N] {
                    out.add(window.start)
                        .cast::<Bytes>()
                        .write(window.format(&digits));
                }
                out = out.add(self.len);
            }
        }
    }
}
