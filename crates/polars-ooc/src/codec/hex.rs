//! Values that are the same except for hexadecimal digits in some places, such as UUIDs and hashes.
//!
//! These digits look random, so nothing takes less than their four bits. Every value has as many of
//! them, so nothing has to tell where a value starts.

use polars_utils::mem::prefetch::prefetch_l1;

use super::rows::Split;

/// The bytes of values that are read and written at once.
const WORD: usize = size_of::<u64>();
/// Values with more bytes are seldom like this.
const MAX_LEN: usize = 256;

/// Repeats a byte.
const fn all(byte: u8) -> u64 {
    u64::from_ne_bytes([byte; WORD])
}

/// Eight bytes of all values.
#[derive(Clone, Copy)]
struct Word {
    /// The bytes that are the same in all values, and zeros in the places of digits.
    common: u64,
    /// The bits of the numbers of the digits, which are the lower half of a byte.
    digits: u64,
    /// How many digits are in the words before it.
    first: usize,
}

#[derive(Clone)]
pub struct Hex {
    words: Box<[Word]>,
    len: usize,
    /// The bytes that the digits of a value take.
    num_packed: usize,
    /// From the character after that of the digit nine to that of the digit ten.
    to_letter: u8,
}

/// The bits of a word that are in the mask, without the others between them.
#[inline(always)]
fn extract(word: u64, mask: u64) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    // SAFETY: the instruction exists.
    return unsafe { std::arch::x86_64::_pext_u64(word, mask) };
    #[allow(unreachable_code)]
    {
        let (mut mask, mut bits, mut num_bits) = (mask, 0, 0);
        while mask != 0 {
            let four = mask.trailing_zeros();
            bits |= (word >> four & 0xF) << num_bits;
            num_bits += 4;
            mask &= !(0xF << four);
        }
        bits
    }
}

/// The other way around.
#[inline(always)]
fn deposit(bits: u64, mask: u64) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    // SAFETY: the instruction exists.
    return unsafe { std::arch::x86_64::_pdep_u64(bits, mask) };
    #[allow(unreachable_code)]
    {
        let (mut mask, mut bits, mut word) = (mask, bits, 0);
        while mask != 0 {
            let four = mask.trailing_zeros();
            word |= (bits & 0xF) << four;
            bits >>= 4;
            mask &= !(0xF << four);
        }
        word
    }
}

/// Reads up to eight bytes, and zeros after them.
#[inline(always)]
fn read(value: &[u8], i: usize) -> u64 {
    match value.get(WORD * i..WORD * (i + 1)) {
        Some(word) => u64::from_le_bytes(word.try_into().unwrap()),
        None => {
            let mut word = [0; WORD];
            let rest = &value[WORD * i..];
            word[..rest.len()].copy_from_slice(rest);
            u64::from_le_bytes(word)
        },
    }
}

/// Adds the places where a value differs from the first one. Fails if there are no digits, or if some
/// letters are small and others are not.
fn find_digits(
    first: &[u8],
    other: &[u8],
    is_digit: &mut [bool],
    to_letter: &mut u8,
) -> Option<()> {
    if other.len() != first.len() {
        return None;
    }
    for (is_digit, (a, b)) in is_digit.iter_mut().zip(first.iter().zip(other)) {
        *is_digit |= a != b;
        if !*is_digit {
            continue;
        }
        for byte in [a, b] {
            let of_this = match byte {
                b'0'..=b'9' => continue,
                b'a'..=b'f' => b'a' - b'9' - 1,
                b'A'..=b'F' => b'A' - b'9' - 1,
                _ => return None,
            };
            if *to_letter != 0 && *to_letter != of_this {
                return None;
            }
            *to_letter = of_this;
        }
    }
    Some(())
}

impl Hex {
    /// For values like this one, with digits in these places.
    fn new(value: &[u8], is_digit: &[bool], to_letter: u8) -> Self {
        let mut first = 0;
        let words = (0..value.len().div_ceil(WORD)).map(|i| {
            let mut mask = [0; WORD];
            for (mask, is_digit) in mask.iter_mut().zip(&is_digit[WORD * i..]) {
                *mask = if *is_digit { u8::MAX } else { 0 };
            }
            let mask = u64::from_le_bytes(mask);
            let word = Word {
                common: read(value, i) & !mask,
                digits: mask & all(0xF),
                first,
            };
            first += mask.count_ones() as usize / 8;
            word
        });
        Self {
            words: words.collect(),
            len: value.len(),
            num_packed: first.div_ceil(2),
            to_letter,
        }
    }

    /// The characters of digits, and the common bytes.
    #[inline(always)]
    fn to_text(&self, word: &Word, numbers: u64) -> u64 {
        let is_letter = (numbers + all(6)) >> 4 & all(1);
        let zeros = (word.digits & all(1)) * b'0' as u64;
        let is_letter = is_letter & word.digits;
        (numbers + zeros + is_letter * self.to_letter as u64) | word.common
    }

    /// Returns the digits of all values one after another, if all of them fit. Nulls get any digits.
    pub fn compress<'a>(
        value: impl Fn(usize) -> Option<&'a [u8]>,
        num_values: usize,
    ) -> Option<(Self, Vec<u8>)> {
        const SAMPLES: usize = 64;
        let first = (0..num_values).find_map(&value)?;
        if first.len() > MAX_LEN {
            return None;
        }
        let mut is_digit = vec![false; first.len()];
        let mut to_letter = 0;
        let step = num_values.div_ceil(SAMPLES);
        for other in (0..num_values).step_by(step).filter_map(&value) {
            find_digits(first, other, &mut is_digit, &mut to_letter)?;
        }
        // The samples can have the same digits somewhere by chance.
        const MAX_TRIES: usize = 8;
        for _ in 0..MAX_TRIES {
            let this = Self::new(first, &is_digit, to_letter);
            if this.num_packed == 0 {
                return None;
            }
            match this.pack(&value, num_values) {
                Ok(packed) => return Some((this, packed)),
                Err(i) => find_digits(first, value(i).unwrap(), &mut is_digit, &mut to_letter)?,
            }
        }
        None
    }

    /// Fails with the number of a value that does not fit.
    fn pack<'a>(
        &self,
        value: impl Fn(usize) -> Option<&'a [u8]>,
        num_values: usize,
    ) -> Result<Vec<u8>, usize> {
        // Whole words are written and read.
        let mut out: Vec<u8> = Vec::with_capacity(num_values * self.num_packed + 2 * WORD);
        for i in 0..num_values {
            let place = i * self.num_packed;
            if let Some(value) = value(i) {
                if value.len() != self.len {
                    return Err(i);
                }
                let mut differs = 0;
                let (mut bits, mut num_bits) = (0u64, 0u32);
                let mut to = out.spare_capacity_mut()[place..].as_mut_ptr().cast::<u8>();
                for (j, word) in self.words.iter().enumerate() {
                    let text = read(value, j);
                    // Letters have another bit in their upper half.
                    let numbers = (text & all(0xF)) + (text >> 6 & all(1)) * 9;
                    let numbers = numbers & word.digits;
                    differs |= self.to_text(word, numbers) ^ text;
                    bits |= extract(numbers, word.digits) << num_bits;
                    num_bits += word.digits.count_ones();
                    // SAFETY: there is room for the digits of this value and for another word. A
                    // word has at most 32 bits of them, and less than 8 are left from before.
                    unsafe {
                        to.cast::<u64>().write_unaligned(bits.to_le());
                        to = to.add(num_bits as usize / 8);
                    }
                    bits >>= num_bits & !7;
                    num_bits &= 7;
                }
                if differs != 0 {
                    return Err(i);
                }
            } else {
                out.spare_capacity_mut()[place..][..self.num_packed]
                    .fill(std::mem::MaybeUninit::new(0));
            }
        }
        out.spare_capacity_mut()[num_values * self.num_packed..][..WORD]
            .fill(std::mem::MaybeUninit::new(0));
        // SAFETY: all of them were written.
        unsafe { out.set_len(num_values * self.num_packed + WORD) };
        Ok(out)
    }

    /// Divides the packed digits of values.
    pub fn split(&self, packed: &[u8], split: Split) -> Vec<Vec<u8>> {
        let parts = split.parts().map(|rows| {
            let mut out = Vec::with_capacity(rows.len() * self.num_packed + WORD);
            for row in rows {
                let place = *row as usize * self.num_packed;
                out.extend_from_slice(&packed[place..place + self.num_packed]);
            }
            out.extend_from_slice(&[0; WORD]);
            out
        });
        parts.collect()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn size(&self) -> usize {
        size_of_val(&*self.words)
    }

    #[inline(always)]
    pub fn prefetch(&self, packed: &[u8], i: usize) {
        prefetch_l1(packed.as_ptr().wrapping_add(i * self.num_packed));
    }

    /// Writes one value, and up to seven zeros after it.
    ///
    /// # Safety
    /// The value has to be in-bounds of those that were packed, and `out` needs room for it.
    #[inline(always)]
    pub unsafe fn write(&self, packed: &[u8], i: usize, out: *mut u8) {
        unsafe {
            let packed = packed.as_ptr().add(i * self.num_packed);
            for (i, word) in self.words.iter().enumerate() {
                let bits = packed.add(word.first / 2).cast::<u64>().read_unaligned();
                let bits = u64::from_le(bits) >> (word.first % 2 * 4);
                let text = self.to_text(word, deposit(bits, word.digits));
                out.cast::<u64>().add(i).write_unaligned(text.to_le());
            }
        }
    }
}
