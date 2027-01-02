//! What the integers of a block stand for: the bits of values, multiples, or floats as decimals.

use polars_arrow::types::NativeType;

use super::ints::{Positions, bits_of};
use super::simd::{INTEGER_OFFSET, divide, divide_exactly};

/// What the numbers of a block stand for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Meaning {
    /// The bits of the values.
    Bits,
    /// The same, with the sign of a float in the lowest one instead of the highest one.
    Rotated,
    /// See [`Numbers`].
    Numbers,
}

/// What the numbers in blocks of [`Meaning::Numbers`] are.
#[derive(Clone, Debug)]
pub enum Numbers {
    /// The bits of the values, which differ by multiples of a factor.
    Multiples(Factor),
    /// Floats as integers, as they have few decimals.
    Decimals(Decimals),
    /// The same for floats that are close to such a decimal, such as `0.1 + 0.2`. This many lower
    /// bits count the floats between the two.
    NearDecimals(Decimals, u32),
}

/// A factor as `odd << shift`.
#[derive(Clone, Copy, Debug)]
pub struct Factor {
    pub odd: u64,
    pub shift: u32,
    /// The product with `odd` is one, in 64 bits. So this divides multiples of it.
    inverse: u64,
    /// The largest number of which the product with the factor has 64 bits.
    max: u64,
}

impl Factor {
    pub const ONE: Self = Self {
        odd: 1,
        shift: 0,
        inverse: 1,
        max: u64::MAX,
    };

    pub fn new(factor: u64) -> Self {
        let shift = factor.trailing_zeros();
        let odd = factor >> shift;
        // Each step doubles the number of bits that are right, from three on.
        let mut inverse = odd;
        for _ in 0..5 {
            inverse = inverse.wrapping_mul(2u64.wrapping_sub(odd.wrapping_mul(inverse)));
        }
        Self {
            odd,
            shift,
            inverse,
            max: u64::MAX / factor,
        }
    }

    pub fn is_one(&self) -> bool {
        self.odd == 1 && self.shift == 0
    }

    #[inline(always)]
    pub fn multiply(&self, number: u64) -> u64 {
        number.wrapping_mul(self.odd) << self.shift
    }

    /// Divides a multiple.
    #[inline(always)]
    pub fn divide_one(&self, number: u64) -> u64 {
        number.rotate_right(self.shift).wrapping_mul(self.inverse)
    }

    /// Replaces numbers by their distance from the smallest one, divided by the factor. Leaves them
    /// as they are and returns `false` if one is no multiple.
    pub fn divide(&self, numbers: &mut [u64], min: u64, range: u64) -> bool {
        if let Ok(odd) = u32::try_from(self.odd)
            && range / (self.odd << self.shift) <= u32::MAX as u64
        {
            return divide_exactly(numbers, min, odd, self.shift, self.inverse as u32);
        }
        // The quotient of all others is larger than any multiple has.
        let mut max = 0;
        for number in &mut *numbers {
            *number = self.divide_one(number.wrapping_sub(min));
            max = max.max(*number);
        }
        if max > self.max {
            for number in &mut *numbers {
                let product = number.wrapping_mul(self.odd).rotate_left(self.shift);
                *number = product.wrapping_add(min);
            }
            return false;
        }
        true
    }
}

const MAX_DECIMALS: usize = 10;
const FACTORS: [f64; MAX_DECIMALS + 1] = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10];
/// Integers up to this size and their neighbors are exact in a float, and in the sum with
/// [`INTEGER_OFFSET`].
const MAX_INTEGER: f64 = (1u64 << 51) as f64;
/// The bits of the sum with the smallest of them.
pub const MIN_BITS: u64 = (INTEGER_OFFSET - MAX_INTEGER).to_bits();

/// A number of decimals.
#[derive(Clone, Copy, Debug)]
pub struct Decimals {
    pub factor: f64,
    pub inverse: f64,
}

impl Decimals {
    fn new(num_decimals: usize) -> Self {
        let factor = FACTORS[num_decimals];
        Self {
            factor,
            inverse: 1.0 / factor,
        }
    }

    /// The closest integer, as the bits of its sum with [`INTEGER_OFFSET`]. They have the order of
    /// the integers. Not for values that are out of range, or no numbers.
    #[inline(always)]
    fn encode(&self, value: f64) -> u64 {
        // The sum rounds to an integer.
        (value * self.factor + INTEGER_OFFSET).to_bits()
    }

    #[inline(always)]
    fn is_in_range(&self, value: f64) -> bool {
        // Fails if it is no number.
        (value * self.factor).abs() <= MAX_INTEGER
    }

    #[inline(always)]
    pub fn decode(&self, bits: u64) -> f64 {
        // SAFETY of negative zero: integers that are zero become positive zero.
        divide(
            f64::from_bits(bits) - INTEGER_OFFSET,
            self.factor,
            self.inverse,
        )
    }
}

/// The float that numbers of [`Numbers::NearDecimals`] are of.
#[inline(always)]
pub fn decode_near<T: Packable>(decimals: &Decimals, num_bits: u32, number: u64) -> u64 {
    let value = decimals.decode(MIN_BITS + (number >> num_bits));
    let distance = (number & ((1 << num_bits) - 1)).wrapping_sub(1 << (num_bits - 1));
    T::from_f64(value).to_word().wrapping_add(distance)
}

/// A type that [`Ints`](super::ints::Ints) can store.
pub trait Packable: NativeType {
    const BITS: usize;
    const IS_FLOAT: bool;
    /// What to add to the result of [`to_ordered`](Self::to_ordered) to get the bits of the value.
    /// The bits above those of the type do not count.
    const ORDERED_TO_BITS: u64;

    /// The bits of the value.
    fn to_word(self) -> u64;
    fn from_word(word: u64) -> Self;
    /// An integer of which the order is that of the values. Not for negative floats.
    fn to_ordered(self) -> u64;

    /// Only for floats.
    fn to_f64(self) -> f64;
    fn from_f64(value: f64) -> Self;
}

macro_rules! packable {
    ($t:ty, $unsigned:ty, $flip:expr) => {
        impl Packable for $t {
            const BITS: usize = <$unsigned>::BITS as usize;
            const IS_FLOAT: bool = false;
            const ORDERED_TO_BITS: u64 = $flip;

            #[inline(always)]
            fn to_word(self) -> u64 {
                self as $unsigned as u64
            }

            #[inline(always)]
            fn from_word(word: u64) -> Self {
                word as $unsigned as $t
            }

            #[inline(always)]
            fn to_ordered(self) -> u64 {
                (self as $unsigned as u64) ^ $flip
            }

            fn to_f64(self) -> f64 {
                unreachable!()
            }

            fn from_f64(_value: f64) -> Self {
                unreachable!()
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

macro_rules! packable_float {
    ($t:ty, $unsigned:ty) => {
        impl Packable for $t {
            const BITS: usize = <$unsigned>::BITS as usize;
            const IS_FLOAT: bool = true;
            const ORDERED_TO_BITS: u64 = 0;

            #[inline(always)]
            fn to_word(self) -> u64 {
                self.to_bits() as u64
            }

            #[inline(always)]
            fn from_word(word: u64) -> Self {
                <$t>::from_bits(word as $unsigned)
            }

            #[inline(always)]
            fn to_ordered(self) -> u64 {
                self.to_bits() as u64
            }

            #[inline(always)]
            fn to_f64(self) -> f64 {
                self as f64
            }

            #[inline(always)]
            fn from_f64(value: f64) -> Self {
                value as $t
            }
        }
    };
}

packable_float!(f32, u32);
packable_float!(f64, u64);

/// Moves the sign to the lowest bit, so that it does not tell floats apart more than it has to.
#[inline(always)]
pub fn rotate<T: Packable>(word: u64) -> u64 {
    (word << 1 | word >> (T::BITS - 1)) & (u64::MAX >> (64 - T::BITS))
}

#[inline(always)]
pub fn rotate_back<T: Packable>(word: u64) -> u64 {
    word >> 1 | (word & 1) << (T::BITS - 1)
}

const MAX_SAMPLES: usize = 64;
const MIN_SAMPLES: usize = 16;

/// What the numbers in a larger range cost, if all values were like the samples.
fn range_bits(numbers: impl Iterator<Item = u64> + Clone) -> usize {
    let min = numbers.clone().min().unwrap_or(0);
    bits_of(numbers.max().unwrap_or(0) - min)
}

impl Numbers {
    /// Looks at some of the values, which should not be those of nulls.
    pub fn find<T: Packable>(sample: impl Fn(usize) -> Option<T>, len: usize) -> Self {
        if len < 2 || T::BITS < 32 {
            return Self::Multiples(Factor::ONE);
        }
        let num_samples = (len / 16).clamp(MIN_SAMPLES, MAX_SAMPLES).min(len);
        let step = len / num_samples;
        // Not always the same place in the steps, as values can repeat at some distance.
        let samples = (0..num_samples).filter_map(|i| sample(i * step + i * i * 7 % step));
        let mut buffer = [T::default(); MAX_SAMPLES];
        let mut num_samples = 0;
        for (to, from) in buffer.iter_mut().zip(samples) {
            *to = from;
            num_samples += 1;
        }
        let samples = &buffer[..num_samples];
        if T::IS_FLOAT
            && let Some(decimals) = Self::find_decimals(samples)
        {
            return decimals;
        }
        let Some((first, others)) = samples.split_first() else {
            return Self::Multiples(Factor::ONE);
        };
        let mut divisor = 0u64;
        for value in others {
            let mut other = value.to_ordered().abs_diff(first.to_ordered());
            while other != 0 {
                (divisor, other) = (other, divisor % other);
            }
            if divisor == 1 {
                break;
            }
        }
        match divisor {
            0 | 1 => Self::Multiples(Factor::ONE),
            _ => Self::Multiples(Factor::new(divisor)),
        }
    }

    fn find_decimals<T: Packable>(samples: &[T]) -> Option<Self> {
        let is_finite = |value: &&T| value.to_f64().is_finite();
        let num_finite = samples.iter().filter(is_finite).count();
        if num_finite < MIN_SAMPLES / 2 {
            return None;
        }
        // Some values can differ, as those are stored on their own.
        let max_others = num_finite / 16;
        let words = samples
            .iter()
            .filter(is_finite)
            .map(|v| rotate::<T>(v.to_word()));
        let bits_without = range_bits(words);
        let mut best: Option<(usize, Self)> = None;
        for num_decimals in 0..=MAX_DECIMALS {
            let decimals = Decimals::new(num_decimals);
            let mut numbers = [0u64; MAX_SAMPLES];
            let mut num_numbers = 0;
            // How many are this many bits away from the decimal.
            let mut num_with_bits = [0usize; 65];
            for value in samples.iter().filter(is_finite) {
                let float = value.to_f64();
                if !decimals.is_in_range(float) {
                    num_with_bits[64] += 1;
                    continue;
                }
                let number = decimals.encode(float);
                let decimal = T::from_f64(decimals.decode(number)).to_word();
                let distance = value.to_word().wrapping_sub(decimal) as i64;
                num_with_bits[match distance {
                    0 => 0,
                    // A bit for the sign. Minus zero has the largest distance.
                    _ => (bits_of(distance.unsigned_abs()) + 1).min(64),
                }] += 1;
                numbers[num_numbers] = number;
                num_numbers += 1;
            }
            let mut left = max_others;
            let mut num_bits = 64;
            while num_bits > 0 && num_with_bits[num_bits] <= left {
                left -= num_with_bits[num_bits];
                num_bits -= 1;
            }
            if num_bits > MAX_NEAR_BITS {
                continue;
            }
            let cost = range_bits(numbers[..num_numbers].iter().copied()) + num_bits;
            if best.as_ref().is_none_or(|(best, _)| cost < *best) {
                let numbers = match num_bits {
                    0 => Self::Decimals(decimals),
                    _ => Self::NearDecimals(decimals, num_bits as u32),
                };
                best = Some((cost, numbers));
            }
            if num_bits == 0 {
                // More decimals only make the numbers larger.
                break;
            }
        }
        let (bits, numbers) = best?;
        (bits + 4 <= bits_without).then_some(numbers)
    }

    /// Writes the numbers that the values of a block are made of. Returns what they mean, and the
    /// places of values that are not.
    #[inline(always)]
    pub fn encode<T: Packable>(&self, values: &[T], out: &mut [u64]) -> (Meaning, Positions) {
        let out = &mut out[..values.len()];
        let encoded = match self {
            Self::Multiples(_) if !T::IS_FLOAT => {
                for (out, value) in out.iter_mut().zip(values) {
                    *out = value.to_ordered();
                }
                return (Meaning::Numbers, Positions::default());
            },
            Self::Multiples(_) => None,
            Self::Decimals(decimals) => encode_floats(values, out, |value: T| {
                let float = value.to_f64();
                let number = decimals.encode(float);
                let decoded = T::from_f64(decimals.decode(number)).to_word();
                let is_exact = decimals.is_in_range(float) & (decoded == value.to_word());
                (number, is_exact)
            }),
            Self::NearDecimals(decimals, num_bits) => {
                let half = 1u64 << (num_bits - 1);
                encode_floats(values, out, |value: T| {
                    let float = value.to_f64();
                    let number = decimals.encode(float);
                    let decoded = T::from_f64(decimals.decode(number)).to_word();
                    let distance = value.to_word().wrapping_sub(decoded).wrapping_add(half);
                    let is_near = decimals.is_in_range(float) & (distance < 2 * half);
                    let number = number.wrapping_sub(MIN_BITS) << num_bits;
                    (number | distance & (2 * half - 1), is_near)
                })
            },
        };
        if let Some(others) = encoded {
            return (Meaning::Numbers, others);
        }
        let (mut all, mut any) = (u64::MAX, 0);
        for (out, value) in out.iter_mut().zip(values) {
            *out = value.to_word();
            all &= *out;
            any |= *out;
        }
        let has_both_signs = (all ^ any) >> (T::BITS - 1) & 1 == 1;
        if has_both_signs {
            out.iter_mut().for_each(|word| *word = rotate::<T>(*word));
            return (Meaning::Rotated, Positions::default());
        }
        let meaning = match self {
            Self::Multiples(_) => Meaning::Numbers,
            _ => Meaning::Bits,
        };
        (meaning, Positions::default())
    }
}

/// The distance from a decimal takes at most this many bits.
const MAX_NEAR_BITS: usize = 11;

/// Encodes floats with a function that also returns whether it can encode the value. Others get the
/// number of a neighbor. Returns where they are, or `None` if they are so many that it is no use.
#[inline(always)]
fn encode_floats<T: Packable>(
    values: &[T],
    out: &mut [u64],
    encode: impl Fn(T) -> (u64, bool),
) -> Option<Positions> {
    // No value has this number, which is that of no number.
    const OTHER: u64 = u64::MAX;
    let mut num_others = 0u64;
    for (out, value) in out.iter_mut().zip(values) {
        let (number, is_encoded) = encode(*value);
        *out = if is_encoded { number } else { OTHER };
        num_others += !is_encoded as u64;
    }
    let mut others = Positions::default();
    if num_others == 0 {
        return Some(others);
    }
    if num_others as usize > values.len() / 4 {
        return None;
    }
    let mut last = *out.iter().find(|number| **number != OTHER)?;
    for (i, number) in out.iter_mut().enumerate() {
        if *number == OTHER {
            others.insert(i);
            *number = last;
        }
        last = *number;
    }
    Some(others)
}
