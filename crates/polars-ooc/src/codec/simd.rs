//! Packs integers into as few bits as they need, and unpacks them several at a time.
//!
//! Value `i` has the bits from `i * num_bits` on, from the lowest of each byte to the highest, so any
//! of them can be read without the others. Eight values end at the end of a byte, whatever their
//! width. So the places of the bytes of eight values, and the bits to shift them by, are the same
//! time and again: one instruction moves the bytes of several values to their places, one shifts
//! each value by a number of bits of its own, and one removes the bits of its neighbors.

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use std::arch::x86_64::*;

use super::ints::BLOCK;

/// The bytes that can be read from the end of the packed values on.
pub const PADDING: usize = 32;
/// The most bits with which any value is in the eight bytes from the one on that it starts in.
pub const MAX_BITS: usize = 57;

/// The lowest `num_bits` bits.
#[inline(always)]
pub fn mask(num_bits: usize) -> u64 {
    !u64::MAX.checked_shl(num_bits as u32).unwrap_or(0)
}

/// The number of bytes that values take.
#[inline(always)]
pub fn packed_len(num_values: usize, num_bits: usize) -> usize {
    (num_values * num_bits).div_ceil(8)
}

/// Reads one value.
///
/// # Safety
/// There have to be eight bytes from the first one of the value on, or nine if it has more than
/// [`MAX_BITS`].
#[inline(always)]
pub unsafe fn get(packed: *const u8, num_bits: usize, i: usize) -> u64 {
    let bit = i * num_bits;
    unsafe {
        let start = packed.add(bit / 8);
        let low = u64::from_le(start.cast::<u64>().read_unaligned()) >> (bit % 8);
        if num_bits <= MAX_BITS {
            low & mask(num_bits)
        } else if num_bits == 64 {
            low
        } else {
            let high = (start.add(8).read() as u64) << 1 << (63 - bit % 8);
            (low | high) & mask(num_bits)
        }
    }
}

/// Packs the distances of values from a base, which have at most `num_bits` bits.
///
/// # Safety
/// `out` needs room for the values and [`PADDING`] bytes after them. Writes to the padding.
#[inline(never)]
pub unsafe fn pack(values: &[u64], base: u64, num_bits: usize, out: *mut u8) {
    debug_assert!(num_bits <= 64);
    debug_assert!((values.iter()).all(|v| v.wrapping_sub(base) <= mask(num_bits)));
    if num_bits == 0 {
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    let (values, out) = {
        let num_packed = match num_bits {
            0..=16 => unsafe { pack_narrow(values, base, num_bits, out) },
            17..=MAX_BITS => unsafe { pack_wide(values, base, num_bits, out) },
            _ => 0,
        };
        let out = unsafe { out.add(num_packed / 8 * num_bits) };
        (&values[num_packed..], out)
    };
    let mut word = 0u64;
    let mut filled = 0;
    let mut out = out.cast::<u64>();
    for value in values {
        let bits = value.wrapping_sub(base);
        word |= bits << filled;
        // SAFETY: there is room for a word after the values.
        unsafe { out.write_unaligned(word.to_le()) };
        let end = filled + num_bits;
        let is_full = end >= 64;
        out = unsafe { out.add(is_full as usize) };
        // The bits that were not in this word. All of them if it was just filled.
        let rest = bits.checked_shr((64 - filled) as u32).unwrap_or(0);
        word = if is_full { rest } else { word };
        filled = end & 63;
    }
    // SAFETY: as above.
    unsafe { out.write_unaligned(word.to_le()) };
}

/// Packs as many values as it can eight at a time, and returns how many. Up to 16 bits.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn pack_narrow(values: &[u64], base: u64, num_bits: usize, out: *mut u8) -> usize {
    let num_eights = values.len() / 8;
    unsafe {
        let base = _mm256_set1_epi64x(base as i64);
        let one = _mm_cvtsi64_si128(num_bits as i64);
        let two = _mm_cvtsi64_si128(2 * num_bits as i64);
        let (mut from, mut out) = (values.as_ptr().cast::<__m256i>(), out);
        for _ in 0..num_eights {
            let a = _mm256_sub_epi64(_mm256_loadu_si256(from), base);
            let b = _mm256_sub_epi64(_mm256_loadu_si256(from.add(1)), base);
            // The values 0, 4, 2, 6 and after them 1, 5, 3, 7.
            let odd = _mm256_sll_epi64(_mm256_unpackhi_epi64(a, b), one);
            let pairs = _mm256_or_si256(_mm256_unpacklo_epi64(a, b), odd);
            let high = _mm_sll_epi64(_mm256_extracti128_si256::<1>(pairs), two);
            let fours = _mm_or_si128(_mm256_castsi256_si128(pairs), high);
            let low = _mm_cvtsi128_si64(fours) as u64;
            let high = _mm_extract_epi64::<1>(fours) as u64;
            // In two steps, as it can be 64 bits.
            let low = low | high << (2 * num_bits) << (2 * num_bits);
            let high = high >> (64 - 4 * num_bits);
            out.cast::<u64>().write_unaligned(low);
            out.cast::<u64>().add(1).write_unaligned(high);
            from = from.add(2);
            out = out.add(num_bits);
        }
    }
    8 * num_eights
}

/// How to pack eight values of a width: the bits to shift them by, and the places of the bytes of the
/// first and of the second of each pair. Then the last byte of the pair before, which has bits of both.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[repr(C, align(32))]
struct Targets {
    shifts: [[u64; 4]; 2],
    first: [[u8; 32]; 2],
    second: [[u8; 32]; 2],
    shared: [[u8; 32]; 2],
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
static TARGETS: [Targets; MAX_BITS + 1] = {
    // No byte.
    const NONE: [[u8; 32]; 2] = [[0x80; 32]; 2];
    const EMPTY: Targets = Targets {
        shifts: [[0; 4]; 2],
        first: NONE,
        second: NONE,
        shared: NONE,
    };
    let mut all = [EMPTY; MAX_BITS + 1];
    // Every value has bits in more than one byte, so a byte is shared by two pairs at most.
    let mut num_bits = 9;
    while num_bits <= MAX_BITS {
        let to = &mut all[num_bits];
        let mut i = 0;
        while i < 8 {
            let bit = i * num_bits;
            to.shifts[i / 4][i % 4] = (bit % 8) as u64;
            let first_byte = (i & !1) * num_bits / 8;
            let place = bit / 8 - first_byte;
            let lane = i % 4 / 2 * 16;
            let mut byte = 0;
            while byte < 8 {
                if i % 2 == 0 {
                    to.first[i / 4][lane + place + byte] = byte as u8;
                } else {
                    to.second[i / 4][lane + place + byte] = 8 + byte as u8;
                }
                byte += 1;
            }
            if i % 2 == 0 && bit % 8 != 0 {
                // The last byte of the pair before is the first one of this pair.
                to.shared[i / 4][lane] = (bit / 8 - (i - 2) * num_bits / 8) as u8;
            }
            i += 1;
        }
        num_bits += 1;
    }
    all
};

/// As [`pack_narrow`], for more bits.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn pack_wide(values: &[u64], base: u64, num_bits: usize, out: *mut u8) -> usize {
    let num_eights = values.len() / 8;
    unsafe {
        let targets = &TARGETS[num_bits];
        let load = |table: &[[u8; 32]; 2], i: usize| _mm256_load_si256(table[i].as_ptr().cast());
        let shifts = [0, 1].map(|i| _mm256_load_si256(targets.shifts[i].as_ptr().cast()));
        let first = [0, 1].map(|i| load(&targets.first, i));
        let second = [0, 1].map(|i| load(&targets.second, i));
        let shared = [0, 1].map(|i| load(&targets.shared, i));
        let base = _mm256_set1_epi64x(base as i64);
        let [b2, b4, b6] = [2, 4, 6].map(|i| i * num_bits / 8);
        let (mut from, mut out) = (values.as_ptr().cast::<__m256i>(), out);
        for _ in 0..num_eights {
            let pairs = |i: usize| {
                let values = _mm256_sub_epi64(_mm256_loadu_si256(from.add(i)), base);
                let values = _mm256_sllv_epi64(values, shifts[i]);
                let low = _mm256_shuffle_epi8(values, first[i]);
                _mm256_or_si256(low, _mm256_shuffle_epi8(values, second[i]))
            };
            let (a, b) = (pairs(0), pairs(1));
            // The pair before each.
            let before_a = _mm256_permute2x128_si256::<0x08>(a, a);
            let before_b = _mm256_permute2x128_si256::<0x21>(a, b);
            let a = _mm256_or_si256(a, _mm256_shuffle_epi8(before_a, shared[0]));
            let b = _mm256_or_si256(b, _mm256_shuffle_epi8(before_b, shared[1]));
            _mm_storeu_si128(out.cast(), _mm256_castsi256_si128(a));
            _mm_storeu_si128(out.add(b2).cast(), _mm256_extracti128_si256::<1>(a));
            _mm_storeu_si128(out.add(b4).cast(), _mm256_castsi256_si128(b));
            _mm_storeu_si128(out.add(b6).cast(), _mm256_extracti128_si256::<1>(b));
            from = from.add(2);
            out = out.add(num_bits);
        }
    }
    8 * num_eights
}

/// Flips the bits that make the order of signed integers that of unsigned ones, as only those can be
/// compared with one instruction.
const FLIP: u64 = 1 << 63;

/// What can be relied on to compare values faster.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Order {
    /// The values have at most 32 bits. For others, this compares both halves on their own.
    Halves,
    /// The values are the bits of positive floats.
    Floats,
    Any,
}

/// The smallest and the largest value.
#[inline(never)]
pub fn min_max(values: &[u64], order: Order) -> (u64, u64) {
    macro_rules! min_max {
        ($to:expr, $from:expr, $first:expr) => {{
            let (mut min, mut max) = ($first, $first);
            for value in values {
                let value = $to(*value);
                min = if value < min { value } else { min };
                max = if value > max { value } else { max };
            }
            ($from(min), $from(max))
        }};
    }
    // The compiler uses vectors.
    match order {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        // SAFETY: the instructions exist.
        Order::Halves | Order::Floats if values.len() >= 16 => unsafe {
            min_max_fast(values, order)
        },
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        // The upper halves are often the same. This gets the smallest and largest of both halves.
        // SAFETY: as above.
        Order::Any
            if values.len() >= 16
                && let (min, max) = unsafe { min_max_fast(values, Order::Halves) }
                && min >> 32 == max >> 32 =>
        {
            (min, max)
        },
        _ => min_max!(
            |v: u64| (v ^ FLIP) as i64,
            |v: i64| v as u64 ^ FLIP,
            (values[0] ^ FLIP) as i64
        ),
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn min_max_fast(values: &[u64], order: Order) -> (u64, u64) {
    macro_rules! min_max {
        ($min:expr, $max:expr) => {{
            let load = |i: usize| _mm256_loadu_si256(values.as_ptr().add(i).cast());
            let mut low = [load(0), load(4), load(8), load(12)];
            let mut high = low;
            for i in 1..values.len() / 16 {
                for lane in 0..4 {
                    let four = load(16 * i + 4 * lane);
                    low[lane] = $min(low[lane], four);
                    high[lane] = $max(high[lane], four);
                }
            }
            // The last ones, some of them again.
            for lane in 0..4 {
                let four = load(values.len() - 16 + 4 * lane);
                low[lane] = $min(low[lane], four);
                high[lane] = $max(high[lane], four);
            }
            let low = $min($min(low[0], low[1]), $min(low[2], low[3]));
            let high = $max($max(high[0], high[1]), $max(high[2], high[3]));
            (low, high)
        }};
    }
    unsafe {
        let (low, high) = match order {
            Order::Halves => min_max!(|a, b| _mm256_min_epu32(a, b), |a, b| _mm256_max_epu32(a, b)),
            _ => {
                let float = |v| _mm256_castsi256_pd(v);
                min_max!(
                    |a, b| _mm256_castpd_si256(_mm256_min_pd(float(a), float(b))),
                    |a, b| _mm256_castpd_si256(_mm256_max_pd(float(a), float(b)))
                )
            },
        };
        let low = std::mem::transmute::<__m256i, [u64; 4]>(low);
        let high = std::mem::transmute::<__m256i, [u64; 4]>(high);
        let halves = |v: u64| (v >> 32, v & u32::MAX as u64);
        let join = |a: u64, b: u64, f: fn(u64, u64) -> u64| match order {
            Order::Halves => {
                let ((a_high, a_low), (b_high, b_low)) = (halves(a), halves(b));
                f(a_high, b_high) << 32 | f(a_low, b_low)
            },
            // These are positive, so the integers have the same order.
            _ => f(a, b),
        };
        let min = low.into_iter().reduce(|a, b| join(a, b, u64::min)).unwrap();
        (
            min,
            high.into_iter()
                .reduce(|a, b| join(a, b, u64::max))
                .unwrap(),
        )
    }
}

/// How often a value is larger and smaller than the one before it.
#[inline(never)]
pub fn count_changes(values: &[u64]) -> (usize, usize) {
    let (mut up, mut down) = (0u64, 0u64);
    for (a, b) in values.iter().zip(&values[1..]) {
        let (a, b) = ((a ^ FLIP) as i64, (b ^ FLIP) as i64);
        up += (a < b) as u64;
        down += (a > b) as u64;
    }
    (up as usize, down as usize)
}

/// A range that most of some values are in. Needs 64 values.
#[inline(never)]
pub fn common_range(values: &[u64]) -> (u64, u64) {
    const SAMPLES: usize = 16;
    const LANES: usize = 8;
    let step = (values.len() - 4) / (SAMPLES - 1);
    let (mut low, mut high) = ([i64::MAX; LANES], [i64::MIN; LANES]);
    for i in 0..SAMPLES {
        let four: &[u64; 4] = values[i * step..][..4].try_into().unwrap();
        for (j, value) in four.iter().enumerate() {
            // Neighbors are often like each other, and go to different lanes.
            let (lane, value) = (i % 2 * 4 + j, (value ^ FLIP) as i64);
            low[lane] = low[lane].min(value);
            high[lane] = high[lane].max(value);
        }
    }
    // Less than half of the lanes have a value that is far from the others.
    low.sort_unstable();
    high.sort_unstable();
    (
        low[LANES / 2 - 1] as u64 ^ FLIP,
        high[LANES / 2] as u64 ^ FLIP,
    )
}

/// The smallest and the largest one of the values that are in this range, of which there are some.
#[inline(never)]
pub fn min_max_within(values: &[u64], range: (u64, u64)) -> (u64, u64) {
    let (first, last) = ((range.0 ^ FLIP) as i64, (range.1 ^ FLIP) as i64);
    let (mut min, mut max) = (i64::MAX, i64::MIN);
    for value in values {
        let value = (value ^ FLIP) as i64;
        min = min.min(if value < first { i64::MAX } else { value });
        max = max.max(if value > last { i64::MIN } else { value });
    }
    (min as u64 ^ FLIP, max as u64 ^ FLIP)
}

/// Replaces values by their distance from a base, but at most `limit`, and adds the places of those
/// that are at least that far from it to a bitmap.
#[inline(never)]
pub fn cut_off(values: &mut [u64], base: u64, limit: u64, outside: &mut [u64]) {
    debug_assert!(64 * outside.len() >= values.len());
    // Without these instructions, all are left.
    #[allow(unused_mut, unused_assignments)]
    let mut num_done = 0;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: the values exist.
    unsafe {
        let flip = _mm256_set1_epi64x(FLIP as i64);
        let base = _mm256_set1_epi64x(base as i64);
        let limits = _mm256_set1_epi64x(limit as i64);
        let inside = _mm256_xor_si256(limits, flip);
        for (i, sixteen) in values.chunks_exact_mut(16).enumerate() {
            let mut bits = 0u64;
            for lane in 0..4 {
                let to = sixteen.as_mut_ptr().add(4 * lane).cast::<__m256i>();
                let delta = _mm256_sub_epi64(_mm256_loadu_si256(to), base);
                let is_inside = _mm256_cmpgt_epi64(inside, _mm256_xor_si256(delta, flip));
                _mm256_storeu_si256(to, _mm256_blendv_epi8(limits, delta, is_inside));
                let is_inside = _mm256_movemask_pd(_mm256_castsi256_pd(is_inside));
                bits |= (is_inside as u64 ^ 15) << (4 * lane);
            }
            outside[i / 4] |= bits << (16 * (i % 4));
        }
        num_done = values.len() & !15;
    }
    for (i, value) in values.iter_mut().enumerate().skip(num_done) {
        let delta = value.wrapping_sub(base);
        outside[i / 64] |= ((delta >= limit) as u64) << (i % 64);
        *value = delta.min(limit);
    }
}

/// Divides the distance of values from a base by `odd << shift`. The quotients have to be less than
/// 2^32, and so does `odd`. Returns `false` and leaves the values as they are if one is no multiple.
///
/// `inverse` is that of `odd`: their product is one, without the bits above the lowest 32.
#[inline(never)]
pub fn divide_exactly(values: &mut [u64], base: u64, odd: u32, shift: u32, inverse: u32) -> bool {
    const LOW: u64 = u32::MAX as u64;
    // The quotient is right if the product is. The bits that are shifted out are compared on their
    // own, as a shifted product would lose its highest bits: if `shift` is large, any number would
    // pass as a multiple, with a quotient that is too large for its range.
    let rest = (1u64 << shift) - 1;
    let divide = |value: u64| {
        let distance = value.wrapping_sub(base);
        let shifted = distance >> shift;
        let quotient = (shifted as u32).wrapping_mul(inverse) as u64;
        let product = (quotient & LOW).wrapping_mul(odd as u64);
        (quotient, (product ^ shifted) | (distance & rest))
    };
    for done in (0..values.len()).step_by(128) {
        let end = (done + 128).min(values.len());
        let mut wrong = 0;
        for value in &values[done..end] {
            wrong |= divide(*value).1;
        }
        if wrong != 0 {
            for value in &mut values[..done] {
                *value = (*value * odd as u64).wrapping_shl(shift).wrapping_add(base);
            }
            return false;
        }
        for value in &mut values[done..end] {
            *value = divide(*value).0;
        }
    }
    true
}

/// Adds the places of values that differ from the one before them to a bitmap. The first is one.
#[inline(never)]
pub fn find_changes(values: &[u64], changes: &mut [u64]) {
    debug_assert!(64 * changes.len() >= values.len());
    changes[0] |= 1;
    // Without these instructions, all are left.
    #[allow(unused_mut, unused_assignments)]
    let mut num_done = 1;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: the values exist.
    unsafe {
        while num_done + 16 <= values.len() {
            let mut bits = 0u64;
            for lane in 0..4 {
                let from = values.as_ptr().add(num_done + 4 * lane);
                let value = _mm256_loadu_si256(from.cast());
                let before = _mm256_loadu_si256(from.sub(1).cast());
                let is_equal = _mm256_castsi256_pd(_mm256_cmpeq_epi64(value, before));
                bits |= (_mm256_movemask_pd(is_equal) as u64 ^ 15) << (4 * lane);
            }
            let (word, bit) = (num_done / 64, num_done % 64);
            changes[word] |= bits << bit;
            if bit > 48 {
                changes[word + 1] |= bits >> (64 - bit);
            }
            num_done += 16;
        }
    }
    for i in num_done..values.len() {
        changes[i / 64] |= ((values[i] != values[i - 1]) as u64) << (i % 64);
    }
}

/// The widths that [`count_from`] tries.
pub const WIDTHS: usize = 8;

/// Counts the values whose distance from a base is at least each of some limits. Of only every fourth
/// value if there are many. Returns the number of those too.
#[inline(never)]
pub fn count_from(values: &[u64], base: u64, limits: [u64; WIDTHS]) -> ([u64; WIDTHS], usize) {
    let limits = limits.map(|limit| (limit ^ FLIP) as i64);
    let mut counts = [0u64; WIDTHS];
    let mut num_values = 0;
    for values in values.chunks(64) {
        let values = &values[..values.len().min(16)];
        num_values += values.len();
        for value in values {
            let delta = (value.wrapping_sub(base) ^ FLIP) as i64;
            for (count, limit) in counts.iter_mut().zip(&limits) {
                *count += (delta >= *limit) as u64;
            }
        }
    }
    (counts, num_values)
}

/// What is done with the values when they are unpacked.
pub trait Map: Copy {
    fn one(self, value: u64) -> u64;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe fn four(self, values: __m256i) -> __m256i;
}

/// Adds a number.
#[derive(Clone, Copy)]
pub struct Add(pub u64);

/// Adds the product with a factor, which is `odd << shift`. Values have to be less than 2^32.
#[derive(Clone, Copy)]
pub struct AddProduct {
    pub base: u64,
    pub odd: u32,
    pub shift: u32,
}

/// Multiplies the lower halves.
///
/// For the function that does this, the compiler uses two instructions more if it cannot see that the
/// upper halves of a factor are zero, such as in loops.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn multiply_halves(a: __m256i, b: __m256i) -> __m256i {
    let product;
    unsafe {
        std::arch::asm!(
            "vpmuludq {product}, {a}, {b}",
            product = lateout(ymm_reg) product,
            a = in(ymm_reg) a,
            b = in(ymm_reg) b,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
    product
}

/// From integers to floats.
#[derive(Clone, Copy)]
pub struct Decimal {
    /// Is added to the integer. The result has the bits of an integer plus [`INTEGER_OFFSET`].
    pub offset: u64,
    pub factor: f64,
    /// `1 / factor`.
    pub inverse: f64,
}

/// The sum of this and an integer of up to 51 bits has the integer in its last bits.
pub const INTEGER_OFFSET: f64 = (3u64 << 51) as f64;

/// Divides by a power of ten, without the slow instruction that divides.
///
/// The remainder of a product with the inverse is exact with one instruction for two operations, and
/// corrects the last digit. This rounds like a division, except perhaps for a few numbers, which is
/// checked when they are compressed.
#[inline(always)]
pub fn divide(number: f64, factor: f64, inverse: f64) -> f64 {
    let quotient = number * inverse;
    let remainder = quotient.mul_add(-factor, number);
    remainder.mul_add(inverse, quotient)
}

impl Map for Add {
    #[inline(always)]
    fn one(self, value: u64) -> u64 {
        value.wrapping_add(self.0)
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn four(self, values: __m256i) -> __m256i {
        unsafe { _mm256_add_epi64(values, _mm256_set1_epi64x(self.0 as i64)) }
    }
}

impl Map for AddProduct {
    #[inline(always)]
    fn one(self, value: u64) -> u64 {
        let product = value.wrapping_mul(self.odd as u64) << self.shift;
        self.base.wrapping_add(product)
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn four(self, values: __m256i) -> __m256i {
        unsafe {
            let product = multiply_halves(values, _mm256_set1_epi64x(self.odd as i64));
            let product = _mm256_sll_epi64(product, _mm_cvtsi64_si128(self.shift as i64));
            _mm256_add_epi64(product, _mm256_set1_epi64x(self.base as i64))
        }
    }
}

impl Map for Decimal {
    #[inline(always)]
    fn one(self, value: u64) -> u64 {
        let number = f64::from_bits(value.wrapping_add(self.offset)) - INTEGER_OFFSET;
        divide(number, self.factor, self.inverse).to_bits()
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn four(self, values: __m256i) -> __m256i {
        unsafe {
            let sum = _mm256_add_epi64(values, _mm256_set1_epi64x(self.offset as i64));
            let number = _mm256_sub_pd(_mm256_castsi256_pd(sum), _mm256_set1_pd(INTEGER_OFFSET));
            let inverse = _mm256_set1_pd(self.inverse);
            let quotient = _mm256_mul_pd(number, inverse);
            let remainder = _mm256_fnmadd_pd(quotient, _mm256_set1_pd(self.factor), number);
            _mm256_castpd_si256(_mm256_fmadd_pd(remainder, inverse, quotient))
        }
    }
}

/// As [`AddProduct`], or the difference if `flip` has all bits.
#[derive(Clone, Copy)]
pub struct Steps {
    /// With all bits flipped for the difference.
    pub base: u64,
    pub odd: u32,
    pub shift: u32,
    pub flip: u64,
}

impl Map for Steps {
    #[inline(always)]
    fn one(self, value: u64) -> u64 {
        let product = value.wrapping_mul(self.odd as u64) << self.shift;
        self.base.wrapping_add(product) ^ self.flip
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn four(self, values: __m256i) -> __m256i {
        unsafe {
            let product = multiply_halves(values, _mm256_set1_epi64x(self.odd as i64));
            let product = _mm256_sll_epi64(product, _mm_cvtsi64_si128(self.shift as i64));
            let sum = _mm256_add_epi64(product, _mm256_set1_epi64x(self.base as i64));
            _mm256_xor_si256(sum, _mm256_set1_epi64x(self.flip as i64))
        }
    }
}

/// From integers to floats that are close to them, as the lowest bits tell.
#[derive(Clone, Copy)]
pub struct NearDecimal {
    /// Is added to the value.
    pub base: u64,
    pub num_bits: u32,
    /// Has the offset of the integers.
    pub decimal: Decimal,
}

impl Map for NearDecimal {
    #[inline(always)]
    fn one(self, value: u64) -> u64 {
        let value = value.wrapping_add(self.base);
        let distance =
            (value & mask(self.num_bits as usize)).wrapping_sub(1 << (self.num_bits - 1));
        self.decimal
            .one(value >> self.num_bits)
            .wrapping_add(distance)
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn four(self, values: __m256i) -> __m256i {
        unsafe {
            let values = _mm256_add_epi64(values, _mm256_set1_epi64x(self.base as i64));
            let num_bits = _mm_cvtsi64_si128(self.num_bits as i64);
            let integers = self.decimal.four(_mm256_srl_epi64(values, num_bits));
            let low = _mm256_set1_epi64x(mask(self.num_bits as usize) as i64);
            let half = _mm256_set1_epi64x(1 << (self.num_bits - 1));
            let distance = _mm256_sub_epi64(_mm256_and_si256(values, low), half);
            _mm256_add_epi64(integers, distance)
        }
    }
}

/// How to unpack eight values of a width: the bytes of each, and the bits to shift them by.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[repr(C, align(32))]
struct Places {
    bytes: [[u8; 32]; 2],
    shifts: [[u64; 4]; 2],
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
static PLACES: [Places; MAX_BITS + 1] = {
    const EMPTY: Places = Places {
        bytes: [[0; 32]; 2],
        shifts: [[0; 4]; 2],
    };
    let mut all = [EMPTY; MAX_BITS + 1];
    let mut num_bits = 0;
    while num_bits <= MAX_BITS {
        let mut i = 0;
        while i < 8 {
            let bit = i * num_bits;
            // Two values are in the sixteen bytes from the first byte of the first one on.
            let first_byte = (i & !1) * num_bits / 8;
            let mut byte = 0;
            while byte < 8 {
                all[num_bits].bytes[i / 4][i % 4 * 8 + byte] = (bit / 8 - first_byte + byte) as u8;
                byte += 1;
            }
            all[num_bits].shifts[i / 4][i % 4] = (bit % 8) as u64;
            i += 1;
        }
        num_bits += 1;
    }
    all
};

/// Unpacks values from the first one on, and maps them.
///
/// # Safety
/// `packed` needs [`PADDING`] bytes after the values, and `out` room for a multiple of eight values.
#[inline(never)]
pub unsafe fn unpack<M: Map>(
    packed: *const u8,
    num_bits: usize,
    len: usize,
    map: M,
    out: *mut u64,
) {
    if num_bits == 0 {
        let value = map.one(0);
        // SAFETY: there is room for these.
        unsafe { std::slice::from_raw_parts_mut(out, len) }.fill(value);
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if num_bits <= MAX_BITS {
        unsafe {
            let places = &PLACES[num_bits];
            let mask = _mm256_set1_epi64x(mask(num_bits) as i64);
            let load = |i: usize| {
                let bytes = _mm256_load_si256(places.bytes[i].as_ptr().cast());
                (bytes, _mm256_load_si256(places.shifts[i].as_ptr().cast()))
            };
            let (first, second) = (load(0), load(1));
            // The bytes that every second value starts in.
            let [b2, b4, b6] = [2, 4, 6].map(|i| i * num_bits / 8);
            let four = |low: *const u8, high: *const u8, (bytes, shifts): (__m256i, __m256i)| {
                let packed = _mm256_loadu2_m128i(high.cast(), low.cast());
                let values = _mm256_srlv_epi64(_mm256_shuffle_epi8(packed, bytes), shifts);
                map.four(_mm256_and_si256(values, mask))
            };
            let mut from = packed;
            let mut to = out.cast::<__m256i>();
            for _ in 0..len / 8 {
                _mm256_storeu_si256(to, four(from, from.add(b2), first));
                _mm256_storeu_si256(to.add(1), four(from.add(b4), from.add(b6), second));
                from = from.add(num_bits);
                to = to.add(2);
            }
            // The bytes of four more values can be more than the padding.
            if !len.is_multiple_of(8) {
                _mm256_storeu_si256(to, four(from, from.add(b2), first));
            }
            if len % 8 > 4 {
                _mm256_storeu_si256(to.add(1), four(from.add(b4), from.add(b6), second));
            }
        }
        return;
    }
    for i in 0..len {
        // SAFETY: the caller checks the bounds.
        unsafe { out.add(i).write(map.one(get(packed, num_bits, i))) };
    }
}

/// How to unpack eight values of up to 25 bits, each of which is in four bytes.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[repr(C, align(32))]
struct HalfPlaces {
    bytes: [u8; 32],
    shifts: [u32; 8],
}

/// The most bits with which any value is in the four bytes from the one on that it starts in.
pub const MAX_HALF_BITS: usize = 25;

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
static HALF_PLACES: [HalfPlaces; MAX_HALF_BITS + 1] = {
    const EMPTY: HalfPlaces = HalfPlaces {
        bytes: [0; 32],
        shifts: [0; 8],
    };
    let mut all = [EMPTY; MAX_HALF_BITS + 1];
    let mut num_bits = 0;
    while num_bits <= MAX_HALF_BITS {
        let mut i = 0;
        while i < 8 {
            let bit = i * num_bits;
            let first_byte = (i & !3) * num_bits / 8;
            let mut byte = 0;
            while byte < 4 {
                all[num_bits].bytes[i * 4 + byte] = (bit / 8 - first_byte + byte) as u8;
                byte += 1;
            }
            all[num_bits].shifts[i] = (bit % 8) as u32;
            i += 1;
        }
        num_bits += 1;
    }
    all
};

/// Unpacks values of up to [`MAX_HALF_BITS`] bits and adds the base.
///
/// # Safety
/// As for [`unpack`].
#[inline(never)]
pub unsafe fn unpack_halves(
    packed: *const u8,
    num_bits: usize,
    len: usize,
    base: u32,
    out: *mut u32,
) {
    debug_assert!(num_bits <= MAX_HALF_BITS);
    if num_bits == 0 {
        // SAFETY: there is room for these.
        unsafe { std::slice::from_raw_parts_mut(out, len) }.fill(base);
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        let places = &HALF_PLACES[num_bits];
        let bytes = _mm256_load_si256(places.bytes.as_ptr().cast());
        let shifts = _mm256_load_si256(places.shifts.as_ptr().cast());
        let mask = _mm256_set1_epi32(mask(num_bits) as i32);
        let base = _mm256_set1_epi32(base as i32);
        let mut from = packed;
        for i in 0..len.div_ceil(8) {
            let high = from.add(4 * num_bits / 8);
            let packed = _mm256_loadu2_m128i(high.cast(), from.cast());
            let values = _mm256_srlv_epi32(_mm256_shuffle_epi8(packed, bytes), shifts);
            let values = _mm256_add_epi32(_mm256_and_si256(values, mask), base);
            _mm256_storeu_si256(out.add(8 * i).cast(), values);
            from = from.add(num_bits);
        }
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..len {
        // SAFETY: the caller checks the bounds.
        unsafe {
            out.add(i)
                .write((get(packed, num_bits, i) as u32).wrapping_add(base))
        };
    }
}

/// Places of ones in a byte.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
static ONES: [[u8; 8]; 256] = {
    let mut all = [[0; 8]; 256];
    let mut byte = 0;
    while byte < 256 {
        let (mut bit, mut i) = (0, 0);
        while bit < 8 {
            if byte >> bit & 1 == 1 {
                // Without those that are ones.
                all[byte][i] = (bit - i) as u8;
                i += 1;
            }
            bit += 1;
        }
        byte += 1;
    }
    all
};

/// For every one in a bitmap, the number of zeros before it.
///
/// There can be [`BLOCK`] ones.
#[inline(never)]
pub fn zeros_before_ones(bitmap: &[u64], out: &mut [u16; BLOCK + 8]) {
    let num_ones: u32 = bitmap.iter().map(|word| word.count_ones()).sum();
    assert!(num_ones as usize <= BLOCK);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: eight are written from a place on that is at most the number of ones.
    unsafe {
        let mut to = out.as_mut_ptr();
        let mut zeros = 0;
        for word in bitmap {
            // The start of the next word does not wait for the bytes of this one, so the processor can
            // work on several words at the same time.
            let (mut to_byte, mut zeros_byte) = (to, zeros as i16);
            for byte in word.to_le_bytes() {
                let places = ONES[byte as usize].as_ptr().cast();
                let places = _mm_cvtepu8_epi16(_mm_loadl_epi64(places));
                let sum = _mm_add_epi16(places, _mm_set1_epi16(zeros_byte));
                _mm_storeu_si128(to_byte.cast(), sum);
                let ones = byte.count_ones();
                to_byte = to_byte.add(ones as usize);
                zeros_byte += 8 - ones as i16;
            }
            let ones = word.count_ones();
            to = to.add(ones as usize);
            zeros += 64 - ones as i32;
        }
        return;
    }
    #[allow(unreachable_code)]
    {
        let mut i = 0;
        super::ints::for_each_one(bitmap.iter().copied(), |position| {
            out[i] = (position - i) as u16;
            i += 1;
        });
    }
}

/// Puts the upper bits of steps, which are above the `low_bits` that are in `values`, and maps them.
#[inline(always)]
pub fn add_steps<M: Map>(values: &mut [u64], upper: &[u16; BLOCK + 8], low_bits: usize, map: M) {
    assert!(values.len() <= BLOCK);
    // Without these instructions, all are left.
    #[allow(unused_mut, unused_assignments)]
    let mut num_done = 0;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: the values exist.
    unsafe {
        let low_bits = _mm_cvtsi64_si128(low_bits as i64);
        for i in (0..values.len() & !3).step_by(4) {
            let upper = _mm256_cvtepu16_epi64(_mm_loadl_epi64(upper.as_ptr().add(i).cast()));
            let to = values.as_mut_ptr().add(i).cast::<__m256i>();
            let upper = _mm256_sll_epi64(upper, low_bits);
            let value = _mm256_or_si256(upper, _mm256_loadu_si256(to));
            _mm256_storeu_si256(to, map.four(value));
        }
        num_done = values.len() & !3;
    }
    for (value, upper) in values.iter_mut().zip(upper).skip(num_done) {
        *value = map.one((*upper as u64) << low_bits | *value);
    }
}

/// Adds the height of a line, or subtracts it if `down`, and adds a base. The line goes up by
/// `slope >> shift` per value, and not by more than 2^50 in all.
#[inline(always)]
pub fn add_line(values: &mut [u64], slope: i64, shift: u32, base: u64, down: bool) {
    // Only bits of unsigned integers can be shifted, so a multiple of the shift makes them positive.
    const LIFT: u64 = 1 << 62;
    let base = match down {
        true => base.wrapping_add(LIFT >> shift),
        false => base.wrapping_sub(LIFT >> shift),
    };
    let height = |i: usize| LIFT.wrapping_add((slope as u64).wrapping_mul(i as u64));
    // Without these instructions, all are left.
    #[allow(unused_mut, unused_assignments)]
    let mut num_done = 0;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: the values exist.
    unsafe {
        let set = |value: u64| _mm256_set1_epi64x(value as i64);
        let first = [0, 1, 2, 3].map(|i| height(i) as i64);
        let first = _mm256_setr_epi64x(first[0], first[1], first[2], first[3]);
        let four = set((slope as u64).wrapping_mul(4));
        let mut heights = [first, _mm256_add_epi64(first, four)];
        let (base, eight) = (set(base), _mm256_slli_epi64::<1>(four));
        let shift = _mm_cvtsi64_si128(shift as i64);
        for values in values.chunks_exact_mut(8) {
            for (i, height) in heights.iter_mut().enumerate() {
                let to = values.as_mut_ptr().add(4 * i).cast::<__m256i>();
                let value = _mm256_add_epi64(_mm256_loadu_si256(to), base);
                let lifted = _mm256_srl_epi64(*height, shift);
                let value = match down {
                    true => _mm256_sub_epi64(value, lifted),
                    false => _mm256_add_epi64(value, lifted),
                };
                _mm256_storeu_si256(to, value);
                *height = _mm256_add_epi64(*height, eight);
            }
        }
        num_done = values.len() & !7;
    }
    for (i, value) in values.iter_mut().enumerate().skip(num_done) {
        let height = height(i) >> shift;
        *value = value.wrapping_add(base);
        *value = match down {
            true => value.wrapping_sub(height),
            false => value.wrapping_add(height),
        };
    }
}

/// Which of the values from a place on are four values, by the bits that tell whether a new run starts
/// there. As halves of values.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
static RUNS: [[u32; 8]; 16] = {
    let mut all = [[0; 8]; 16];
    let mut bits = 0;
    while bits < 16 {
        let (mut i, mut run) = (0, 0);
        while i < 4 {
            // The place is that of the first of them.
            run += if i > 0 { (bits >> i & 1) as u32 } else { 0 };
            all[bits][2 * i] = 2 * run;
            all[bits][2 * i + 1] = 2 * run + 1;
            i += 1;
        }
        bits += 1;
    }
    all
};

/// Repeats the value of every run up to the start of the next one, until there are `len` values. The
/// bitmap has the starts, the first of which is the first bit.
///
/// # Safety
/// `runs` needs a value for every one and three more, and `out` room for three values more.
#[inline(never)]
pub unsafe fn repeat_runs(bitmap: &[u64], runs: *const u64, len: usize, out: *mut u64) {
    debug_assert!(bitmap[0] & 1 == 1 && len <= 64 * bitmap.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        // That of the last run, so that it is never before the first one.
        let mut run_of_word = runs.wrapping_sub(1);
        let mut to = out.cast::<__m256i>();
        for (i, word) in bitmap.iter().enumerate() {
            // As in `zeros_before_ones`.
            let mut run = run_of_word;
            run_of_word = run_of_word.wrapping_add(word.count_ones() as usize);
            let mut word = *word;
            for _ in 0..(len - 64 * i).min(64).div_ceil(4) {
                let bits = word as usize & 15;
                run = run.wrapping_add(bits & 1);
                let places = _mm256_loadu_si256(RUNS[bits].as_ptr().cast());
                let values = _mm256_loadu_si256(run.cast());
                _mm256_storeu_si256(to, _mm256_permutevar8x32_epi32(values, places));
                run = run.add((bits >> 1).count_ones() as usize);
                to = to.add(1);
                word >>= 4;
            }
        }
        return;
    }
    #[allow(unreachable_code)]
    unsafe {
        let mut run = runs.wrapping_sub(1);
        for (i, word) in bitmap.iter().enumerate() {
            for bit in 0..(len - 64 * i).min(64) {
                run = run.wrapping_add((word >> bit & 1) as usize);
                out.add(64 * i + bit).write(run.read());
            }
        }
    }
}

/// Returns the value, which is always computed. Otherwise the compiler can add a branch, so that it is
/// only if needed.
#[inline(always)]
pub fn always(mut value: u32) -> u32 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: this does nothing.
    unsafe {
        std::arch::asm!("/* {0:e} */", inout(reg) value, options(nomem, nostack, preserves_flags));
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: as above.
    unsafe {
        std::arch::asm!("/* {0:w} */", inout(reg) value, options(nomem, nostack, preserves_flags));
    }
    value
}
