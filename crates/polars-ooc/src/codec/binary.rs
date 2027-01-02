//! Columns of strings or binary values.

use std::hash::BuildHasher;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use polars_arrow::array::{Array, BinaryViewArray, View};
use polars_arrow::bitmap::Bitmap;
use polars_arrow::datatypes::ArrowDataType;
use polars_buffer::Buffer;
use polars_utils::aliases::PlRandomState;
use polars_utils::hashing::folded_multiply;
use polars_utils::mem::prefetch::prefetch_l1;

use super::bits::CompressedBits;
use super::hex::Hex;
use super::ints::Ints;
use super::rows::{PREFETCH_VALUE, Prefetch, RowRef, Rows, Split, for_each_run, for_each_single};
use super::simd::always;
use super::template::Template;
use super::tokens::{Encoder, MAX_TOKEN, Sample, Tokens};

const WORD: usize = size_of::<u64>();
/// The rows that tell whether values repeat.
const SAMPLE: usize = 1024;
/// Compressing less is not worth a table of tokens.
const MIN_TOKENS_BYTES: usize = 16 * 1024;

/// Strings or binary values.
pub struct CompressedBinary {
    len: usize,
    /// The bytes that a value has in a buffer on average, if it is not one of a dictionary with views.
    mean_len: f32,
    pub(super) values: Values,
    validity: Option<CompressedBits>,
}

pub(super) enum Values {
    /// Numbers of the values in a dictionary.
    Dictionary(Ints, Dictionary),
    /// Values that are the same except for some digits.
    Numbers(Arc<Template>, Ints),
    /// Values that are the same except for some hexadecimal digits.
    Hex(Hex, Vec<u8>),
    /// Where every value starts and the last one ends, in tokens or in bytes.
    Tokens(Ints, Vec<u8>, Arc<Tokens>),
    Bytes(Ints, Vec<u8>),
}

#[derive(Clone)]
pub(super) enum Dictionary {
    Views(BinaryViewArray),
    /// If it is large.
    Compressed(Arc<CompressedBinary>),
}

impl Prefetch for Values {
    #[inline(always)]
    fn prefetch_place(&self, i: usize) {
        match self {
            Self::Dictionary(ints, _)
            | Self::Numbers(_, ints)
            | Self::Tokens(ints, _, _)
            | Self::Bytes(ints, _) => ints.prefetch_place(i),
            Self::Hex(..) => {},
        }
    }

    #[inline(always)]
    unsafe fn prefetch_value(&self, i: usize) {
        match self {
            Self::Dictionary(ints, _)
            | Self::Numbers(_, ints)
            | Self::Tokens(ints, _, _)
            | Self::Bytes(ints, _) => unsafe { ints.prefetch_value(i) },
            Self::Hex(hex, packed) => hex.prefetch(packed, i),
        }
    }
}

/// Tokens for the values of several blocks.
///
/// To find them takes as long as to compress some megabytes of values. So others are only searched for
/// if the values are much harder to compress with these than those were that they were found for, such
/// as times in the order of the rows, of which each block has later ones.
#[derive(Default)]
pub struct SharedTokens {
    state: Mutex<TokensState>,
    /// Held while tokens are searched in a sample of several blocks.
    search: Mutex<()>,
}

/// Blocks with so many bytes get tokens of their own if it is worth it.
const MIN_LARGE_BYTES: usize = 1 << 20;
/// The bytes of a sample that are enough to find tokens that are good for all values. Every text column
/// of a table can have such a sample of its first blocks.
const WANTED_BYTES: usize = 1 << 17;

#[derive(Default)]
struct TokensState {
    found: Option<Arc<FoundTokens>>,
    /// The bytes of codes for a byte of the values that the tokens were found for.
    ratio: f64,
    /// Values of small blocks to find better tokens in, if these are wanted once there are so many
    /// bytes.
    sample: Sample,
    wanted: Option<usize>,
    /// The bytes of codes that small blocks took since the tokens were found, beyond those that the
    /// ratio tells.
    excess: f64,
    /// How often in a row it was no use to find others in the sample.
    num_useless: u32,
    /// How many large blocks got tokens of their own.
    num_own: u32,
}

struct FoundTokens {
    encoder: KeptEncoder,
    tokens: Arc<Tokens>,
}

/// The encoder for some tokens. It takes up more than they do, so only some are kept. Others are made
/// from the tokens whenever they are needed, which takes as long as to compress some hundred rows.
struct KeptEncoder(Option<Arc<Encoder>>);

/// How many there are in the process. Tables can have thousands of columns.
static NUM_KEPT: AtomicUsize = AtomicUsize::new(0);
const MAX_KEPT: usize = 32;

impl KeptEncoder {
    fn new(encoder: Arc<Encoder>) -> Self {
        let is_kept = NUM_KEPT.fetch_add(1, Ordering::Relaxed) < MAX_KEPT;
        if !is_kept {
            NUM_KEPT.fetch_sub(1, Ordering::Relaxed);
        }
        Self(is_kept.then_some(encoder))
    }
}

impl Drop for KeptEncoder {
    fn drop(&mut self) {
        if self.0.is_some() {
            NUM_KEPT.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl FoundTokens {
    fn new(encoder: Arc<Encoder>) -> Arc<Self> {
        Arc::new(Self {
            tokens: Arc::new(encoder.tokens()),
            encoder: KeptEncoder::new(encoder),
        })
    }

    fn encoder(&self) -> Arc<Encoder> {
        let kept = self.encoder.0.clone();
        kept.unwrap_or_else(|| Arc::new(Encoder::of_tokens(&self.tokens)))
    }
}

/// The bytes of codes for a byte of these values.
fn ratio_of(encoder: &Encoder, sample: &Sample) -> f64 {
    let value = |i: usize| sample.value(i);
    let (_, codes) = encoder.encode(value, sample.num_values());
    codes.len() as f64 / sample.num_bytes().max(1) as f64
}

/// Where the values start, their codes and the tokens.
type Encoded = (Vec<u32>, Vec<u8>, Arc<Tokens>);

impl SharedTokens {
    fn encode<'a>(
        &self,
        value: impl Fn(usize) -> &'a [u8],
        num_values: usize,
        num_bytes: usize,
    ) -> Encoded {
        let found = self.found().unwrap_or_else(|| {
            // Other threads wait for the first tokens.
            let _search = self.search.lock().unwrap();
            self.found().unwrap_or_else(|| {
                let sample = Sample::new(&value, num_values, num_bytes);
                let encoder = Arc::new(Encoder::find(&sample, num_bytes));
                let ratio = ratio_of(&encoder, &Sample::to_check(&value, num_values, num_bytes));
                // Those from few values are not the best for others.
                let wanted = (4 * sample.num_bytes()).min(WANTED_BYTES);
                let found = FoundTokens::new(encoder);
                *self.state.lock().unwrap() = TokensState {
                    found: Some(found.clone()),
                    ratio,
                    wanted: (sample.num_bytes() < wanted).then_some(wanted),
                    ..Default::default()
                };
                (found, ratio)
            })
        });
        if num_bytes >= MIN_LARGE_BYTES {
            self.encode_large(found, value, num_values, num_bytes)
        } else {
            self.encode_small(found, value, num_values, num_bytes)
        }
    }

    /// The tokens and the ratio for them.
    fn found(&self) -> Option<(Arc<FoundTokens>, f64)> {
        let state = self.state.lock().unwrap();
        Some((state.found.clone()?, state.ratio))
    }

    /// Looks whether the tokens fit before it compresses a block, and finds others if not.
    fn encode_large<'a>(
        &self,
        (found, ratio): (Arc<FoundTokens>, f64),
        value: impl Fn(usize) -> &'a [u8],
        num_values: usize,
        num_bytes: usize,
    ) -> Encoded {
        /// So many bytes of codes are worth a search.
        const MIN_SAVED: f64 = (1 << 18) as f64;

        let encode = |encoder: &Encoder, tokens: Arc<Tokens>| {
            let (starts, codes) = encoder.encode(&value, num_values);
            (starts, codes, tokens)
        };
        let to_check = Sample::to_check(&value, num_values, num_bytes);
        let encoder = found.encoder();
        let found_ratio = ratio_of(&encoder, &to_check);
        let saved = |ratio: f64| (found_ratio - ratio) * num_bytes as f64;
        if saved(ratio) < MIN_SAVED {
            return encode(&encoder, found.tokens.clone());
        }
        // If this is often, the tokens are for few blocks. Then it is not worth it to find the best.
        let num_own = self.state.lock().unwrap().num_own;
        let bytes_per_sampled = if num_own < 8 { 16 } else { 64 };
        let sample_bytes = num_bytes / bytes_per_sampled;
        let sample_bytes = sample_bytes.clamp(WANTED_BYTES, Sample::MAX_BYTES);
        let sample = Sample::with_bytes(&value, num_values, num_bytes, sample_bytes);
        let other = Arc::new(Encoder::find(&sample, num_bytes));
        let other_ratio = ratio_of(&other, &to_check);
        if saved(other_ratio) < MIN_SAVED / 2.0 {
            // The values are harder to compress with any tokens.
            let mut state = self.state.lock().unwrap();
            if state.is_found(&found) {
                state.ratio = state.ratio.max(found_ratio);
            }
            drop(state);
            return encode(&encoder, found.tokens.clone());
        }
        let found = FoundTokens::new(other.clone());
        *self.state.lock().unwrap() = TokensState {
            found: Some(found.clone()),
            ratio: other_ratio,
            num_own: num_own + 1,
            ..Default::default()
        };
        encode(&other, found.tokens.clone())
    }

    /// Finds others in a sample of several blocks, once these take much more than they should.
    fn encode_small<'a>(
        &self,
        (found, ratio): (Arc<FoundTokens>, f64),
        value: impl Fn(usize) -> &'a [u8],
        num_values: usize,
        num_bytes: usize,
    ) -> Encoded {
        /// So many bytes of codes are worth a search. Twice as many after each that was of no use, as
        /// the values may be harder to compress.
        const MAX_EXCESS: usize = 1 << 19;
        /// A sample has one of so many bytes, which is much less than the codes of all of them.
        const BYTES_PER_SAMPLED: usize = 32;
        /// How many of the codes have to remain for a search to have been of use. The sample is a bit
        /// easier to compress with the tokens from it than other values are.
        const USEFUL: f64 = 0.95;

        let encoder = found.encoder();
        let (starts, codes) = encoder.encode(&value, num_values);
        let encoded = (starts, codes, found.tokens.clone());

        let sample = |bytes: usize| Sample::with_bytes(&value, num_values, num_bytes, bytes);
        let (mut sample, num_useless) = {
            let mut state = self.state.lock().unwrap();
            if !state.is_found(&found) {
                return encoded;
            }
            state.excess += encoded.1.len() as f64 - ratio * num_bytes as f64;
            state.excess = state.excess.max(0.0);
            let is_due = match state.wanted {
                Some(wanted) => {
                    state.sample.add(&sample(num_bytes.min(WANTED_BYTES / 2)));
                    state.sample.num_bytes() >= wanted
                },
                None => {
                    // Of all values since the last search, and more of the latest ones. So the tokens
                    // are those that occur all the time, and not only in some of the blocks.
                    state.sample.add(&sample(num_bytes / BYTES_PER_SAMPLED));
                    if state.sample.num_bytes() > 2 * WANTED_BYTES {
                        state.sample.halve();
                    }
                    let max_excess = MAX_EXCESS << state.num_useless.min(16);
                    state.excess >= max_excess as f64
                        && state.sample.num_bytes() >= WANTED_BYTES / 2
                },
            };
            if !is_due {
                return encoded;
            }
            (state.sample.clone(), state.num_useless)
        };
        let Ok(_search) = self.search.try_lock() else {
            return encoded;
        };
        // The next values are most like these.
        sample.add(&Sample::new(&value, num_values, num_bytes));
        let sample = sample.mixed();
        let other = Arc::new(Encoder::find(&sample, usize::MAX / 8));
        let is_useful = ratio_of(&other, &sample) < USEFUL * ratio_of(&encoder, &sample);
        let to_check = Sample::to_check(&value, num_values, num_bytes);
        let (ratio, other_ratio) = (ratio_of(&encoder, &to_check), ratio_of(&other, &to_check));
        let is_better = other_ratio < ratio;
        let mut state = self.state.lock().unwrap();
        if state.is_found(&found) {
            *state = TokensState {
                found: Some(if is_better {
                    FoundTokens::new(other)
                } else {
                    found
                }),
                ratio: ratio.min(other_ratio),
                num_useless: if is_useful { 0 } else { num_useless + 1 },
                sample: std::mem::take(&mut state.sample),
                ..Default::default()
            };
        }
        encoded
    }
}

impl TokensState {
    fn is_found(&self, found: &Arc<FoundTokens>) -> bool {
        self.found
            .as_ref()
            .is_some_and(|other| Arc::ptr_eq(other, found))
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

/// Four words that have all bytes of a value with 8 to 32 of them.
#[inline(always)]
fn words_of(value: &[u8]) -> Option<[u64; 4]> {
    let len = value.len();
    if !(WORD..=4 * WORD).contains(&len) {
        return None;
    }
    let word = |at: usize| u64::from_le_bytes(value[at..at + WORD].try_into().unwrap());
    let last = len - WORD;
    Some([
        word(0),
        word(WORD.min(last)),
        word(last.saturating_sub(WORD)),
        word(last),
    ])
}

#[inline(always)]
fn hash_words(first: u64, second: u64) -> u64 {
    folded_multiply(
        first ^ 0x9E37_79B9_7F4A_7C15,
        second ^ 0xC2B2_AE3D_27D4_EB4F,
    )
}

/// For a view that has the whole value.
#[inline(always)]
fn hash_short(view: &View) -> u64 {
    let bits = view.as_u128();
    hash_words(bits as u64, (bits >> 64) as u64)
}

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
    unsafe fn hash(&self, view: &View) -> u64 {
        if view.is_inline() {
            return hash_short(view);
        }
        // SAFETY: as the caller ensures.
        let value = unsafe { view.get_slice_unchecked(self.array.data_buffers()) };
        match words_of(value) {
            Some([a, b, c, d]) => hash_words(hash_words(a, b) ^ c, d),
            None => self.random_state.hash_one(value),
        }
    }

    /// The number of a value.
    ///
    /// # Safety
    /// The view must be from the array.
    #[inline(always)]
    unsafe fn insert(&mut self, view: View) -> u32 {
        if !view.is_inline() {
            return unsafe { self.insert_long(view) };
        }
        let is_equal = |other: &View| view.as_u128() == other.as_u128();
        unsafe { self.find_or_push(view, hash_short(&view), is_equal) }
    }

    /// As [`insert`](Self::insert), for a value that is in a buffer. Not inlined, as the code for short
    /// values is faster without it.
    ///
    /// # Safety
    /// The view must be from the array.
    #[inline(never)]
    unsafe fn insert_long(&mut self, view: View) -> u32 {
        // SAFETY: as the caller ensures, and all values that were added are from the array as well.
        unsafe {
            let buffers = self.array.data_buffers();
            let value = view.get_slice_unchecked(buffers);
            let words = words_of(value);
            self.find_or_push(view, self.hash(&view), |other| {
                (view.length, view.prefix) == (other.length, other.prefix) && {
                    let other = other.get_slice_unchecked(buffers);
                    match (words, words_of(other)) {
                        // One by one, as they were just written one by one.
                        (Some([a, b, c, d]), Some([e, f, g, h])) => {
                            (a ^ e) | (b ^ f) | (c ^ g) | (d ^ h) == 0
                        },
                        _ => value == other,
                    }
                }
            })
        }
    }

    /// # Safety
    /// The view must be from the array.
    #[inline(always)]
    unsafe fn find_or_push(
        &mut self,
        view: View,
        hash: u64,
        is_equal: impl Fn(&View) -> bool,
    ) -> u32 {
        let mut slot = hash as usize & (self.slots.len() - 1);
        loop {
            let number = self.slots[slot];
            if number == NO_VALUE {
                return unsafe { self.push(slot, view) };
            }
            if is_equal(&self.values[number as usize]) {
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
                let mut slot = unsafe { self.hash(view) } as usize & (self.slots.len() - 1);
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

/// How many different values there are in `len` rows, if there are so many of them in the first rows
/// and all occur about equally often.
fn expected_values(num_values: usize, num_rows: usize, len: usize) -> usize {
    if num_rows == len || num_values == num_rows {
        return if num_rows == len { num_values } else { len };
    }
    // In `rows` of `all` values.
    let different = |all: f64, rows: usize| all * (1.0 - (-(rows as f64) / all).exp());
    let (mut few, mut many) = (num_values as f64, (num_rows * num_rows) as f64);
    for _ in 0..16 {
        let all = (few * many).sqrt();
        match different(all, num_rows) < num_values as f64 {
            true => few = all,
            false => many = all,
        }
    }
    different(few, len) as usize
}

/// The bytes of a value, or none if it is null.
#[inline(always)]
fn value_of(array: &BinaryViewArray, i: usize) -> &[u8] {
    array.get(i).unwrap_or_default()
}

/// Loads the bytes of a value that is read soon, if they are not in its view. The views of rows that
/// were gathered from others point to bytes in no order.
#[inline(always)]
pub(super) fn prefetch_after(array: &BinaryViewArray, i: usize) {
    let buffers = array.data_buffers();
    if !buffers.is_empty()
        && let Some(view) = array.views().get(i + PREFETCH_VALUE)
    {
        // No branch for values that are in their view, as the processor would often guess wrong where
        // long and short ones are mixed. Loads the start of the first buffer for these.
        let mask = long_mask(view);
        if let Some(buffer) = buffers.get((view.buffer_idx & mask) as usize) {
            prefetch_l1(buffer.as_ptr().wrapping_add((view.offset & mask) as usize));
        }
    }
}

/// All bits if the value is in a buffer, and none if it is in the view.
#[inline(always)]
fn long_mask(view: &View) -> u32 {
    always((view.length > MAX_INLINE) as u32).wrapping_neg()
}

/// The view after the buffers were added to others, with this position of the first one.
#[inline(always)]
fn with_buffers_from(mut view: View, first: u32) -> View {
    view.buffer_idx = view.buffer_idx.wrapping_add(first & long_mask(&view));
    view
}

impl CompressedBinary {
    pub fn new(array: &BinaryViewArray, tokens: &SharedTokens) -> Self {
        let values =
            Self::to_dictionary(array, tokens).unwrap_or_else(|| Self::to_different(array, tokens));
        Self::of_values(values, array)
    }

    fn of_values(values: Values, array: &BinaryViewArray) -> Self {
        let mean_len = match &values {
            Values::Dictionary(_, Dictionary::Views(_)) => 0.0,
            Values::Dictionary(_, Dictionary::Compressed(dictionary)) => dictionary.mean_len,
            Values::Numbers(template, _) if template.is_inline() => 0.0,
            Values::Numbers(template, _) => template.len() as f32,
            Values::Hex(hex, _) => hex.len() as f32,
            Values::Tokens(..) | Values::Bytes(..) => {
                let lens = array.views().iter().map(|view| view.length);
                let long = lens.map(|len| if len > MAX_INLINE { len as u64 } else { 0 });
                long.sum::<u64>() as f32 / array.len().max(1) as f32
            },
        };
        Self {
            len: array.len(),
            mean_len,
            values,
            validity: CompressedBits::of_validity(array.validity()),
        }
    }

    fn to_dictionary(array: &BinaryViewArray, tokens: &SharedTokens) -> Option<Values> {
        /// The bytes of a value that take about as much as its number when they are compressed.
        const LEN: usize = 16;

        let validity = array.validity().filter(|v| v.unset_bits() > 0);
        let mut dictionary = DictionaryBuilder::new(array);
        let mut codes: Vec<u32> = Vec::with_capacity(array.len());
        let mut num_bytes = 0;
        let mut num_before = 0;
        for views in array.views().chunks(SAMPLE) {
            num_bytes += views.iter().map(|view| view.length as usize).sum::<usize>();
            let start = codes.len();
            match validity {
                None => codes.extend(views.iter().enumerate().map(|(i, view)| {
                    prefetch_after(array, start + i);
                    // SAFETY: the view is from the array.
                    unsafe { dictionary.insert(*view) }
                })),
                Some(validity) => {
                    codes.extend(views.iter().enumerate().map(|(i, view)| {
                        prefetch_after(array, start + i);
                        let is_valid = validity.get_bit(start + i);
                        // Nulls are empty.
                        let view = if is_valid { *view } else { View::default() };
                        // SAFETY: the view is from the array, or empty.
                        unsafe { dictionary.insert(view) }
                    }));
                },
            }
            let (num_rows, num_values) = (codes.len(), dictionary.values.len());
            if num_values == std::mem::replace(&mut num_before, num_values) {
                continue;
            }
            // Long values are worth a dictionary if fewer of them are the same.
            let is_long = num_bytes > 2 * LEN * num_rows;
            let rows_per_value =
                if is_long { 1 } else { 2 } * if array.len() <= SAMPLE { 1 } else { 2 };
            let expected = expected_values(num_values, num_rows, array.len());
            // One value alone can be a very long one, which is stored as it is.
            if array.len() > 1 && expected * rows_per_value > array.len()
                || num_values == num_rows && num_rows > 1
            {
                return None;
            }
            if num_rows <= SAMPLE
                && 16 * expected > array.len()
                && let Some(numbers) = Self::to_fewer_numbers(array, expected)
            {
                return Some(numbers);
            }
        }
        let codes = Ints::compress_plain(&codes);
        let values = dictionary.finish();
        let size = values.len() * size_of::<View>() + values.total_buffer_len();
        // For one value, compressing would be slower than anything else that is done with it.
        let is_worth_it = array.len() > 1 && size > codes.size() / 8 && size > MIN_TOKENS_BYTES;
        let values = match is_worth_it {
            true => Dictionary::Compressed(Arc::new(Self::of_values(
                Self::to_different(&values, tokens),
                &values,
            ))),
            false => Dictionary::Views(values),
        };
        Some(Values::Dictionary(codes, values))
    }

    /// Numbers of the values themselves, if these take up less than a dictionary with so many values.
    fn to_fewer_numbers(array: &BinaryViewArray, num_different: usize) -> Option<Values> {
        let num_rows = array.len() as f64;
        let num_different = num_different as f64;
        let bits_of_dictionary =
            |bits_of_value: f64| num_rows * num_different.log2() + num_different * bits_of_value;
        if array.len() > SAMPLE {
            let (template, _) = Template::compress(&array.clone().sliced(0, SAMPLE))?;
            let num_bits = template.num_bits();
            if num_rows * num_bits > bits_of_dictionary(num_bits) {
                return None;
            }
        }
        let (template, numbers) = Template::compress(array)?;
        let num_bits = template.num_bits();
        let numbers = Ints::compress(&numbers, None);
        let is_smaller = (8 * numbers.size()) as f64 <= bits_of_dictionary(num_bits);
        is_smaller.then(|| Values::Numbers(Arc::new(template), numbers))
    }

    /// For values of which few are the same.
    fn to_different(array: &BinaryViewArray, tokens: &SharedTokens) -> Values {
        let to_hex = || {
            let value = |i: usize| {
                prefetch_after(array, i);
                array.get(i)
            };
            let (hex, packed) = Hex::compress(value, array.len())?;
            Some(Values::Hex(hex, packed))
        };
        let values = Self::to_numbers(array).or_else(to_hex);
        values.unwrap_or_else(|| Self::to_text(array, tokens))
    }

    fn to_numbers(array: &BinaryViewArray) -> Option<Values> {
        let (template, numbers) = Template::compress(array)?;
        let numbers = Ints::compress(&numbers, None);
        Some(Values::Numbers(Arc::new(template), numbers))
    }

    fn to_text(array: &BinaryViewArray, tokens: &SharedTokens) -> Values {
        let num_bytes: usize = (0..array.len()).map(|i| value_of(array, i).len()).sum();
        let value = |i: usize| {
            prefetch_after(array, i);
            value_of(array, i)
        };
        // A byte can take two codes, and positions of codes have 32 bits.
        if (MIN_TOKENS_BYTES..u32::MAX as usize / 2).contains(&num_bytes) {
            let (starts, codes, tokens) = tokens.encode(value, array.len(), num_bytes);
            if codes.len() < num_bytes - num_bytes / 8 {
                return Values::Tokens(Ints::compress_plain(&starts), codes, tokens);
            }
        }

        let mut starts = Vec::with_capacity(array.len() + 1);
        starts.push(0u64);
        let mut bytes = Vec::with_capacity(num_bytes);
        for i in 0..array.len() {
            bytes.extend_from_slice(value(i));
            starts.push(bytes.len() as u64);
        }
        Values::Bytes(Ints::compress_plain(&starts), bytes)
    }

    /// Divides the values.
    pub fn split(&self, split: Split) -> Vec<Self> {
        let values: Vec<_> = match &self.values {
            Values::Dictionary(codes, dictionary) => (codes.split::<u32>(split).into_iter())
                .map(|codes| Values::Dictionary(codes, dictionary.clone()))
                .collect(),
            Values::Numbers(template, numbers) => (numbers.split::<u64>(split).into_iter())
                .map(|numbers| Values::Numbers(template.clone(), numbers))
                .collect(),
            Values::Hex(hex, packed) => (hex.split(packed, split).into_iter())
                .map(|packed| Values::Hex(hex.clone(), packed))
                .collect(),
            Values::Tokens(starts, codes, tokens) => {
                (split_ranges(starts, codes, tokens.num_bits(), split).into_iter())
                    .map(|(starts, codes)| Values::Tokens(starts, codes, tokens.clone()))
                    .collect()
            },
            Values::Bytes(starts, bytes) => (split_ranges(starts, bytes, 8, split).into_iter())
                .map(|(starts, bytes)| Values::Bytes(starts, bytes))
                .collect(),
        };
        let validity = CompressedBits::split_validity(self.validity.as_ref(), split);
        let parts = split.parts().zip(values).zip(validity);
        parts
            .map(|((rows, values), validity)| Self {
                len: rows.len(),
                mean_len: self.mean_len,
                values,
                validity,
            })
            .collect()
    }

    pub fn decompress(&self, rows: Range<usize>) -> BinaryViewArray {
        let validity = CompressedBits::slice_validity(self.validity.as_ref(), rows.clone());
        let mut out = ViewBuilder::new(rows.len(), self.num_bytes_of(rows.len()));
        self.push_range(rows, &mut out, &mut None);
        out.finish(validity)
    }

    /// Whether to read all values of this dictionary for so many rows, instead of one for each. One
    /// after the other takes half as long as in any order, and values that repeat are stored once.
    fn is_read_at_once(&self, num_rows: usize) -> bool {
        num_rows >= self.len / 2
    }

    /// About how many bytes the values of so many rows add to a buffer when they are read at once.
    fn num_bytes_of(&self, num_rows: usize) -> f64 {
        match &self.values {
            // Reads all values of the dictionary into one of their own.
            Values::Dictionary(_, Dictionary::Compressed(dictionary))
                if dictionary.is_read_at_once(num_rows) =>
            {
                0.0
            },
            _ => self.mean_len as f64 * num_rows as f64,
        }
    }

    /// Adds the values of some rows. `first_buffer` is the position in the output of the first buffer
    /// of the dictionary, if it is there.
    fn push_range(
        &self,
        rows: Range<usize>,
        out: &mut ViewBuilder,
        first_buffer: &mut Option<u32>,
    ) {
        assert!(rows.start <= rows.end && rows.end <= self.len);
        match &self.values {
            Values::Dictionary(codes, dictionary) => {
                let values;
                let dictionary = match dictionary {
                    Dictionary::Views(dictionary) => dictionary,
                    Dictionary::Compressed(dictionary)
                        if !dictionary.is_read_at_once(rows.len()) =>
                    {
                        codes.for_each_number(rows, |codes| {
                            assert!(codes.iter().all(|code| (*code as usize) < dictionary.len));
                            // SAFETY: as this checked.
                            unsafe { dictionary.push_rows_of_dictionary(codes, out) }
                        });
                        return;
                    },
                    Dictionary::Compressed(dictionary) => {
                        *first_buffer = None;
                        values = dictionary.decompress(0..dictionary.len);
                        &values
                    },
                };
                let first = *first_buffer
                    .get_or_insert_with(|| out.push_buffers(dictionary.data_buffers()));
                let values = dictionary.views();
                codes.for_each_number(rows, |codes| {
                    out.views.reserve(codes.len());
                    let room = &mut out.views.spare_capacity_mut()[..codes.len()];
                    let mut total_len = 0;
                    for (place, code) in room.iter_mut().zip(codes) {
                        let view = values[*code as usize];
                        total_len += view.length as usize;
                        place.write(with_buffers_from(view, first));
                    }
                    // SAFETY: these were just written.
                    unsafe { out.views.set_len(out.views.len() + codes.len()) };
                    out.total_len += total_len;
                });
            },
            Values::Numbers(template, numbers) => {
                numbers.for_each::<u64>(rows, |numbers| {
                    numbers
                        .chunks(BATCH)
                        .for_each(|numbers| out.push_numbers(template, numbers));
                });
            },
            // SAFETY: the rows and ranges are those of values.
            Values::Hex(hex, packed) => unsafe {
                for start in rows.clone().step_by(BATCH) {
                    let rows = start..rows.end.min(start + BATCH);
                    out.push_hex(hex, packed, rows.len(), |i| start + i);
                }
            },
            Values::Tokens(starts, codes, tokens) => unsafe {
                for_ranges(starts, rows, |ranges| {
                    out.push_tokens(codes, tokens, ranges)
                });
            },
            Values::Bytes(starts, bytes) => unsafe {
                for_ranges(starts, rows, |ranges| out.push_bytes(bytes, ranges));
            },
        }
    }

    /// Reads rows from chunks.
    ///
    /// # Safety
    /// The rows must be in-bounds.
    pub unsafe fn take(chunks: &[&Self], rows: Rows) -> BinaryViewArray {
        let validity =
            unsafe { CompressedBits::take_validity(chunks, rows, |chunk| chunk.validity.as_ref()) };
        let num_bytes: f64 = match rows {
            Rows::Ranges(ranges, _) => (ranges.iter())
                .map(|range| chunks[range.chunk as usize].num_bytes_of(range.rows().len()))
                .sum(),
            Rows::Runs(_, runs) => {
                let starts = std::iter::once(0).chain(runs.iter().map(|run| run.end));
                let runs = starts.zip(runs);
                runs.map(|(start, run)| {
                    chunks[run.chunk as usize].num_bytes_of((run.end - start) as usize)
                })
                .sum()
            },
            Rows::Single(rows) => {
                let num_bytes = chunks.iter().map(|chunk| chunk.mean_len as f64);
                num_bytes.sum::<f64>() / chunks.len().max(1) as f64 * rows.len() as f64
            },
        };
        let mut out = ViewBuilder::new(rows.len(), num_bytes);
        // The position in the output of the first buffer of the dictionary of a chunk.
        let mut first_buffers: Vec<Option<u32>> = vec![None; chunks.len()];
        match rows {
            Rows::Ranges(ranges, _) => {
                for range in ranges {
                    let chunk = range.chunk as usize;
                    chunks[chunk].push_range(range.rows(), &mut out, &mut first_buffers[chunk]);
                }
            },
            Rows::Runs(rows, runs) => for_each_run(rows, runs, |chunk, rows| unsafe {
                chunks[chunk].push_rows(rows, &mut out, &mut first_buffers[chunk]);
            }),
            Rows::Single(rows) => unsafe {
                let has_views = |chunk: &&Self| {
                    matches!(&chunk.values, Values::Dictionary(_, Dictionary::Views(_)))
                };
                if chunks.iter().all(has_views) {
                    Self::push_views(chunks, rows, &mut out);
                } else {
                    Self::push_single(chunks, rows, &mut out, &mut first_buffers);
                }
            },
        }
        out.finish(validity)
    }

    /// Adds rows of which few that follow each other are in the same chunk. All chunks must have a
    /// dictionary with views.
    ///
    /// # Safety
    /// The rows must be in-bounds.
    unsafe fn push_views(chunks: &[&Self], rows: &[RowRef], out: &mut ViewBuilder) {
        // With the position in the output of the first buffer of each dictionary.
        let dictionaries: Vec<_> = (chunks.iter())
            .map(|chunk| match &chunk.values {
                Values::Dictionary(codes, Dictionary::Views(values)) => (
                    codes,
                    &**values.views(),
                    out.push_buffers(values.data_buffers()),
                ),
                _ => unreachable!(),
            })
            .collect();
        let dictionaries: Vec<_> = dictionaries.iter().collect();
        unsafe {
            for_each_single(
                &dictionaries,
                rows,
                |(codes, ..)| *codes,
                |(codes, values, first), row| {
                    let code = codes.get_unchecked::<u32>(row) as u32 as usize;
                    out.push_view(with_buffers_from(*values.get_unchecked(code), *first));
                },
            );
        }
    }

    /// Adds rows of which few that follow each other are in the same chunk.
    ///
    /// To read one takes up to five steps, each of which needs what the one before it has read. So
    /// this takes one step for many rows at a time, and loads what the next one needs for all of them.
    ///
    /// # Safety
    /// The rows must be in-bounds.
    unsafe fn push_single(
        chunks: &[&Self],
        rows: &[RowRef],
        out: &mut ViewBuilder,
        first_buffers: &mut [Option<u32>],
    ) {
        unsafe {
            let mut sources: Vec<Source> = Vec::with_capacity(BATCH);
            for (i, batch) in rows.chunks(BATCH).enumerate() {
                let chunk = |at: &RowRef| *chunks.get_unchecked(at.chunk as usize);
                if let Some(next) = rows.get(BATCH * (i + 1)..) {
                    for at in &next[..next.len().min(BATCH)] {
                        chunk(at).values.prefetch_place(at.row as usize);
                    }
                }
                if i == 0 {
                    for at in batch {
                        chunk(at).values.prefetch_place(at.row as usize);
                    }
                }
                for at in batch {
                    chunk(at).values.prefetch_value(at.row as usize);
                }
                sources.clear();
                let mut has_dictionary = false;
                sources.extend(batch.iter().map(|at| {
                    let row = at.row as usize;
                    match &chunk(at).values {
                        Values::Dictionary(codes, dictionary) => {
                            let code = codes.get_unchecked::<u32>(row) as u32 as usize;
                            match dictionary {
                                Dictionary::Views(values) => {
                                    let first = *first_buffers[at.chunk as usize]
                                        .get_or_insert_with(|| {
                                            out.push_buffers(values.data_buffers())
                                        });
                                    let view = *values.views().get_unchecked(code);
                                    Source::View(with_buffers_from(view, first))
                                },
                                Dictionary::Compressed(dictionary) => {
                                    has_dictionary = true;
                                    dictionary.values.prefetch_place(code);
                                    Source::Value(&dictionary.values, code)
                                },
                            }
                        },
                        values => Source::Value(values, row),
                    }
                }));
                if has_dictionary {
                    for source in &sources {
                        if let Source::Value(values, i) = source {
                            values.prefetch_value(*i);
                        }
                    }
                }
                for source in &mut sources {
                    source.find();
                }
                out.push_sources(&sources);
            }
        }
    }

    /// # Safety
    /// The rows must be in-bounds.
    #[inline(always)]
    unsafe fn push_rows(
        &self,
        rows: &[u32],
        out: &mut ViewBuilder,
        first_buffer: &mut Option<u32>,
    ) {
        match &self.values {
            Values::Dictionary(codes, Dictionary::Views(dictionary)) => unsafe {
                let first = *first_buffer
                    .get_or_insert_with(|| out.push_buffers(dictionary.data_buffers()));
                let values = dictionary.views();
                codes.take::<u32>(rows, |code| {
                    let view = *values.get_unchecked(code as u32 as usize);
                    out.push_view(with_buffers_from(view, first));
                });
            },
            Values::Dictionary(codes, Dictionary::Compressed(dictionary)) => unsafe {
                if dictionary.is_read_at_once(rows.len()) {
                    let dictionary = dictionary.decompress(0..dictionary.len);
                    let first = out.push_buffers(dictionary.data_buffers());
                    let values = dictionary.views();
                    codes.take::<u32>(rows, |code| {
                        let view = *values.get_unchecked(code as u32 as usize);
                        out.push_view(with_buffers_from(view, first));
                    });
                } else {
                    let mut places = Vec::with_capacity(rows.len());
                    codes.take::<u32>(rows, |code| places.push(code as u32));
                    dictionary.push_rows_of_dictionary(&places, out);
                }
            },
            _ => unsafe { self.push_rows_of_dictionary(rows, out) },
        }
    }

    /// As [`push_rows`](Self::push_rows), for values without a dictionary.
    ///
    /// # Safety
    /// The rows must be in-bounds.
    #[inline(always)]
    unsafe fn push_rows_of_dictionary(&self, rows: &[u32], out: &mut ViewBuilder) {
        match &self.values {
            Values::Dictionary(..) => unreachable!(),
            Values::Numbers(template, numbers) => unsafe {
                let mut batch = [0; BATCH];
                for rows in rows.chunks(BATCH) {
                    let mut i = 0;
                    numbers.take::<u64>(rows, |number| {
                        batch[i] = number;
                        i += 1;
                    });
                    out.push_numbers(template, &batch[..rows.len()]);
                }
            },
            Values::Hex(hex, packed) => unsafe {
                for rows in rows.chunks(BATCH) {
                    rows.iter()
                        .for_each(|row| hex.prefetch(packed, *row as usize));
                    out.push_hex(hex, packed, rows.len(), |i| rows[i] as usize);
                }
            },
            Values::Tokens(starts, codes, tokens) => unsafe {
                take_ranges(starts, codes, tokens.num_bits(), rows, |ranges| {
                    out.push_tokens(codes, tokens, ranges)
                });
            },
            Values::Bytes(starts, bytes) => unsafe {
                take_ranges(starts, bytes, 8, rows, |ranges| {
                    out.push_bytes(bytes, ranges)
                });
            },
        }
    }

    pub fn size(&self) -> usize {
        let values = match &self.values {
            Values::Dictionary(codes, Dictionary::Views(dictionary)) => {
                codes.size() + dictionary.len() * size_of::<View>() + dictionary.total_buffer_len()
            },
            Values::Dictionary(codes, Dictionary::Compressed(dictionary)) => {
                codes.size() + dictionary.size()
            },
            Values::Numbers(template, numbers) => numbers.size() + template.len(),
            Values::Hex(hex, packed) => hex.size() + packed.len(),
            // Others can have the same tokens.
            Values::Tokens(starts, codes, tokens) => {
                starts.size() + codes.len() + tokens.size() / Arc::strong_count(tokens)
            },
            Values::Bytes(starts, bytes) => starts.size() + bytes.len(),
        };
        values + CompressedBits::size_of_validity(self.validity.as_ref())
    }

    /// About how many bytes the values take up when they are not compressed.
    pub fn decompressed_size(&self) -> usize {
        let views = self.len * size_of::<View>();
        match &self.values {
            // The values that are the same share their bytes.
            Values::Dictionary(..) => views,
            Values::Numbers(template, _) if template.is_inline() => views,
            Values::Numbers(template, _) => views + self.len * template.len(),
            Values::Hex(hex, _) => views + self.len * hex.len(),
            // Tokens usually make text a third as long.
            Values::Tokens(_, codes, _) => views + 3 * codes.len(),
            Values::Bytes(_, bytes) => views + bytes.len(),
        }
    }
}

/// What is known about a value that is read on its own.
#[derive(Clone, Copy)]
enum Source<'a> {
    View(View),
    /// The place of the value, but not in a dictionary.
    Value(&'a Values, usize),
    Number(&'a Template, u64),
    Hex(&'a Hex, &'a [u8], usize),
    /// The tokens from one on up to another.
    Tokens(&'a Tokens, &'a [u8], usize, usize),
    Bytes(&'a [u8], usize, usize),
}

impl Source<'_> {
    /// Finds the bytes that tell the value, and loads them into the cache.
    ///
    /// # Safety
    /// The place must be in-bounds.
    #[inline(always)]
    unsafe fn find(&mut self) {
        let Self::Value(values, i) = *self else {
            return;
        };
        let range = |starts: &Ints| {
            let (start, end) = unsafe { starts.get_two::<u64>(i) };
            (start as usize, end as usize)
        };
        *self = match values {
            Values::Dictionary(..) => unreachable!(),
            Values::Numbers(template, numbers) => {
                Self::Number(template, unsafe { numbers.get_unchecked::<u64>(i) })
            },
            Values::Hex(hex, packed) => Self::Hex(hex, packed, i),
            Values::Tokens(starts, codes, tokens) => {
                let (start, end) = range(starts);
                let num_bits = tokens.num_bits();
                prefetch_l1(codes.as_ptr().wrapping_add(start * num_bits / 8));
                prefetch_l1(codes.as_ptr().wrapping_add(end * num_bits / 8));
                Self::Tokens(tokens, codes, start, end)
            },
            Values::Bytes(starts, bytes) => {
                let (start, end) = range(starts);
                prefetch_l1(bytes.as_ptr().wrapping_add(start));
                prefetch_l1(bytes.as_ptr().wrapping_add(end));
                Self::Bytes(bytes, start, end)
            },
        };
    }

    /// The most bytes that the value can have, if it has to be written. Numbers are written in
    /// another way.
    #[inline(always)]
    fn max_len(&self) -> Option<usize> {
        match self {
            Self::View(_) | Self::Value(..) | Self::Number(..) => None,
            Self::Hex(hex, ..) => Some(hex.len()),
            Self::Tokens(_, _, start, end) => Some(MAX_TOKEN * (end - start)),
            Self::Bytes(_, start, end) => Some(end - start),
        }
    }
}

/// Divides the ranges of values, which are in units of so many bits.
fn split_ranges(starts: &Ints, from: &[u8], num_bits: usize, split: Split) -> Vec<(Ints, Vec<u8>)> {
    /// The bytes that are read and written at once.
    /// A word has so many bits from any bit of its first byte on.
    const BITS: usize = 56;

    let starts = starts.decompress::<u64>(0..starts.len());
    let num_bytes = (*starts.last().unwrap() as usize * num_bits).div_ceil(8);
    assert!(starts.is_sorted() && num_bytes <= from.len());
    let mut padded = Vec::new();
    let from = if from.len() < num_bytes + WORD {
        padded.extend_from_slice(from);
        padded.resize(num_bytes + WORD, 0);
        &padded
    } else {
        from
    };
    let parts = split.parts().map(|rows| {
        let mut end = 0;
        let mut new_starts = Vec::with_capacity(rows.len() + 1);
        new_starts.push(0);
        new_starts.extend(rows.iter().map(|row| {
            end += starts[*row as usize + 1] - starts[*row as usize];
            end
        }));
        let num_bytes = (end as usize * num_bits).div_ceil(8);
        let mut out: Vec<u8> = Vec::with_capacity(num_bytes + 2 * WORD);
        let mut to = out.as_mut_ptr();
        // Bits that are not written yet, or not with all of their byte.
        let (mut word, mut filled) = (0u64, 0);
        for row in rows {
            let mut bit = starts[*row as usize] as usize * num_bits;
            let end = starts[*row as usize + 1] as usize * num_bits;
            while bit < end {
                let len = (end - bit).min(BITS);
                // SAFETY: the range is in-bounds, and there is a word after the last one. There is
                // room for all ranges, and for a word after them.
                unsafe {
                    let bits = from.as_ptr().add(bit / 8).cast::<u64>().read_unaligned();
                    let bits = u64::from_le(bits) >> (bit % 8) & ((1 << len) - 1);
                    word |= bits << filled;
                    to.cast::<u64>().write_unaligned(word.to_le());
                    filled += len;
                    to = to.add(filled / 8);
                    word >>= filled & !7;
                    filled %= 8;
                }
                bit += len;
            }
        }
        // SAFETY: this is the end of all ranges, and there is room for two words.
        unsafe {
            to.cast::<u64>().write_unaligned(word.to_le());
            to.add(WORD).write_bytes(0, WORD);
            out.set_len(num_bytes + WORD);
        }
        (Ints::compress_plain(&new_starts), out)
    });
    parts.collect()
}

/// Calls `f` with the ranges of values, some at a time.
#[inline(always)]
fn for_ranges(starts: &Ints, rows: Range<usize>, mut f: impl FnMut(&[(usize, usize)])) {
    if rows.is_empty() {
        return;
    }
    // SAFETY: there is one for the end of the last row.
    let mut start = unsafe { starts.get_unchecked::<u64>(rows.start) } as usize;
    let mut ranges = [(0, 0); BATCH];
    starts.for_each::<u64>(rows.start + 1..rows.end + 1, |ends| {
        for ends in ends.chunks(BATCH) {
            for (range, end) in ranges.iter_mut().zip(ends) {
                *range = (start, *end as usize);
                start = *end as usize;
            }
            f(&ranges[..ends.len()]);
        }
    });
}

/// Calls `f` with the ranges of some values, which are in units of so many bits.
///
/// # Safety
/// The rows must be in-bounds.
#[inline(always)]
unsafe fn take_ranges(
    starts: &Ints,
    bytes: &[u8],
    num_bits: usize,
    rows: &[u32],
    mut f: impl FnMut(&[(usize, usize)]),
) {
    unsafe {
        if let [row] = rows {
            let (start, end) = starts.get_two::<u64>(*row as usize);
            return f(&[(start as usize, end as usize)]);
        }
        let mut ranges = [(0, 0); BATCH];
        for rows in rows.chunks(BATCH) {
            for (i, (range, row)) in ranges.iter_mut().zip(rows).enumerate() {
                if let Some(row) = rows.get(i + PREFETCH_VALUE) {
                    starts.prefetch_value(*row as usize);
                }
                let (start, end) = starts.get_two::<u64>(*row as usize);
                // It is known some time before it is read.
                prefetch_l1(bytes.as_ptr().wrapping_add(start as usize * num_bits / 8));
                *range = (start as usize, end as usize);
            }
            f(&ranges[..rows.len()]);
        }
    }
}

/// Values that are written before their views.
///
/// A view has the first bytes of its value. To read bytes that were written in several parts just
/// before takes long, as the processor has to wait until all of them are in the cache.
const BATCH: usize = 128;

struct ViewBuilder {
    views: Vec<View>,
    /// The first ones are followed by `bytes`, once it is full.
    buffers: Vec<Buffer<u8>>,
    /// The position of `bytes` in the buffers.
    bytes_idx: Option<usize>,
    bytes: Vec<u8>,
    /// The bytes that a value is likely to add.
    expected_len: f64,
    total_len: usize,
}

/// Views have offsets of 32 bits.
const MAX_BUFFER_LEN: usize = u32::MAX as usize;
const MAX_INLINE: u32 = View::MAX_INLINE_SIZE;
/// The bytes after the values that can be written.
const PADDING: usize = 16;

impl ViewBuilder {
    /// Gets how many values are added, and about how many bytes these have in `bytes`.
    fn new(capacity: usize, num_bytes: f64) -> Self {
        Self {
            views: Vec::with_capacity(capacity),
            buffers: Vec::new(),
            bytes_idx: None,
            bytes: Vec::new(),
            expected_len: num_bytes / capacity.max(1) as f64,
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

    /// # Safety
    /// The ranges must be in-bounds.
    #[inline(always)]
    unsafe fn push_bytes(&mut self, bytes: &[u8], ranges: &[(usize, usize)]) {
        let len = ranges.iter().map(|(start, end)| end - start).sum();
        unsafe {
            self.push_batch(ranges.len(), len, |i, out| {
                let (start, end) = ranges[i];
                std::ptr::copy_nonoverlapping(bytes.as_ptr().add(start), out, end - start);
                end - start
            });
        }
    }

    /// # Safety
    /// The rows must be in-bounds.
    #[inline(always)]
    unsafe fn push_hex(
        &mut self,
        hex: &Hex,
        packed: &[u8],
        num_rows: usize,
        row: impl Fn(usize) -> usize,
    ) {
        unsafe {
            self.push_batch(num_rows, num_rows * hex.len(), |i, out| {
                hex.write(packed, row(i), out);
                hex.len()
            });
        }
    }

    #[inline(always)]
    fn push_numbers(&mut self, template: &Template, numbers: &[u64]) {
        if template.is_inline() {
            return template.for_each_view(numbers, |view| self.push_view(view));
        }
        let len = template.len();
        let num_bytes = numbers.len() * len;
        // SAFETY: there is room for the values, which it writes.
        unsafe {
            let out = self.reserve_for(num_bytes + Template::PADDING);
            template.write(numbers, out);
            let buffer_idx = self.bytes_idx.unwrap_unchecked() as u32;
            let first = self.bytes.len();
            for i in 0..numbers.len() {
                self.push_view(View {
                    length: len as u32,
                    prefix: out.add(i * len).cast::<u32>().read_unaligned(),
                    buffer_idx,
                    offset: (first + i * len) as u32,
                });
            }
            self.bytes.set_len(first + num_bytes);
        }
    }

    /// # Safety
    /// These must be ranges of codes of the tokens.
    #[inline(always)]
    unsafe fn push_tokens(&mut self, codes: &[u8], tokens: &Tokens, ranges: &[(usize, usize)]) {
        let num_codes: usize = ranges.iter().map(|(start, end)| end - start).sum();
        unsafe {
            self.push_batch(ranges.len(), MAX_TOKEN * num_codes, |i, out| {
                let (start, end) = ranges[i];
                tokens.decode(codes.as_ptr(), start, end, out)
            });
        }
    }

    /// Adds up to [`BATCH`] values.
    ///
    /// # Safety
    /// All of them must have been [found](Source::find).
    #[inline(always)]
    unsafe fn push_sources(&mut self, mut sources: &[Source]) {
        while let Some(source) = sources.first() {
            match source {
                Source::View(view) => self.push_view(*view),
                Source::Number(template, number) => self.push_numbers(template, &[*number]),
                _ => {
                    let lens = sources.iter().map_while(Source::max_len);
                    let (num, max_len) = lens.fold((0, 0), |(num, sum), len| (num + 1, sum + len));
                    assert!(num > 0);
                    unsafe {
                        self.push_batch(num, max_len, |i, out| match sources[i] {
                            Source::Hex(hex, packed, i) => {
                                hex.write(packed, i, out);
                                hex.len()
                            },
                            Source::Tokens(tokens, codes, start, end) => {
                                tokens.decode(codes.as_ptr(), start, end, out)
                            },
                            Source::Bytes(bytes, start, end) => {
                                let bytes = bytes.as_ptr().add(start);
                                std::ptr::copy_nonoverlapping(bytes, out, end - start);
                                end - start
                            },
                            _ => unreachable!(),
                        });
                    }
                    sources = &sources[num..];
                    continue;
                },
            }
            sources = &sources[1..];
        }
    }

    /// Makes room for so many bytes, and returns where they begin.
    #[inline(always)]
    fn reserve_for(&mut self, max_len: usize) -> *mut u8 {
        if self.bytes.capacity() - self.bytes.len() < max_len || self.bytes_idx.is_none() {
            self.reserve(max_len);
        }
        self.bytes.spare_capacity_mut().as_mut_ptr().cast()
    }

    /// Adds up to [`BATCH`] values that `write` writes, returning their length.
    ///
    /// # Safety
    /// All of them have at most `max_len` bytes, and `write` at most [`PADDING`] more. It has to write
    /// all those of the value.
    #[inline(always)]
    unsafe fn push_batch(
        &mut self,
        num_values: usize,
        max_len: usize,
        mut write: impl FnMut(usize, *mut u8) -> usize,
    ) {
        self.reserve_for(max_len + PADDING);
        let first = self.bytes.len();
        let mut lens = [0u32; BATCH];
        let lens = &mut lens[..num_values];
        unsafe {
            let bytes = self.bytes.as_mut_ptr();
            let mut end = first;
            for (i, len) in lens.iter_mut().enumerate() {
                *len = write(i, bytes.add(end)) as u32;
                end += *len as usize;
            }
            debug_assert!(end - first <= max_len);

            let buffer_idx = self.bytes_idx.unwrap_unchecked() as u32;
            let mut from = first;
            let mut to = first;
            for len in lens.iter() {
                let out = bytes.add(from);
                // So many that all of them can be read.
                let low = out.cast::<u64>().read_unaligned().to_le();
                let high = out.add(8).cast::<u32>().read_unaligned().to_le();
                let is_inline = *len <= MAX_INLINE;
                // The bytes after the value have to be zeros.
                let bytes_of_value = (low as u128 | (high as u128) << 64)
                    & !(u128::MAX << (8 * (*len).min(MAX_INLINE)));
                let view = View {
                    length: *len,
                    prefix: bytes_of_value as u32,
                    buffer_idx: if is_inline {
                        (bytes_of_value >> 32) as u32
                    } else {
                        buffer_idx
                    },
                    offset: if is_inline {
                        (bytes_of_value >> 64) as u32
                    } else {
                        to as u32
                    },
                };
                self.push_view(view);
                let len = *len as usize;
                if !is_inline {
                    if from != to {
                        // There are values before that are in their views.
                        std::ptr::copy(out, bytes.add(to), len);
                    }
                    to += len;
                }
                from += len;
            }
            self.bytes.set_len(to);
        }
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
        let (len, num_rows) = (self.bytes.len(), self.views.len());
        let left = (self.views.capacity() - num_rows) as f64;
        let mean_len = (len as f64 / num_rows.max(1) as f64).max(self.expected_len);
        let expected = (mean_len * left) as usize;
        // As much as is needed, as the copy for a longer vector and the memory for both are what takes
        // the most time here. The last values also need the room for the longest there can be. If it is
        // too short, it grows by a part of what it has, so that this is not often.
        let additional = expected + 2 * max_len + len / 8;
        self.bytes
            .reserve_exact(additional.min(MAX_BUFFER_LEN).max(max_len));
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
