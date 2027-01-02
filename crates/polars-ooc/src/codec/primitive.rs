//! Columns of numbers.

use std::ops::Range;
use std::sync::Arc;

use polars_arrow::array::PrimitiveArray;
use polars_arrow::bitmap::Bitmap;
use polars_arrow::datatypes::ArrowDataType;
use polars_utils::hashing::folded_multiply;
use polars_utils::mem::prefetch::prefetch_l1;
use polars_utils::vec::PushUnchecked;

use super::bits::CompressedBits;
use super::ints::{Ints, UNPACKED};
use super::numbers::Packable;
use super::rows::{RowRef, Rows, Split, for_each_run, for_each_single};

/// At most so many values tell whether they repeat.
const MAX_SAMPLES: usize = 1024;
/// With random values from a set, fewer that are in the sample again are from too large a set.
const MIN_REPEATED: usize = 24;
/// Fewer values are not worth a dictionary.
const MIN_VALUES: usize = 4096;
/// Values that take fewer bits cannot get much smaller.
const MIN_BITS: usize = 16;

pub struct CompressedPrimitive {
    /// The values, or their numbers in `dictionary`.
    values: Ints,
    /// The bits of different values, if they repeat and are hard to pack, such as the mean of its
    /// group in every row.
    dictionary: Option<Arc<[u64]>>,
    validity: Option<CompressedBits>,
}

impl CompressedPrimitive {
    pub fn new<T: Packable>(array: &PrimitiveArray<T>) -> Self {
        let validity = array.validity().filter(|v| v.unset_bits() > 0);
        let mut values = Ints::compress(array.values(), validity);
        let mut dictionary = None;
        let max_size = values.size() / 4 * 3;
        if T::BITS >= 32
            && values.size() > MIN_BITS / 8 * array.len()
            && let Some((numbers, different)) = to_dictionary(array.values(), validity, max_size)
            && numbers.size() + size_of_val(&*different) < max_size
        {
            values = numbers;
            dictionary = Some(different.into());
        }
        Self {
            values,
            dictionary,
            validity: CompressedBits::of_validity(validity),
        }
    }

    /// Divides the values.
    pub fn split<T: Packable>(&self, split: Split) -> Vec<Self> {
        let values = match &self.dictionary {
            None => self.values.split::<T>(split),
            Some(_) => self.values.split::<u32>(split),
        };
        let validity = CompressedBits::split_validity(self.validity.as_ref(), split);
        let parts = values.into_iter().zip(validity);
        parts
            .map(|(values, validity)| Self {
                values,
                dictionary: self.dictionary.clone(),
                validity,
            })
            .collect()
    }

    pub fn decompress<T: Packable>(
        &self,
        dtype: ArrowDataType,
        rows: Range<usize>,
    ) -> PrimitiveArray<T> {
        let mut values: Vec<T> = Vec::new();
        self.extend(rows.clone(), &mut values);
        let validity = CompressedBits::slice_validity(self.validity.as_ref(), rows);
        PrimitiveArray::new(dtype, values.into(), validity)
    }

    /// Adds the values of some rows, and any of those that are null.
    fn extend<T: Packable>(&self, rows: Range<usize>, out: &mut Vec<T>) {
        match &self.dictionary {
            None => self.values.extend(rows, out),
            Some(different) => self.values.for_each_number(rows, |numbers| {
                let values = numbers.iter().map(|number| different[*number as usize]);
                out.extend(values.map(T::from_word));
            }),
        }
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
        let mut values: Vec<T> = Vec::with_capacity(rows.len() + UNPACKED);
        match rows {
            Rows::Ranges(ranges, _) => {
                for range in ranges {
                    chunks[range.chunk as usize].extend(range.rows(), &mut values);
                }
            },
            Rows::Runs(rows, runs) => {
                for_each_run(rows, runs, |chunk, rows| unsafe {
                    chunks[chunk].take_run(rows, &mut values);
                });
            },
            Rows::Single(rows) => unsafe { Self::take_single(chunks, rows, &mut values) },
        }
        let validity =
            unsafe { CompressedBits::take_validity(chunks, rows, |chunk| chunk.validity.as_ref()) };
        PrimitiveArray::new(dtype, values.into(), validity)
    }

    /// Adds the values of rows of which few that follow each other are in the same chunk. There has to
    /// be room for them.
    ///
    /// # Safety
    /// The rows must be in-bounds.
    unsafe fn take_single<T: Packable>(chunks: &[&Self], rows: &[RowRef], values: &mut Vec<T>) {
        /// The rows whose values in a dictionary are loaded before the first one is read.
        const BATCH: usize = 128;

        let mut push = |value: T| unsafe { values.push_unchecked(value) };
        unsafe {
            if chunks.iter().all(|chunk| chunk.dictionary.is_none()) {
                return for_each_single(
                    chunks,
                    rows,
                    |chunk| &chunk.values,
                    |chunk, row| push(T::from_word(chunk.values.get_unchecked::<T>(row))),
                );
            }
            // The values, or references to them.
            let mut words: Vec<(u64, Option<&u64>)> = Vec::with_capacity(BATCH);
            for rows in rows.chunks(BATCH) {
                words.clear();
                for_each_single(
                    chunks,
                    rows,
                    |chunk| &chunk.values,
                    |chunk, row| {
                        words.push(match &chunk.dictionary {
                            None => (chunk.values.get_unchecked::<T>(row), None),
                            Some(different) => {
                                let number = chunk.values.get_unchecked::<u32>(row);
                                let word = &different[number as u32 as usize];
                                prefetch_l1(std::ptr::from_ref(word).cast());
                                (0, Some(word))
                            },
                        });
                    },
                );
                for (word, in_dictionary) in &words {
                    push(T::from_word(in_dictionary.copied().unwrap_or(*word)));
                }
            }
        }
    }

    /// Adds the values of some rows. There has to be room for them.
    ///
    /// # Safety
    /// The rows must be in-bounds.
    unsafe fn take_run<T: Packable>(&self, rows: &[u32], values: &mut Vec<T>) {
        unsafe {
            match &self.dictionary {
                None => (self.values)
                    .take::<T>(rows, |value| values.push_unchecked(T::from_word(value))),
                // The values of nulls are in the dictionary too, if there is any.
                Some(different) => self.values.take::<u32>(rows, |number| {
                    values.push_unchecked(T::from_word(different[number as u32 as usize]));
                }),
            }
        }
    }

    /// The bits of the last value. Panics if there is none.
    pub fn last<T: Packable>(&self) -> u64 {
        let last = self.values.len().checked_sub(1).unwrap();
        // SAFETY: it is in-bounds, as this checked.
        match &self.dictionary {
            None => T::from_word(unsafe { self.values.get_unchecked::<T>(last) }).to_word(),
            Some(different) => {
                different[unsafe { self.values.get_unchecked::<u32>(last) } as u32 as usize]
            },
        }
    }

    #[cfg(test)]
    pub fn validity(&self) -> Option<&CompressedBits> {
        self.validity.as_ref()
    }

    pub fn size(&self) -> usize {
        self.values.size()
            // Others can have the same dictionary.
            + (self.dictionary.as_ref()).map_or(0, |d| size_of_val(&**d) / Arc::strong_count(d))
            + CompressedBits::size_of_validity(self.validity.as_ref())
    }
}

/// Finds the numbers of the values if they repeat. Nulls get any number. Does not try if the result
/// is likely to be larger than `max_size`.
fn to_dictionary<T: Packable>(
    values: &[T],
    validity: Option<&Bitmap>,
    max_size: usize,
) -> Option<(Ints, Box<[u64]>)> {
    /// A slot that is free.
    const FREE: u32 = u32::MAX;

    if values.len() < MIN_VALUES {
        return None;
    }
    // If there are `n` different values, about `k * k / (2 * n)` of `k` in the sample repeat.
    // This `k` finds up to a sixth as many different values as there are values.
    let num_sampled = (8 * values.len()).isqrt().min(MAX_SAMPLES);
    let hash =
        |bits: u64| folded_multiply(bits ^ 0x9E37_79B9_7F4A_7C15, 0xC2B2_AE3D_27D4_EB4F) as usize;
    // Not always the same place in the steps, as values can repeat at some distance.
    let step = values.len() / num_sampled;
    let mut sample: Vec<u64> = (0..num_sampled)
        .map(|i| values[i * step + hash(i as u64) % step].to_word())
        .collect();
    sample.sort_unstable();
    sample.dedup();
    let num_repeated = num_sampled - sample.len();
    if num_repeated < MIN_REPEATED {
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
    // The numbers of the values from the place on where their hash points to. At least half of the
    // slots are free.
    let mut slots = vec![FREE; 4 * MAX_SAMPLES];
    let mut numbers: Vec<u32> = Vec::with_capacity(values.len());
    for (i, value) in values.iter().enumerate() {
        if validity.is_some_and(|validity| !validity.get_bit(i)) {
            numbers.push(numbers.last().copied().unwrap_or(0));
            continue;
        }
        let bits = value.to_word();
        let mut slot = hash(bits) & (slots.len() - 1);
        let number = loop {
            let number = slots[slot];
            if number == FREE {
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
                slots = vec![FREE; 2 * slots.len()];
                for (number, bits) in different.iter().enumerate() {
                    let mut slot = hash(*bits) & (slots.len() - 1);
                    while slots[slot] != FREE {
                        slot = (slot + 1) & (slots.len() - 1);
                    }
                    slots[slot] = number as u32;
                }
            }
        }
        numbers.push(number);
    }
    (!different.is_empty()).then(|| (Ints::compress_plain(&numbers), different.into()))
}
