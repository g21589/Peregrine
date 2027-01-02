use std::ops::Range;
use std::sync::Arc;

use polars_arrow::array::{Array, BinaryViewArray, PrimitiveArray, View};
use polars_arrow::bitmap::Bitmap;

use super::binary::{Dictionary, Values as BinaryValues};
use super::numbers::{Factor, Packable};
use super::tokens::{Encoder, Sample};
use super::*;

/// A number that looks random.
fn mix(i: usize) -> u64 {
    let i = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (i ^ i >> 32).wrapping_mul(0xD6E8_FEB8_6659_FD93)
}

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

/// The same rows in runs, and as places. Some of the runs have most rows of a block.
fn some_runs(lens: [usize; 2], rows_per_run: usize) -> (Vec<RowRef>, Vec<u32>, Vec<RowRun>) {
    let mut rows = some_rows(lens);
    for (i, rows) in rows.chunks_mut(rows_per_run).enumerate() {
        rows.sort_unstable_by_key(|at| ((at.chunk + i as u32) % 2, at.row));
    }
    let mut runs: Vec<RowRun> = Vec::new();
    for (i, at) in rows.iter().enumerate() {
        let end = i as u32 + 1;
        match runs.last_mut() {
            Some(run) if run.chunk == at.chunk => run.end = end,
            _ => runs.push(RowRun {
                chunk: at.chunk,
                end,
            }),
        }
    }
    let numbers = rows.iter().map(|at| at.row).collect();
    (rows, numbers, runs)
}

/// Calls the closure with rows of two chunks in all ways to read them, and their places.
fn for_each_way(lens: [usize; 2], check: impl Fn(&[RowRef], Rows)) {
    let rows = some_rows(lens);
    check(&rows, Rows::Single(&rows));
    for rows_per_run in [1000, 20_000] {
        let (places, rows, runs) = some_runs(lens, rows_per_run);
        check(&places, Rows::Runs(&rows, &runs));
    }
    let ranges = some_row_ranges(lens);
    let places = ranges.iter().flat_map(|range| {
        let chunk = range.chunk;
        (range.start..range.end).map(move |row| RowRef { chunk, row })
    });
    let places: Vec<_> = places.collect();
    check(&places, Rows::Ranges(&ranges, places.len()));
}

/// Ranges of two chunks, in no order.
fn some_row_ranges(lens: [usize; 2]) -> Vec<RowRange> {
    let ranges = (0..40).map(|i| {
        let len = lens[i % 2];
        let start = mix(i) as usize % (len + 1);
        let end = len.min(start + mix(i + 100) as usize % [3, 40, 600, 3000][i / 2 % 4]);
        RowRange {
            chunk: i as u32 % 2,
            start: start as u32,
            end: end as u32,
        }
    });
    ranges.collect()
}

/// Ranges that start and end within blocks and between them.
fn some_ranges(len: usize) -> impl Iterator<Item = Range<usize>> {
    let places = [0, 1, 7, 1000, 1023, 1024, 1025, 2048, 2500, 4999, len];
    let mut places: Vec<_> = places.into_iter().filter(|i| *i <= len).collect();
    places.sort();
    (0..places.len()).flat_map(move |i| {
        let places = places.clone();
        (i..places.len()).map(move |j| places[i]..places[j])
    })
}

/// Returns the size without that of the validity.
fn roundtrip<T: Packable>(values: Vec<Option<T>>) -> usize {
    let array = PrimitiveArray::from_iter(values);
    let compressed = CompressedPrimitive::new(&array);
    // Compares the bits of floats.
    let bits = |array: &PrimitiveArray<T>, i| (!array.is_null(i)).then(|| array.value(i).to_word());
    for rows in some_ranges(array.len()) {
        let part: PrimitiveArray<T> = compressed.decompress(array.dtype().clone(), rows.clone());
        assert_eq!(part.len(), rows.len());
        for (i, row) in rows.enumerate() {
            assert_eq!(bits(&part, i), bits(&array, row), "row {row}");
        }
    }
    if array.len() > 0 && array.is_valid(array.len() - 1) {
        assert_eq!(Some(compressed.last::<T>()), bits(&array, array.len() - 1));
    }

    let other = array.clone().sliced(array.len() / 3, array.len() / 2);
    let chunks = [&compressed, &CompressedPrimitive::new(&other)];
    for_each_way([array.len(), other.len()], |places, rows| {
        let taken: PrimitiveArray<T> =
            unsafe { CompressedPrimitive::take(&chunks, rows, array.dtype().clone()) };
        assert_eq!(taken.len(), places.len());
        for (i, at) in places.iter().enumerate() {
            let expected = [&array, &other][at.chunk as usize];
            assert_eq!(bits(&taken, i), bits(expected, at.row as usize), "{at:?}");
        }
    });
    let (rows, ends) = some_parts(array.len());
    let split = Split::new(&rows, &ends);
    let parts = compressed.split::<T>(split);
    assert_eq!(parts.len(), ends.len());
    for (rows, part) in split.parts().zip(parts) {
        let part = part.decompress::<T>(array.dtype().clone(), 0..rows.len());
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(bits(&part, i), bits(&array, *row as usize));
        }
    }
    compressed.size() - CompressedBits::size_of_validity(compressed.validity())
}

/// Divides the rows into some parts, of which the second one is empty.
fn some_parts(len: usize) -> (Vec<u32>, Vec<usize>) {
    let mut rows: Vec<u32> = (0..len as u32).collect();
    rows.sort_by_key(|row| mix(*row as usize) % 50);
    (rows, vec![len / 5, len / 5, len / 2, len])
}

/// The bytes that are not for values.
fn overhead(len: usize) -> usize {
    16 * len.div_ceil(1024) + 64
}

#[test]
fn integers() {
    for len in [0usize, 1, 2, 7, 8, 9, 63, 64, 65, 1023, 1024, 1025, 5000] {
        roundtrip((0..len).map(|i| Some(i as i64 * 3 - 100)).collect());
        roundtrip((0..len).map(|i| Some(-(i as i64) * 1_000_003)).collect());
        roundtrip((0..len).map(|i| Some((i * i) as u64)).collect());
        roundtrip(
            (0..len)
                .map(|i| Some((i * 7919 % 1000) as i32 - 500))
                .collect(),
        );
        roundtrip((0..len).map(|i| (i % 3 != 0).then_some(i as u8)).collect());
        roundtrip::<u16>(vec![None; len]);
        roundtrip(vec![Some(i32::MIN); len]);
    }
    let extremes = [i64::MIN, i64::MAX, 0, -1, 1];
    roundtrip(extremes.map(Some).to_vec());
    roundtrip((0..3000).map(|i| Some(extremes[i % 5])).collect());
    roundtrip(
        (0..3000)
            .map(|i| Some([i64::MIN, i64::MAX][i / 1500]))
            .collect(),
    );
    roundtrip(
        (0..3000)
            .map(|i| Some([u64::MAX, 0, 1 << 63][i / 1000]))
            .collect(),
    );
    roundtrip(
        (0..3000)
            .map(|i| Some(u64::MAX - i * (u64::MAX / 3000)))
            .collect(),
    );
    roundtrip(vec![Some(u64::MAX), Some(0), None]);
    roundtrip(vec![Some(i8::MIN), Some(i8::MAX), None]);
}

/// Blocks in order whose first and last values are as far from each other as `num_bits` allow.
#[test]
fn integers_in_order_of_any_range() {
    for num_bits in 1..=64 {
        for len in [2, 3, 100, 1000, 1024] {
            let max = u64::MAX >> (64 - num_bits);
            let mut values: Vec<u64> = (0..len).map(|i| mix(i) & max).collect();
            (values[0], values[1]) = (0, max);
            values.sort_unstable();
            let lowest = i64::MIN >> (64 - num_bits);
            let signed = |value: &u64| Some(lowest.wrapping_add(*value as i64));
            roundtrip(values.iter().map(|value| Some(*value)).collect());
            roundtrip(values.iter().rev().map(|value| Some(*value)).collect());
            roundtrip(values.iter().map(signed).collect());
            roundtrip(values.iter().rev().map(signed).collect());
        }
    }
}

#[test]
fn integers_of_any_width() {
    for num_bits in 1..=64 {
        let value = |i: usize| mix(i) >> (64 - num_bits);
        let size = roundtrip((0..3000).map(|i| Some(value(i))).collect());
        assert!(
            size <= 3000 * num_bits / 8 + overhead(3000),
            "{num_bits}: {size}"
        );
        roundtrip(
            (0..3000)
                .map(|i| Some((value(i) as i64 / 2).wrapping_mul(-3)))
                .collect(),
        );
        if num_bits <= 32 {
            roundtrip((0..3000).map(|i| Some(value(i) as i32)).collect());
            roundtrip(
                (0..3000)
                    .map(|i| (i % 50 > 0).then(|| value(i) as u32))
                    .collect(),
            );
        }
        if num_bits <= 16 {
            roundtrip((0..3000).map(|i| Some(value(i) as i16)).collect());
            roundtrip(
                (0..3000)
                    .map(|i| Some(f32::from(value(i) as u16)))
                    .collect(),
            );
        }
    }
}

#[test]
fn integers_in_order() {
    let len = 20_000;
    let bits_per_value = |values: &dyn Fn(usize) -> i64| {
        let size = roundtrip((0..len).map(|i| Some(values(i))).collect());
        8.0 * (size - overhead(len)) as f64 / len as f64
    };
    // On a line.
    assert!(bits_per_value(&|i| 1_000_000 - 77 * i as i64) < 0.1);
    assert!(bits_per_value(&|i| 1_000 * i as i64 / 3) < 1.1);
    assert!(bits_per_value(&|i| 1_000_000 * i as i64 + (mix(i) % 256) as i64) < 9.3);
    // Steps of 50 on average, up and down.
    let mut up = vec![-1_000i64];
    for i in 1..len {
        up.push(up[i - 1] + (mix(i) % 101) as i64);
    }
    assert!(bits_per_value(&|i| up[i]) < 8.0);
    assert!(bits_per_value(&|i| -up[i]) < 8.0);
    assert!(bits_per_value(&|i| up[i] * 1_000) < 8.0);
    let mut few = vec![0i64];
    for i in 1..len {
        few.push(few[i - 1] + (mix(i) % 10 == 0) as i64);
    }
    assert!(bits_per_value(&|i| few[i]) < 2.0);
    assert!(bits_per_value(&|i| few[i] * 86_400_000_000) < 2.0);
    // Large steps between equal values, which are not in order.
    for run in [3, 20, 300, 5000] {
        let bits = bits_per_value(&|i| (mix(i / run) >> 34) as i64);
        assert!(bits < 31.0 / run as f64 + 1.2, "{run}: {bits}");
    }
    // Few that are far from the others.
    let far = |i: usize| {
        if mix(i) % 100 == 0 {
            mix(i) as i64
        } else {
            (i * 7919 % 1000) as i64
        }
    };
    let bits = bits_per_value(&far);
    assert!(bits < 12.0, "{bits}");
    assert!(bits_per_value(&|i| 60_000_000 * (mix(i) >> 50) as i64) < 14.2);
}

#[test]
fn floats() {
    let prices = (0..5000).map(|i| Some((i * 7919 % 10_000) as f64 / 100.0));
    assert!(roundtrip(prices.collect()) <= 5000 * 14 / 8 + overhead(5000));
    for digits in 0..12 {
        let factor = 10f64.powi(digits);
        roundtrip(
            (0..3000)
                .map(|i| Some((mix(i) >> 34) as f64 / factor))
                .collect(),
        );
        roundtrip(
            (0..3000)
                .map(|i| Some(-((mix(i) >> 50) as f64) / factor))
                .collect(),
        );
        // The last digits of sums of these are not always those of the closest decimal.
        let sum = |i: usize| {
            (0..4)
                .map(|j| (mix(i + j) >> 44) as f64 / factor)
                .sum::<f64>()
        };
        roundtrip((0..3000).map(|i| Some(sum(i))).collect());
        roundtrip((0..3000).map(|i| Some(sum(i) * 1.07)).collect());
    }
    roundtrip((0..5000).map(|i| Some(i as f64 / 3.0)).collect());
    roundtrip((0..5000).map(|i| Some(i as f32 / 10.0)).collect());
    roundtrip(
        (0..5000)
            .map(|i| Some(f64::from(i as f32 / 10.0)))
            .collect(),
    );
    roundtrip((0..5000).map(|i| Some(f64::from_bits(mix(i)))).collect());
    roundtrip(
        (0..5000)
            .map(|i| Some(f32::from_bits(mix(i) as u32)))
            .collect(),
    );
    let special = [
        0.0,
        -0.0,
        f64::NAN,
        -f64::NAN,
        f64::from_bits(0x7FF0_0000_0000_0001),
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN,
        1e300,
        5e-324,
    ];
    roundtrip(special.map(Some).to_vec());
    roundtrip(
        (0..3000)
            .map(|i| Some(special[i % special.len()]))
            .collect(),
    );
    roundtrip(
        (0..3000)
            .map(|i| Some(special[i % special.len()] as f32))
            .collect(),
    );
    // The largest integers that are stored as such, and larger ones.
    for base in [1i64 << 51, 1 << 53, 1 << 62] {
        let large = (0..3000).map(|i| (base + i % 9 - 4) as f64);
        roundtrip(large.clone().map(Some).collect());
        roundtrip(large.map(|v| Some(-v)).collect());
    }
    roundtrip((0..5000).map(|i| Some((1000 - i) as f32 / 4.0)).collect());
    // Some values in a block of decimals that are not one.
    for value in special.into_iter().chain([1e15, -1e17, 0.1 + 0.2]) {
        for step in [1500, 100, 9] {
            let values = (0..3000).map(|i| match i % step {
                7 => Some(value),
                8 => None,
                _ => Some((i % 1000) as f64 / 100.0),
            });
            roundtrip(values.clone().collect());
            roundtrip(
                values
                    .map(|value| value.map(|value| value as f32))
                    .collect(),
            );
        }
    }
}

/// Few of the samples have a value then, and other values can be no multiples of what these have in
/// common. Their bits end with many zeros.
#[test]
fn few_values() {
    for seed in 0..20 {
        let scale = [2.5, 0.5, 1.0, 1000.0, 0.1][seed % 5];
        let len = if seed == 0 { 21_000 } else { 2500 };
        let has_value = |i: usize| match seed / 5 {
            0 => i >= len - len / 20,
            1 => i % 64 == 7,
            2 => mix(i + seed).is_multiple_of(20),
            _ => mix(i / 100 + seed).is_multiple_of(10),
        };
        let number = |i| has_value(i).then(|| mix(i * 31 + seed) % 3000 + 1000);
        roundtrip((0..len).map(|i| Some(number(i)? as f64 * scale)).collect());
        roundtrip(
            (0..len)
                .map(|i| Some(number(i)? as f32 * scale as f32))
                .collect(),
        );
        roundtrip((0..len).map(|i| Some((number(i)? * 5) << 40)).collect());
        roundtrip(
            (0..len)
                .map(|i| Some((number(i)? as i64 * 7) << 34))
                .collect(),
        );
    }
}

/// Only some of them are multiples.
#[test]
fn division() {
    for odd in [1u32, 3, 625, u32::MAX] {
        for shift in [0, 1, 20, 31, 32, 40, 52, 63] {
            let factor = Factor::new((odd as u64) << shift);
            let Some(max) = (u64::MAX >> shift)
                .checked_div(odd as u64)
                .filter(|m| *m > 0)
            else {
                continue;
            };
            let max = max.min(u32::MAX as u64);
            let base = u64::MAX / 3;
            let multiples = (0..300).map(|i| mix(i) % max + 1).chain([0, max]);
            let multiples: Vec<u64> = multiples.collect();
            let numbers = multiples
                .iter()
                .map(|i| base.wrapping_add(factor.multiply(*i)));
            let numbers: Vec<u64> = numbers.collect();
            let mut divided = numbers.clone();
            assert!(factor.divide(&mut divided, base, factor.multiply(max)));
            assert_eq!(divided, multiples);
            if odd == 1 && shift == 0 {
                continue;
            }
            for i in [0, 150, 299] {
                for bit in 0..64 {
                    let other = factor.multiply(multiples[i]) ^ 1 << bit;
                    if other % factor.multiply(1) == 0 || other > factor.multiply(max) {
                        continue;
                    }
                    let mut others = numbers.clone();
                    others[i] = base.wrapping_add(other);
                    let mut divided = others.clone();
                    assert!(!factor.divide(&mut divided, base, factor.multiply(max)));
                    assert_eq!(divided, others, "{odd} << {shift}, {i}: {bit}");
                }
            }
        }
    }
}

#[test]
fn repeated_numbers() {
    let mean = |i: usize| (i * 7919 % 1000) as f64 / 7.0;
    let len = 50_000;
    let size = roundtrip((0..len).map(|i| Some(mean(i))).collect());
    // Ten bits and a dictionary.
    assert!(size < len * 10 / 8 + 1000 * 8 + overhead(len), "{size}");
    let with_nulls = (0..len).map(|i| (i % 7 != 0).then(|| mean(i)));
    assert!(roundtrip(with_nulls.collect()) < len * 11 / 8 + 1000 * 8 + overhead(len));
    // Nulls before all values.
    roundtrip((0..len).map(|i| (i > 9000).then(|| mean(i))).collect());
    let large = |i: usize| (i * 7919 % 3000) as i64 * 0x1234_5678_9ABC + (i % 2) as i64;
    assert!(roundtrip((0..len).map(|i| Some(large(i))).collect()) < len * 3);
    roundtrip((0..len).map(|i| Some(mix(i % 500) as u32)).collect());
    // These do not repeat, or more and more the later they come.
    roundtrip((0..len).map(|i| Some(i as f64 / 7.0)).collect());
    roundtrip((0..len).map(|i| Some(mean(i % (i / 9 + 1)))).collect());
    roundtrip(
        (0..len)
            .map(|i| Some(i.max(len / 2) as f64 / 7.0))
            .collect(),
    );
    roundtrip::<f64>(
        (0..len)
            .map(|i| (i % 9 == 0).then_some(1e300 / 3.0))
            .collect(),
    );
}

#[test]
fn bitmaps() {
    let check = |is_one: &dyn Fn(usize) -> bool, len: usize| {
        let bitmap = Bitmap::from_iter((0..len).map(is_one));
        let compressed = CompressedBits::new(&bitmap);
        for rows in some_ranges(len) {
            assert_eq!(
                compressed.decompress(rows.clone()),
                bitmap.clone().sliced(rows.start, rows.len())
            );
        }
        let (rows, ends) = some_parts(len);
        let split = Split::new(&rows, &ends);
        for (rows, part) in split.parts().zip(compressed.split(split)) {
            let part = part.decompress(0..rows.len());
            assert!(
                part.iter()
                    .eq(rows.iter().map(|row| bitmap.get_bit(*row as usize)))
            );
        }
        // Starting in the middle of a byte.
        let other = bitmap.clone().sliced(len / 3, len / 2);
        let chunks = [&compressed, &CompressedBits::new(&other)];
        let has_other = |has_other: bool| has_other.then_some(chunks[1]);
        for other_is_missing in [false, true] {
            let chunks = [Some(chunks[0]), has_other(!other_is_missing)];
            for_each_way([len, other.len()], |places, rows| {
                let taken = unsafe { CompressedBits::take(&chunks, rows) };
                assert_eq!(taken.len(), places.len());
                for (i, at) in places.iter().enumerate() {
                    let row = at.row as usize;
                    let expected = match at.chunk {
                        0 => bitmap.get_bit(row),
                        _ => other_is_missing || other.get_bit(row),
                    };
                    assert_eq!(taken.get_bit(i), expected, "{at:?}");
                }
            });
        }
        compressed.size()
    };
    for len in [0, 1, 63, 64, 1000, 1024, 5000, 20_001] {
        let size = check(&|_| true, len);
        assert!(size <= 4 * len.div_ceil(1024));
        check(&|_| false, len);
        check(&|i| mix(i) % 2 == 0, len);
        check(&|i| i / 1500 % 2 == 0, len);
        for step in [5, 9, 15, 33, 250, 999] {
            let size = check(&|i| mix(i) % step == 0, len);
            assert!(size <= len / 8 + 4 * len.div_ceil(1024) + 128 + 32);
            check(&|i| mix(i) % step != 0, len);
            check(&|i| i as u64 % step == 0, len);
        }
    }
    assert!(check(&|i| mix(i) % 100 == 0, 20_001) < 20_001 / 8 / 4);
}

fn roundtrip_array(array: &BinaryViewArray, tokens: &SharedTokens) -> CompressedBinary {
    let compressed = CompressedBinary::new(array, tokens);
    for rows in some_ranges(array.len()) {
        let part = array.clone().sliced(rows.start, rows.len());
        let result = compressed.decompress(rows);
        let len = |view: &View| view.length as usize;
        assert_eq!(
            result.total_bytes_len(),
            result.views().iter().map(len).sum::<usize>()
        );
        assert!(result == part);
    }
    let other = array.clone().sliced(array.len() / 3, array.len() / 2);
    let chunks = [&compressed, &CompressedBinary::new(&other, tokens)];
    for_each_way([array.len(), other.len()], |places, rows| {
        let taken = unsafe { CompressedBinary::take(&chunks, rows) };
        assert_eq!(taken.len(), places.len());
        for (i, at) in places.iter().enumerate() {
            let expected = [array, &other][at.chunk as usize];
            assert_eq!(taken.get(i), expected.get(at.row as usize), "{at:?}");
        }
    });
    let (rows, ends) = some_parts(array.len());
    let split = Split::new(&rows, &ends);
    for (rows, part) in split.parts().zip(compressed.split(split)) {
        let part = part.decompress(0..rows.len());
        assert!(
            part.iter()
                .eq(rows.iter().map(|row| array.get(*row as usize)))
        );
    }
    compressed
}

/// Returns the bytes of all values, and the compressed ones.
fn roundtrip_binary<V: AsRef<[u8]>>(values: Vec<Option<V>>) -> (usize, CompressedBinary) {
    let array = BinaryViewArray::from_slice(&values);
    let compressed = roundtrip_array(&array, &SharedTokens::default());
    (array.total_bytes_len(), compressed)
}

/// A sentence of words that occur often.
fn sentence(i: usize) -> String {
    let words = "the quick brown fox jumps over some lazy dogs near a river bank while other \
                 foxes wait for their turn to cross it without getting wet";
    let words: Vec<_> = words.split(' ').collect();
    let num_words = mix(i) as usize % 9;
    let word = |j: usize| words[(mix(100 * i + j) >> 20) as usize % words.len()];
    (0..num_words).map(word).collect::<Vec<_>>().join(" ")
}

#[test]
fn strings() {
    let long = "a string that is not stored in the view";
    for num_values in [1, 7, 900, 100_000] {
        let value = |i: usize| format!("{}{}", i % num_values, &long[i % 30..]);
        let values = (0..5000).map(|i| (i % 5 != 1).then(|| value(i)));
        let (size, compressed) = roundtrip_binary(values.collect());
        assert!(compressed.size() * 2 < size);
    }
    roundtrip_binary::<String>(vec![]);
    roundtrip_binary::<String>(vec![None]);
    roundtrip_binary::<String>(vec![None; 2000]);
    roundtrip_binary(vec![Some(String::new()); 3]);
    roundtrip_binary((0..3000).map(|i| (i % 2 == 0).then(String::new)).collect());

    let (size, compressed) = roundtrip_binary((0..20_000).map(|i| Some(sentence(i))).collect());
    assert!(matches!(compressed.values, BinaryValues::Tokens(..)));
    assert!(compressed.size() * 3 < size);
    roundtrip_binary(
        (0..20_000)
            .map(|i| (i % 3 != 0).then(|| sentence(i)))
            .collect(),
    );

    // Bytes that no tokens make smaller.
    let values = (0..4000).map(|i| Some(mix(i).to_le_bytes()));
    let (_, compressed) = roundtrip_binary(values.collect());
    assert!(matches!(compressed.values, BinaryValues::Bytes(..)));
}

#[test]
fn any_bytes() {
    // All of them occur, also the one that ends values, and those that no token starts with.
    for first in [0u8, 250] {
        let value = |i: usize| {
            let mut value = sentence(i).into_bytes();
            for j in 0..mix(i) as usize % 4 {
                let place = mix(i + 7 * j) as usize % (value.len() + 1);
                value.insert(place, first.wrapping_add((mix(i + j) >> 30) as u8 % 6));
            }
            value
        };
        let (_, compressed) = roundtrip_binary((0..20_000).map(|i| Some(value(i))).collect());
        assert!(matches!(compressed.values, BinaryValues::Tokens(..)));
    }
    // Few different bytes, in values of any length.
    for bytes in [[0u8, 0xFF], [b'a', b'b'], [0xFF, 0xFE], [0, 1]] {
        let value = |i: usize| -> Vec<u8> {
            let len = mix(i) as usize % 40;
            (0..len)
                .map(|j| bytes[(mix(i * 41 + j / 3) >> 40) as usize % 2])
                .collect()
        };
        roundtrip_binary((0..5000).map(|i| Some(value(i))).collect());
        let long = |i: usize| -> Vec<u8> { (0..70).flat_map(|j| value(70 * i + j)).collect() };
        roundtrip_binary((0..300).map(|i| Some(long(i))).collect());
    }
    // Bytes that only occur in values that the sample does not have.
    let mut values: Vec<_> = (0..100_000)
        .map(|i| Some(sentence(i).into_bytes()))
        .collect();
    values[77_777] = Some((0..=u8::MAX).collect());
    values[99_999] = Some((0..=u8::MAX).rev().cycle().take(10_000).collect());
    roundtrip_binary(values);
}

#[test]
fn hexadecimal() {
    let digits = |i: usize, len: usize| -> String {
        (0..len.div_ceil(16))
            .map(|j| format!("{:016x}", mix(i * 31 + j)))
            .collect::<String>()[..len]
            .to_string()
    };
    let uuid = |i: usize| {
        let digits = digits(i, 32);
        let parts = [
            &digits[..8],
            &digits[8..12],
            &digits[13..16],
            &digits[16..20],
            &digits[20..],
        ];
        format!(
            "{}-{}-4{}-{}-{}",
            parts[0], parts[1], parts[2], parts[3], parts[4]
        )
    };
    let is_valid = |i: usize| i % 7 != 3;
    for len in [1, 7, 1000, 30_000] {
        let values = (0..len).map(|i| Some(uuid(i))).collect();
        let (_, compressed) = roundtrip_binary(values);
        if len >= 1000 {
            assert!(matches!(compressed.values, BinaryValues::Hex(..)));
            assert!(compressed.size() <= 16 * len + 200);
        }
        let values = (0..len)
            .map(|i| is_valid(i).then(|| uuid(i).to_uppercase()))
            .collect();
        roundtrip_binary(values);
    }
    // Any number of digits, with bytes in front of them so that they start anywhere in a word.
    for num_digits in (17..50).chain([64, 128, 200, 255, 256, 257, 300]) {
        let prefix = &"digest: "[..num_digits % 9];
        let value = |i: usize| format!("{prefix}{}", digits(i, num_digits));
        let (_, compressed) =
            roundtrip_binary((0..2000).map(|i| is_valid(i).then(|| value(i))).collect());
        if num_digits + prefix.len() <= 256 {
            assert!(
                matches!(compressed.values, BinaryValues::Hex(..)),
                "{num_digits}"
            );
            let size = 2000 * num_digits.div_ceil(2);
            assert!(compressed.size() <= size + 2000);
        }
    }
    // One value that the sample does not have is not like the others.
    for (i, other) in ["", "x", "0", "-", "é"].into_iter().enumerate() {
        for place in [0, 1, 1999] {
            let mut values: Vec<_> = (0..2000).map(|i| Some(digits(i, 40))).collect();
            let changed = values[place].as_mut().unwrap();
            match i {
                0 => changed.clear(),
                1 => changed.replace_range(39..40, other),
                2 => changed.push_str(other),
                3 => changed.replace_range(17..18, other),
                _ => changed.replace_range(20..22, other),
            }
            roundtrip_binary(values);
            let mut values: Vec<_> = (0..2000).map(|i| Some(digits(i, 40))).collect();
            let changed = values[place].as_mut().unwrap();
            *changed = changed.to_uppercase();
            roundtrip_binary(values);
        }
    }
    // The same digits in nearly all values.
    let value = |i: usize| format!("00c{}-{}", (i % 5000 == 4321) as u8, digits(i, 40));
    let (_, compressed) = roundtrip_binary((0..20_000).map(|i| Some(value(i))).collect());
    assert!(matches!(compressed.values, BinaryValues::Hex(..)));
}

#[test]
fn dictionaries() {
    // Many long values, which are compressed too.
    for num_values in [300, 3000] {
        let value = |i: usize| {
            let i = mix(i) as usize % num_values;
            format!(
                "https://example.org/{}/{}?q={}",
                sentence(i),
                i * 31,
                sentence(i + 7)
            )
        };
        let values = (0..20_000).map(|i| (i % 9 != 0).then(|| value(i)));
        let (size, compressed) = roundtrip_binary(values.collect());
        let BinaryValues::Dictionary(_, dictionary) = &compressed.values else {
            panic!("not a dictionary");
        };
        assert!(matches!(dictionary, Dictionary::Compressed(_)));
        assert!(compressed.size() * 10 < size);
    }
    // With numbers in the dictionary.
    let value = |i: usize| {
        format!(
            "a long prefix of {:09}",
            mix(mix(i) as usize % 2000) % 1_000_000_000
        )
    };
    let (_, compressed) = roundtrip_binary((0..20_000).map(|i| Some(value(i))).collect());
    assert!(matches!(compressed.values, BinaryValues::Dictionary(..)));
}

#[test]
fn shared_tokens() {
    let shared = SharedTokens::default();
    let tokens = |values: &[String]| {
        let array = BinaryViewArray::from_slice_values(values);
        match roundtrip_array(&array, &shared).values {
            BinaryValues::Tokens(_, _, tokens) => Some(tokens),
            BinaryValues::Bytes(..) => None,
            _ => unreachable!(),
        }
    };
    let texts = |text: &str, start: usize| -> Vec<_> {
        let text = |i: usize| format!("{text} {} {}", sentence(i), i * 7919 % 100_003);
        (start..start + 2000).map(text).collect()
    };
    let first = tokens(&texts("some text to compress", 0)).unwrap();
    let second = tokens(&texts("some text to compress", 5000)).unwrap();
    assert!(Arc::ptr_eq(&first, &second));
    // The tokens do not fit these, so there are others after some of them.
    let upper = texts("QUITE DIFFERENT VALUES", 0)
        .into_iter()
        .map(|text| text.to_uppercase());
    let upper = upper.collect::<Vec<_>>();
    let array = BinaryViewArray::from_slice_values(&upper);
    (0..9_000_000 / array.total_bytes_len())
        .for_each(|_| _ = CompressedBinary::new(&array, &shared));
    let other = tokens(&upper).unwrap();
    assert!(!Arc::ptr_eq(&first, &other));
    let random = |i: usize| {
        let char = |j: usize| char::from(33 + (mix(99 * i + j) >> 32) as u8 % 90);
        (0..12).map(char).collect::<String>()
    };
    tokens(&(0..2000).map(random).collect::<Vec<_>>());
    tokens(&texts("some text to compress", 0));
}

#[test]
fn encoder_of_tokens() {
    for num_values in [500, 5_000, 50_000] {
        let values: Vec<String> = (0..num_values).map(sentence).collect();
        let num_bytes = values.iter().map(String::len).sum();
        let sample = Sample::new(|i| values[i].as_bytes(), values.len(), num_bytes);
        let encoder = Encoder::find(&sample, num_bytes);
        let same = Encoder::of_tokens(&encoder.tokens());
        let encode = |encoder: &Encoder| encoder.encode(|i| values[i].as_bytes(), values.len());
        assert_eq!(encode(&encoder), encode(&same));
    }
}

#[test]
fn numbers() {
    for prefix in ["", "id-", "a prefix that is long 7", "42"] {
        let value = |i: usize| format!("{prefix}{:09}", i * 7919);
        let values = |f: &dyn Fn(usize) -> Option<String>| (0..3000).map(f).collect::<Vec<_>>();
        let is_number =
            |compressed: CompressedBinary| matches!(compressed.values, BinaryValues::Numbers(..));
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
        let day = 1 + i / 86400;
        Some(format!("2025-01-{day:02}T{h:02}:{m:02}:{s:02}.000000Z"))
    };
    let (size, compressed) = roundtrip_binary((80_000..100_000).map(time).collect());
    assert!(matches!(compressed.values, BinaryValues::Numbers(..)));
    assert!(compressed.size() < size / 20);

    let digits = (0..2000).map(|i| Some(format!("{:030}", i * 1_000_003)));
    roundtrip_binary(digits.collect());

    // Each of a few values is stored once, but numbers take less than many of them.
    let time = |i: usize| {
        let i = mix(i) as usize;
        format!("{:02}:{:02}:{:02}", i % 24, i / 24 % 60, i / 1440 % 60)
    };
    let (_, compressed) = roundtrip_binary((0..100_000).map(|i| Some(time(i % 9000))).collect());
    assert!(matches!(compressed.values, BinaryValues::Numbers(..)));
    let (_, compressed) = roundtrip_binary((0..100_000).map(|i| Some(time(i % 900))).collect());
    assert!(matches!(compressed.values, BinaryValues::Dictionary(..)));
}

#[test]
fn numbers_in_any_place() {
    for len in [1, 5, 8, 11, 12, 13, 16, 17, 32, 33, 50] {
        for first in (0..len).step_by(1 + len / 10) {
            for num_digits in [1, 4, 9, 20] {
                let last = len.min(first + num_digits) - 1;
                let value = |i: usize| {
                    let mut number = mix(i);
                    let mut value: Vec<u8> = (b'a'..=b'z').cycle().take(len).collect();
                    for digit in value[first..=last].iter_mut().rev() {
                        *digit = b'0' + (number % 10) as u8;
                        number /= 10;
                    }
                    if first % 2 == 1 && first + 2 < len {
                        // Two numbers.
                        value[first + 2] = b':';
                    }
                    value
                };
                roundtrip_binary((0..1100).map(|i| (i % 11 != 3).then(|| value(i))).collect());
                // One that does not fit, in any place.
                let mut values: Vec<_> = (0..1100).map(|i| Some(value(i))).collect();
                values[999].as_mut().unwrap()[(first * 7 + num_digits) % len] = b'?';
                roundtrip_binary(values);
            }
        }
    }
}

#[test]
fn single_values() {
    let long: String = (0..10_000).map(|i| i.to_string()).collect();
    for value in [None, Some(""), Some("short"), Some(long.as_str())] {
        // Compressing a long one is slower than anything else that is done with it.
        let (_, compressed) = roundtrip_binary(vec![value]);
        assert!(matches!(
            compressed.values,
            BinaryValues::Dictionary(_, Dictionary::Views(_))
        ));
    }
}
