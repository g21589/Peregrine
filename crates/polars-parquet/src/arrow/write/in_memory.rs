//! Columns that stay in memory, stored as in a Parquet file.

use std::io::Cursor;
use std::ops::Range;

use polars_arrow::array::{Array, BinaryViewArray, BooleanArray, PrimitiveArray};
use polars_arrow::bitmap::Bitmap;
use polars_arrow::compute::aggregate::estimated_bytes_size;
use polars_arrow::compute::concatenate::concatenate;
use polars_arrow::datatypes::{ArrowDataType, Field};
use polars_arrow::types::NativeType;
use polars_buffer::Buffer;
use polars_error::PolarsResult;
use polars_utils::pl_str::PlSmallStr;

use super::dictionary::encode_as_dictionary_optional;
use super::{
    Encoding, Nested, StatisticsOptions, Version, WriteOptions, array_to_pages, to_parquet_type,
    utils,
};
use crate::arrow::read::{Filter, column_iter_to_arrays};
use crate::parquet::CowBuffer;
use crate::parquet::compression::{self, Compression, CompressionOptions};
use crate::parquet::error::ParquetResult;
use crate::parquet::metadata::Descriptor;
use crate::parquet::page::{CompressedDataPage, CompressedPage, DataPage, DataPageHeader, Page};
use crate::parquet::read::{BasicDecompressor, PageMetaData, PageReader};
use crate::parquet::schema::types::{ParquetType, PrimitiveType};
use crate::parquet::write::compress;
use crate::parquet::write::page::write_page;

/// The size of a page before it is compressed. To read some of the rows takes all pages that they
/// are in, so these are smaller than in files.
const PAGE_BYTES: usize = 128 << 10;

/// The pages of a column without nesting, as in the column chunk of a Parquet file.
pub struct InMemoryColumn {
    pages: Buffer<u8>,
    len: usize,
    is_optional: bool,
    compression: Compression,
    decoded_size: usize,
}

impl InMemoryColumn {
    /// Supports arrays of numbers of up to 64 bits, of booleans, and of [`BinaryViewArray`].
    pub fn new(array: &dyn Array, compression: CompressionOptions) -> PolarsResult<Self> {
        let is_optional = array.null_count() > 0;
        let mut pages = Vec::new();
        let mut scratch = Vec::new();
        for page in encode(
            array,
            primitive_type(array.dtype(), is_optional)?,
            compression,
        )? {
            push_page(page?, compression, &mut scratch, &mut pages)?;
        }
        pages.shrink_to_fit();
        Ok(Self {
            pages: pages.into(),
            len: array.len(),
            is_optional,
            compression: compression.into(),
            decoded_size: match array.as_any().downcast_ref::<BinaryViewArray>() {
                Some(array) => size_of_val(&**array.views()) + array.total_bytes_len(),
                None => estimated_bytes_size(array),
            },
        })
    }

    /// Reads some of the rows. The type must be that of the array that this is from.
    pub fn read(&self, dtype: ArrowDataType, rows: Range<usize>) -> PolarsResult<Box<dyn Array>> {
        assert!(rows.start <= rows.end && rows.end <= self.len);
        let type_ = primitive_type(&dtype, self.is_optional)?;
        let meta = PageMetaData::new(
            0,
            self.len as i64,
            self.compression,
            Descriptor {
                primitive_type: type_.clone(),
                max_def_level: self.is_optional as i16,
                max_rep_level: 0,
            },
        );
        let pages = Cursor::new(self.pages.clone());
        let pages = PageReader::new_with_page_meta(pages, meta, Vec::new(), usize::MAX);
        let pages = BasicDecompressor::new(pages, Vec::new());
        let field = Field::new(PlSmallStr::EMPTY, dtype, self.is_optional);
        let filter = (rows.len() < self.len).then_some(Filter::Range(rows));
        let (mut arrays, _) = column_iter_to_arrays(vec![pages], vec![&type_], field, filter)?;
        if arrays.len() == 1 {
            return Ok(arrays.pop().unwrap());
        }
        concatenate(&arrays.iter().map(|array| &**array).collect::<Vec<_>>())
    }

    /// The number of bytes that this takes up in memory.
    pub fn size(&self) -> usize {
        self.pages.len()
    }

    /// About how many bytes the array takes up.
    pub fn decoded_size(&self) -> usize {
        self.decoded_size
    }
}

fn primitive_type(dtype: &ArrowDataType, is_optional: bool) -> PolarsResult<PrimitiveType> {
    let field = Field::new(PlSmallStr::EMPTY, dtype.clone(), is_optional);
    match to_parquet_type(&field)? {
        ParquetType::PrimitiveType(type_) => Ok(type_),
        ParquetType::GroupType { .. } => unreachable!("{dtype:?} is nested"),
    }
}

/// Adds a page with its header. Pages that hardly get smaller are not compressed, as that only
/// takes time when they are read.
fn push_page(
    page: Page,
    compression: CompressionOptions,
    scratch: &mut Vec<u8>,
    out: &mut Vec<u8>,
) -> ParquetResult<()> {
    let page = match page {
        Page::Data(mut page) if compression != CompressionOptions::Uncompressed => {
            let DataPageHeader::V2(header) = &mut page.header else {
                unreachable!()
            };
            // Required by the format. There are no repetition levels.
            let levels = header.definition_levels_byte_length as usize;
            let (len, num_values) = (page.buffer.len(), page.buffer.len() - levels);
            scratch.clear();
            scratch.extend_from_slice(&page.buffer[..levels]);
            compression::compress(compression, &page.buffer[levels..], scratch)?;
            let is_smaller = scratch.len() - levels < num_values - num_values / 16;
            header.is_compressed = Some(is_smaller);
            let buffer = match is_smaller {
                true => CowBuffer::Owned(std::mem::take(scratch)),
                false => page.buffer,
            };
            let mut page = CompressedPage::Data(CompressedDataPage::new(
                page.header,
                buffer,
                compression.into(),
                len,
                page.descriptor,
                page.num_rows.unwrap(),
                page.num_nulls.unwrap(),
            ));
            write_page(out, out.len() as u64, &page, None)?;
            *scratch = std::mem::take(page.buffer_mut());
            return Ok(());
        },
        page => compress(page, Vec::new(), compression)?,
    };
    write_page(out, out.len() as u64, &page, None)?;
    Ok(())
}

type Pages = Box<dyn Iterator<Item = PolarsResult<Page>>>;

/// Encodes the values with the encoding that is likely to take the least space.
fn encode(
    array: &dyn Array,
    type_: PrimitiveType,
    compression: CompressionOptions,
) -> PolarsResult<Pages> {
    let options = WriteOptions {
        statistics: StatisticsOptions::empty(),
        version: Version::V2,
        compression,
        data_page_size: Some(PAGE_BYTES),
    };
    let len = array.len();
    let is_optional = array.null_count() > 0;
    let nested = [Nested::primitive(
        array.validity().cloned(),
        is_optional,
        len,
    )];
    let to_dictionary = |array: &dyn Array| {
        encode_as_dictionary_optional(array, &nested, type_.clone(), options, true)
            .transpose()
            .map(|pages| pages.map(|pages| Box::new(pages) as Pages))
    };
    let to_pages = |encoding| -> PolarsResult<Pages> {
        Ok(Box::new(array_to_pages(
            array,
            type_.clone(),
            &nested,
            options,
            encoding,
        )?))
    };

    if array.as_any().is::<BooleanArray>() {
        return to_pages(Encoding::Rle);
    }
    if let Some(array) = array.as_any().downcast_ref::<BinaryViewArray>() {
        let mean_len = array.total_bytes_len() / len.max(1);
        let bits = 8 * mean_len + 8;
        if is_worth_a_dictionary(array, mean_len + size_of::<u32>(), bits)
            && let Some(pages) = to_dictionary(array)?
        {
            return Ok(pages);
        }
        return to_pages(Encoding::DeltaLengthByteArray);
    }
    macro_rules! floats {
        ($T:ty, $Bits:ty) => {
            if let Some(array) = array.as_any().downcast_ref::<PrimitiveArray<$T>>() {
                // As integers, so that values with other bits stay different.
                let bits = array.clone().transmute::<$Bits>();
                if is_worth_a_dictionary(&bits, size_of::<$T>(), <$Bits>::BITS as usize)
                    && let Some(pages) = to_dictionary(&bits)?
                {
                    return Ok(pages);
                }
                if compression == CompressionOptions::Uncompressed {
                    return to_pages(Encoding::Plain);
                }
                return Ok(Box::new(split_pages(bits, type_, options)));
            }
        };
    }
    floats!(f32, u32);
    floats!(f64, u64);

    macro_rules! integers {
        ($($T:ty),+) => {
            $(if let Some(array) = array.as_any().downcast_ref::<PrimitiveArray<$T>>() {
                // Parquet has no smaller integers.
                let size = size_of::<$T>().max(size_of::<i32>());
                let bits = bits_of_deltas(array.values(), |value| *value as i64);
                if is_worth_a_dictionary(array, size, bits)
                    && let Some(pages) = to_dictionary(array)?
                {
                    return Ok(pages);
                }
                return to_pages(Encoding::DeltaBinaryPacked);
            })+
        };
    }
    integers!(i8, i16, i32, i64, u8, u16, u32, u64);
    unreachable!("no encoding for {:?}", array.dtype())
}

/// Whether a dictionary takes less space, given the size of a value in it, and the bits that a value
/// takes without one.
fn is_worth_a_dictionary(array: &dyn Array, size: usize, bits: usize) -> bool {
    /// Values that take so few bits cannot get much smaller.
    const MIN_BITS: usize = 6;
    /// The dictionary is read for any of the rows, so it has to be small.
    const MAX_FRACTION: usize = 4;

    let len = array.len();
    if bits <= MIN_BITS || len == 0 {
        return false;
    }
    let num_different = polars_compute::cardinality::estimate_cardinality(array).max(1);
    let bits_of_index = num_different.next_power_of_two().ilog2() as usize;
    let size_of_dictionary = num_different * size;
    size_of_dictionary <= len * size / MAX_FRACTION
        && size_of_dictionary + len * bits_of_index / 8 < len * bits / 8
}

/// About how many bits `DELTA_BINARY_PACKED` takes for each of the values.
fn bits_of_deltas<T>(values: &[T], to_int: impl Fn(&T) -> i64) -> usize {
    /// That of the blocks of the encoding.
    const BLOCK: usize = 256;
    const NUM_SAMPLES: usize = 16;

    let step = (values.len() / NUM_SAMPLES).max(BLOCK);
    let (mut bits, mut num_blocks) = (0, 0);
    for values in values.chunks(step) {
        let values = &values[..values.len().min(BLOCK)];
        let deltas = values
            .windows(2)
            .map(|pair| to_int(&pair[1]).wrapping_sub(to_int(&pair[0])));
        let (min, max) = deltas.fold((i64::MAX, i64::MIN), |(min, max), delta| {
            (min.min(delta), max.max(delta))
        });
        if min <= max {
            bits += (u64::BITS - max.abs_diff(min).leading_zeros()) as usize;
            num_blocks += 1;
        }
    }
    bits / num_blocks.max(1)
}

/// Encodes the pages with `BYTE_STREAM_SPLIT`, for numbers that this only reorders the bytes of, so
/// that they can be compressed.
fn split_pages<T: NativeType>(
    array: PrimitiveArray<T>,
    type_: PrimitiveType,
    options: WriteOptions,
) -> impl Iterator<Item = PolarsResult<Page>> {
    let rows = PAGE_BYTES / size_of::<T>();
    (0..array.len()).step_by(rows).map(move |start| {
        let array = array.clone().sliced(start, rows.min(array.len() - start));
        split_page(&array, type_.clone(), options).map(Page::Data)
    })
}

fn split_page<T: NativeType>(
    array: &PrimitiveArray<T>,
    type_: PrimitiveType,
    options: WriteOptions,
) -> PolarsResult<DataPage> {
    let is_optional = crate::arrow::read::schema::is_nullable(&type_.field_info);
    let (len, num_nulls) = (array.len(), array.null_count());
    let mut buffer = Vec::with_capacity(size_of_val(&**array.values()) + len / 8 + 16);
    let validity: Option<&Bitmap> = array.validity();
    utils::write_def_levels(&mut buffer, is_optional, validity, len, options.version)?;
    let num_bytes_of_levels = buffer.len();
    if num_nulls == 0 {
        split_bytes(array.values(), &mut buffer);
    } else {
        let values: Vec<T> = array.non_null_values_iter().collect();
        split_bytes(&values, &mut buffer);
    }
    utils::build_plain_page(
        buffer,
        len,
        len,
        num_nulls,
        0,
        num_bytes_of_levels,
        None,
        type_,
        options,
        Encoding::ByteStreamSplit,
    )
}

/// Adds the first bytes of all values, then the second ones, and so on.
fn split_bytes<T: NativeType>(values: &[T], out: &mut Vec<u8>) {
    for i in 0..size_of::<T>() {
        out.extend(values.iter().map(|value| value.to_le_bytes().as_ref()[i]));
    }
}

#[cfg(test)]
mod tests {
    use polars_arrow::array::{MutableBinaryViewArray, StaticArray};
    use polars_utils::compression::{BrotliLevel, GzipLevel, ZstdLevel};
    use polars_utils::total_ord::TotalEq;

    use super::*;

    const LEN: usize = 40_000;

    fn compressions() -> [CompressionOptions; 7] {
        [
            CompressionOptions::Uncompressed,
            CompressionOptions::Snappy,
            CompressionOptions::Lz4Raw,
            CompressionOptions::Zstd(None),
            CompressionOptions::Zstd(Some(ZstdLevel::try_new(1).unwrap())),
            CompressionOptions::Gzip(Some(GzipLevel::try_new(1).unwrap())),
            CompressionOptions::Brotli(Some(BrotliLevel::try_new(1).unwrap())),
        ]
    }

    /// Checks some of the rows with all algorithms, and returns the sizes.
    fn check(array: &dyn Array, is_same: impl Fn(&dyn Array, &dyn Array) -> bool) -> Vec<usize> {
        let len = array.len();
        let ranges = [
            0..len,
            0..0,
            0..len.min(5),
            len / 3..len / 2,
            len - len.min(1)..len,
        ];
        let sizes = compressions().into_iter().map(|compression| {
            let column = InMemoryColumn::new(array, compression).unwrap();
            for rows in ranges.clone() {
                let read = column.read(array.dtype().clone(), rows.clone()).unwrap();
                let expected = array.sliced(rows.start, rows.len());
                assert_eq!(read.dtype(), array.dtype());
                assert_eq!(read.null_count(), expected.null_count());
                assert!(
                    is_same(&*read, &*expected),
                    "{:?} {compression:?} {rows:?}",
                    array.dtype(),
                );
            }
            column.size()
        });
        sizes.collect()
    }

    fn validities(len: usize) -> [Option<Bitmap>; 4] {
        [
            None,
            Some((0..len).map(|i| i % 7 != 0).collect()),
            Some((0..len).map(|i| i / 1000 % 2 == 0).collect()),
            Some((0..len).map(|_| false).collect()),
        ]
    }

    fn check_numbers<T: NativeType + TotalEq>(values: impl Fn(u64) -> T) -> Vec<usize> {
        let mut sizes = Vec::new();
        for len in [0, 1, 300, LEN] {
            let array: Vec<T> = (0..len as u64).map(&values).collect();
            for validity in validities(len) {
                let array = PrimitiveArray::from_vec(array.clone()).with_validity(validity);
                let all = check(&array, |a, b| {
                    let (a, b) = (a.as_any(), b.as_any());
                    let a: &PrimitiveArray<T> = a.downcast_ref().unwrap();
                    let b: &PrimitiveArray<T> = b.downcast_ref().unwrap();
                    a.iter().zip(b.iter()).all(|pair| match pair {
                        // All bits.
                        (Some(a), Some(b)) => a.to_le_bytes().as_ref() == b.to_le_bytes().as_ref(),
                        (a, b) => a.is_none() && b.is_none(),
                    })
                });
                if len == LEN && array.validity().is_none() {
                    sizes = all;
                }
            }
        }
        sizes
    }

    fn random(i: u64) -> u64 {
        let i = (i ^ (i >> 30))
            .wrapping_add(0x9E37_79B9)
            .wrapping_mul(0xBF58_476D_1CE4_E5B9);
        (i ^ (i >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB) ^ (i >> 31)
    }

    #[test]
    fn test_integers() {
        macro_rules! check_type {
            ($($T:ty),+) => {
                $({
                    check_numbers(|i| random(i) as $T);
                    check_numbers(|i| [<$T>::MIN, <$T>::MAX, 0, 1][random(i) as usize % 4]);
                    let sizes = check_numbers(|i| (random(i) % 100) as $T);
                    // Seven bits for each.
                    assert!(sizes.iter().all(|size| *size < LEN * 9 / 8), "{sizes:?}");
                    let sizes = check_numbers(|i| (i / 1000) as $T);
                    assert!(sizes.iter().all(|size| *size < LEN / 20), "{sizes:?}");
                })+
            };
        }
        check_type!(i8, i16, i32, i64, u8, u16, u32, u64);
        // Repeated numbers that are far from each other.
        let sizes = check_numbers(|i| random(random(i) % 200));
        assert!(sizes.iter().all(|size| *size < LEN * 5 / 4), "{sizes:?}");
    }

    #[test]
    fn test_floats() {
        let special = [f64::NAN, -f64::NAN, -0.0, 0.0, f64::INFINITY, f64::MIN, 1.5];
        let special_f32 = special.map(|value| value as f32);
        for sizes in [
            check_numbers(|i| special[random(i) as usize % 7]),
            check_numbers(|i| special_f32[random(i) as usize % 7]),
        ] {
            assert!(sizes.iter().all(|size| *size < LEN), "{sizes:?}");
        }
        check_numbers(|i| f64::from_bits(random(i)));
        check_numbers(|i| f32::from_bits(random(i) as u32));
        // The first bytes are about the same.
        let sizes = check_numbers(|i| 1000.0 + (random(i) % 1_000_000) as f64 / 1e6);
        assert!(sizes[3] < LEN * 7, "{sizes:?}");
    }

    #[test]
    fn test_booleans() {
        for len in [0, 1, 300, LEN] {
            for validity in validities(len) {
                for step in [1, 500] {
                    let values = (0..len as u64).map(|i| random(i / step) % 3 == 0).collect();
                    let array = BooleanArray::new(ArrowDataType::Boolean, values, validity.clone());
                    check(&array, |a, b| {
                        let (a, b) = (a.as_any(), b.as_any());
                        let a: &BooleanArray = a.downcast_ref().unwrap();
                        let b: &BooleanArray = b.downcast_ref().unwrap();
                        a.iter().eq(b.iter())
                    });
                }
            }
        }
    }

    #[test]
    fn test_binary() {
        let texts: [fn(u64) -> String; 4] = [
            |i| format!("{}", random(i) % 50),
            |i| format!("one of a few long strings {}", random(i) % 50),
            |i| "x".repeat(random(i) as usize % 40) + &i.to_string(),
            |_| String::new(),
        ];
        for text in texts {
            for len in [0, 1, 300, LEN] {
                let values: Vec<_> = (0..len as u64).map(text).collect();
                let array: BinaryViewArray = MutableBinaryViewArray::from_values_iter(
                    values.iter().map(|value| value.as_bytes()),
                )
                .into();
                for validity in validities(len) {
                    let array = array.clone().with_validity_typed(validity);
                    check(&array, |a, b| {
                        let (a, b) = (a.as_any(), b.as_any());
                        let a: &BinaryViewArray = a.downcast_ref().unwrap();
                        let b: &BinaryViewArray = b.downcast_ref().unwrap();
                        a.iter().eq(b.iter())
                    });
                }
            }
        }
    }

    #[test]
    fn test_slices() {
        let array = PrimitiveArray::from_vec((0..LEN as i64).collect());
        let array = array.with_validity(Some((0..LEN).map(|i| i % 3 == 0).collect()));
        let sliced = array.clone().sliced(1003, 5000);
        let column = InMemoryColumn::new(&sliced, CompressionOptions::Lz4Raw).unwrap();
        let read = column.read(ArrowDataType::Int64, 10..4000).unwrap();
        let read: &PrimitiveArray<i64> = read.as_any().downcast_ref().unwrap();
        assert!(read.iter().eq(array.sliced(1013, 3990).iter()));
    }
}
