use std::ops::Range;

use polars_arrow::array::builder::ShareStrategy;
use polars_arrow::array::{
    Array, BinaryViewArray, BooleanArray, ListArray, PrimitiveArray, StructArray, Utf8ViewArray,
};
use polars_arrow::bitmap::Bitmap;
use polars_arrow::datatypes::ArrowDataType;
use polars_arrow::offset::OffsetsBuffer;
use polars_arrow::types::NativeType;
use polars_core::frame::DataFrame;
use polars_core::prelude::{Column, CompatLevel, DataType, IdxSize, PlSmallStr, Series};
use polars_core::series::IsSorted;
use polars_core::series::builder::SeriesBuilder;
use polars_io::ipc::{IpcCompression, IpcStreamReader, IpcStreamWriter};
use polars_io::{SerReader, SerWriter};
use polars_utils::compression::ZstdLevel;

use crate::codec::{
    CompressedBinary, CompressedPrimitive, SharedSymbols, compact, slice_validity, take_bits,
    take_validity, validity_size,
};
pub use crate::codec::{RowRef, RowRun, Rows};

/// A [`DataFrame`] that is packed into less memory.
///
/// Peregrine never writes intermediate data to disk. Where Polars spills a frame to a file,
/// Peregrine keeps it here.
pub struct CompressedFrame {
    height: usize,
    columns: Vec<CompressedColumn>,
    size: usize,
}

/// What similar frames have in common when they are compressed.
#[derive(Default)]
pub struct SharedTables {
    columns: Vec<SharedSymbols>,
}

impl SharedTables {
    pub fn new(num_columns: usize) -> Self {
        let mut columns = Vec::new();
        columns.resize_with(num_columns, Default::default);
        Self { columns }
    }
}

struct CompressedColumn {
    name: PlSmallStr,
    dtype: DataType,
    sorted: IsSorted,
    values: Values,
}

enum Values {
    Primitive(CompressedPrimitive),
    /// The upper and lower halves of 128-bit integers.
    Wide(CompressedPrimitive, CompressedPrimitive),
    Boolean(Bitmap, Option<Bitmap>),
    Binary(CompressedBinary),
    /// The offsets of the lists, and the values of all of them. Only the whole column can be read.
    List {
        offsets: CompressedPrimitive,
        validity: Option<Bitmap>,
        values: Box<Values>,
    },
    /// The fields. Only the whole column can be read.
    Struct {
        len: usize,
        validity: Option<Bitmap>,
        fields: Vec<Values>,
    },
    /// For types that have no format of their own. Only the whole column can be read.
    Ipc(Box<[u8]>),
    /// As `Ipc`, but not compressed, so that rows can be read. Also for what IPC cannot hold.
    Raw(Series),
}

/// Calls the closure with the native type of a physical type that [`CompressedPrimitive`]
/// supports.
macro_rules! with_packable {
    ($dtype:expr, $default:expr, | $_:tt $T:ident | $($body:tt)*) => {{
        macro_rules! with {
            ($_ $T:ident) => {{
                $($body)*
            }};
        }
        match $dtype {
            DataType::Int8 => with!(i8),
            DataType::Int16 => with!(i16),
            DataType::Int32 => with!(i32),
            DataType::Int64 => with!(i64),
            DataType::UInt8 => with!(u8),
            DataType::UInt16 => with!(u16),
            DataType::UInt32 => with!(u32),
            DataType::UInt64 => with!(u64),
            DataType::Float32 => with!(f32),
            DataType::Float64 => with!(f64),
            _ => $default,
        }
    }};
}

impl CompressedFrame {
    pub fn new(df: &DataFrame) -> Self {
        Self::compress(df, false, &SharedTables::default())
    }

    /// As [`new`](Self::new), for one of many frames with the same columns and similar values. This
    /// is faster for small ones.
    pub fn new_similar(df: &DataFrame, tables: &SharedTables) -> Self {
        Self::compress(df, false, tables)
    }

    /// Unlike a frame from [`new`](Self::new), this one can be used in [`CompressedChunks`].
    /// Columns of nested types are not compressed.
    pub fn new_indexable(df: &DataFrame) -> Self {
        Self::compress(df, true, &SharedTables::default())
    }

    fn compress(df: &DataFrame, indexable: bool, tables: &SharedTables) -> Self {
        let columns = df.columns().iter().enumerate().map(|(i, column)| {
            let own = SharedSymbols::default();
            let symbols = tables.columns.get(i).unwrap_or(&own);
            CompressedColumn::new(column, indexable, symbols)
        });
        let columns: Vec<_> = columns.collect();
        Self {
            height: df.height(),
            size: columns.iter().map(|column| column.values.size()).sum(),
            columns,
        }
    }

    pub fn decompress(&self) -> DataFrame {
        let columns = self
            .columns
            .iter()
            .map(|c| c.decompress(0..self.height))
            .collect();
        // SAFETY: the columns are those of a frame of this height.
        unsafe { DataFrame::new_unchecked(self.height, columns) }
    }

    pub fn decompress_column(&self, name: &str) -> Option<Column> {
        let column = self.columns.iter().find(|column| column.name == name)?;
        Some(column.decompress(0..self.height))
    }

    /// Panics if there is no column with this index.
    pub fn decompress_column_at(&self, i: usize) -> Column {
        self.columns[i].decompress(0..self.height)
    }

    /// Some of the rows of a column. Panics if there is no column with this index.
    pub fn decompress_rows_of_column(&self, i: usize, rows: Range<usize>) -> Column {
        self.columns[i].decompress(rows)
    }

    /// Whether some of the rows can be read without reading the others.
    pub fn can_decompress_rows(&self) -> bool {
        (self.columns.iter()).all(|column| !matches!(column.values, Values::Ipc(_)))
    }

    /// Whether all columns are flagged as sorted.
    pub fn is_flagged_as_sorted(&self) -> bool {
        self.columns.iter().all(|c| c.sorted != IsSorted::Not)
    }

    /// The number of bytes this takes up in memory.
    pub fn size(&self) -> usize {
        self.size
    }

    /// About how many bytes it takes up when it is not compressed.
    pub fn decompressed_size(&self) -> usize {
        let columns = self.columns.iter();
        let size = |c: &CompressedColumn| {
            (c.values).decompressed_size(&c.dtype.to_physical(), self.height)
        };
        columns.map(size).sum()
    }

    pub fn height(&self) -> usize {
        self.height
    }

    /// The number of columns.
    pub fn width(&self) -> usize {
        self.columns.len()
    }

    /// Whether any row can be read without the others, which is so unless there are columns of
    /// nested types.
    pub fn is_indexable(&self) -> bool {
        let mut values = self.columns.iter().map(|column| &column.values);
        values.all(|values| match values {
            Values::Primitive(_) | Values::Wide(..) | Values::Boolean(..) | Values::Binary(_) => {
                true
            },
            Values::List { .. } | Values::Struct { .. } | Values::Ipc(_) | Values::Raw(_) => false,
        })
    }

    /// Reads rows of the first column from frames with the same columns, which have to be
    /// [indexable](Self::is_indexable).
    ///
    /// # Safety
    /// The rows must be in-bounds.
    pub unsafe fn take_first_column(frames: &[Self], rows: Rows) -> Column {
        let chunks: Vec<_> = frames.iter().map(|frame| &frame.columns[0]).collect();
        unsafe { CompressedColumn::take(&chunks, rows) }
    }
}

/// Frames with the same columns that follow each other, of which any row can be read.
pub struct CompressedChunks {
    chunks: Vec<CompressedFrame>,
    /// The number of the first row of every chunk, and the height.
    offsets: Vec<usize>,
    /// The chunk that the first of every `2^shift` rows is in.
    chunk_of: Vec<u32>,
    shift: u32,
}

impl CompressedChunks {
    /// The frames must be from [`CompressedFrame::new_indexable`]. Panics if there is none.
    pub fn new(chunks: Vec<CompressedFrame>) -> Self {
        assert!(!chunks.is_empty());
        let mut offsets = vec![0];
        for chunk in &chunks {
            offsets.push(offsets.last().unwrap() + chunk.height);
        }
        let height = *offsets.last().unwrap();
        // About four entries for a chunk.
        let shift = (height / (4 * chunks.len())).max(1).ilog2();
        let mut chunk = 0;
        let chunk_of = (0..height.div_ceil(1 << shift))
            .map(|i| {
                while offsets[chunk + 1] <= i << shift {
                    chunk += 1;
                }
                chunk as u32
            })
            .collect();
        Self {
            chunks,
            offsets,
            chunk_of,
            shift,
        }
    }

    pub fn chunks(&self) -> &[CompressedFrame] {
        &self.chunks
    }

    pub fn into_chunks(self) -> Vec<CompressedFrame> {
        self.chunks
    }

    pub fn height(&self) -> usize {
        *self.offsets.last().unwrap()
    }

    pub fn size(&self) -> usize {
        self.chunks.iter().map(|chunk| chunk.size).sum()
    }

    /// Where a row is.
    #[inline(always)]
    fn find(&self, row: usize) -> RowRef {
        let mut chunk = self.chunk_of[row >> self.shift] as usize;
        while self.offsets[chunk + 1] <= row {
            chunk += 1;
        }
        RowRef {
            chunk: chunk as u32,
            row: (row - self.offsets[chunk]) as u32,
        }
    }

    /// Reads these columns of the given rows. Panics if a row is out of bounds or a column does
    /// not exist.
    pub fn take(&self, rows: &[IdxSize], names: &[PlSmallStr]) -> DataFrame {
        #[allow(clippy::unnecessary_cast)]
        let rows: Vec<RowRef> = rows.iter().map(|row| self.find(*row as usize)).collect();
        // SAFETY: `find` checks the bounds.
        let columns = names
            .iter()
            .map(|name| unsafe { self.take_column(Rows::Single(&rows), name) });
        // SAFETY: the columns have a value for every row.
        unsafe { DataFrame::new_unchecked(rows.len(), columns.collect()) }
    }

    /// Where rows are that go up. This takes long if they do not. Panics if a row is out of bounds.
    pub fn find_ascending(&self, rows: &[IdxSize]) -> AscendingRows {
        let mut runs = Vec::new();
        let mut in_chunk = Vec::with_capacity(rows.len());
        while in_chunk.len() < rows.len() {
            let rest = &rows[in_chunk.len()..];
            #[allow(clippy::unnecessary_cast)]
            let chunk = self.find(rest[0] as usize).chunk;
            let range = self.offsets[chunk as usize]..self.offsets[chunk as usize + 1];
            #[allow(clippy::unnecessary_cast)]
            let is_inside = |row: &&IdxSize| range.contains(&(**row as usize));
            #[allow(clippy::unnecessary_cast)]
            let numbers = rest
                .iter()
                .take_while(is_inside)
                .map(|row| (*row as usize - range.start) as u32);
            in_chunk.extend(numbers);
            runs.push(RowRun {
                chunk,
                end: in_chunk.len() as u32,
            });
        }
        AscendingRows {
            rows: in_chunk,
            runs,
        }
    }

    /// Reads a column of rows that were found in these chunks. This is faster than
    /// [`take`](Self::take), as the values are read in the order in which they are stored. Panics if
    /// the column does not exist.
    pub fn take_ascending(&self, rows: &AscendingRows, name: &PlSmallStr) -> Column {
        // SAFETY: `find_ascending` checks the bounds.
        unsafe { self.take_column(Rows::Runs(&rows.rows, &rows.runs), name) }
    }

    /// # Safety
    /// The rows must be in-bounds.
    unsafe fn take_column(&self, rows: Rows, name: &PlSmallStr) -> Column {
        let mut first = self.chunks[0].columns.iter();
        let i = first.position(|c| c.name == *name).unwrap();
        let chunks: Vec<_> = self.chunks.iter().map(|chunk| &chunk.columns[i]).collect();
        unsafe { CompressedColumn::take(&chunks, rows) }
    }
}

/// Where rows of [`CompressedChunks`] are, in the order of the chunks.
pub struct AscendingRows {
    /// The numbers of the rows in their chunks.
    rows: Vec<u32>,
    runs: Vec<RowRun>,
}

/// All chunks of a column have the same type, and so the same kind of values.
macro_rules! unwrap_chunks {
    ($chunks:expr, $pattern:pat => $value:expr) => {
        &$chunks
            .iter()
            .map(|chunk| match &chunk.values {
                $pattern => $value,
                _ => unreachable!(),
            })
            .collect::<Vec<_>>()
    };
}

fn join_halves(
    high: &PrimitiveArray<i64>,
    low: &PrimitiveArray<u64>,
) -> impl Iterator<Item = i128> {
    let halves = high.values().iter().zip(low.values().iter());
    halves.map(|(high, low)| ((*high as i128) << 64) | *low as i128)
}

/// The array of 128-bit integers with these halves.
fn wide_array(
    physical: &DataType,
    high: PrimitiveArray<i64>,
    low: PrimitiveArray<u64>,
) -> Box<dyn Array> {
    let arrow_dtype = physical.to_arrow(CompatLevel::newest());
    let values = join_halves(&high, &low);
    let validity = high.validity().cloned();
    if matches!(physical, DataType::UInt128) {
        let values: Vec<u128> = values.map(|v| v as u128).collect();
        PrimitiveArray::new(arrow_dtype, values.into(), validity).boxed()
    } else {
        let values: Vec<i128> = values.collect();
        PrimitiveArray::new(arrow_dtype, values.into(), validity).boxed()
    }
}

/// # Safety
/// The array must be from [`CompressedBinary`] with values of this type.
unsafe fn binary_array(physical: &DataType, array: BinaryViewArray) -> Box<dyn Array> {
    match physical {
        DataType::String => unsafe { array.to_utf8view_unchecked() }.boxed(),
        _ => array.boxed(),
    }
}

impl CompressedColumn {
    fn new(column: &Column, indexable: bool, symbols: &SharedSymbols) -> Self {
        Self {
            name: column.name().clone(),
            dtype: column.dtype().clone(),
            sorted: column.is_sorted_flag(),
            values: Values::new(column, indexable, symbols),
        }
    }

    /// # Safety
    /// The array must have the physical type of this column.
    unsafe fn to_column(&self, array: Box<dyn Array>) -> Column {
        unsafe {
            Series::from_chunks_and_dtype_unchecked(self.name.clone(), vec![array], &self.dtype)
        }
        .into()
    }

    fn decompress(&self, rows: Range<usize>) -> Column {
        let select = |column: Column| match rows.len() == column.len() {
            true => column,
            false => column.slice(rows.clone()),
        };
        let array = match &self.values {
            Values::Raw(series) => return select(series.clone().into()),
            Values::Ipc(ipc) => return select(from_ipc(ipc)),
            values => values.decompress(&self.dtype.to_physical(), rows),
        };
        // SAFETY: the array has the physical type of the column.
        let mut column = unsafe { self.to_column(array) };
        column.set_sorted_flag(self.sorted);
        column
    }

    /// # Safety
    /// The rows must be in-bounds.
    unsafe fn take(chunks: &[&Self], rows: Rows) -> Column {
        let this = chunks[0];
        let physical = this.dtype.to_physical();
        let array: Box<dyn Array> = match &this.values {
            Values::Raw(_) => {
                let chunks = unwrap_chunks!(chunks, Values::Raw(series) => series);
                return match rows {
                    Rows::Single(rows) => take_raw(chunks, rows),
                    Rows::Runs(rows, runs) => unsafe { take_raw_runs(chunks, rows, runs) },
                }
                .into();
            },
            Values::Ipc(_) | Values::List { .. } | Values::Struct { .. } => {
                panic!("cannot read rows of a frame that is not indexable")
            },
            Values::Primitive(_) => {
                let chunks = unwrap_chunks!(chunks, Values::Primitive(values) => values);
                with_packable!(&physical, unreachable!(), |$T| {
                    let dtype = physical.to_arrow(CompatLevel::newest());
                    unsafe { CompressedPrimitive::take::<$T>(chunks, rows, dtype) }.boxed()
                })
            },
            Values::Wide(..) => {
                let high = unwrap_chunks!(chunks, Values::Wide(high, _) => high);
                let low = unwrap_chunks!(chunks, Values::Wide(_, low) => low);
                let [int, uint] = [DataType::Int64, DataType::UInt64]
                    .map(|dtype| dtype.to_arrow(CompatLevel::newest()));
                unsafe {
                    wide_array(
                        &physical,
                        CompressedPrimitive::take(high, rows, int),
                        CompressedPrimitive::take(low, rows, uint),
                    )
                }
            },
            Values::Boolean(..) => {
                let values = unwrap_chunks!(chunks, Values::Boolean(values, _) => Some(values));
                let values = unsafe { take_bits(values, rows) };
                let chunks = unwrap_chunks!(chunks, Values::Boolean(_, validity) => validity);
                let validity = unsafe { take_validity(chunks, rows, |v| v.as_ref()) };
                let dtype = physical.to_arrow(CompatLevel::newest());
                BooleanArray::new(dtype, values, validity).boxed()
            },
            Values::Binary(_) => {
                let chunks = unwrap_chunks!(chunks, Values::Binary(values) => values);
                unsafe { binary_array(&physical, CompressedBinary::take(chunks, rows)) }
            },
        };
        // SAFETY: the array has the physical type of the column.
        unsafe { this.to_column(array) }
    }
}

/// # Safety
/// The rows must be in-bounds.
unsafe fn take_raw_runs(chunks: &[&Series], rows: &[u32], runs: &[RowRun]) -> Series {
    let mut builder = SeriesBuilder::new(chunks[0].dtype().clone());
    builder.reserve(rows.len());
    let mut idx = Vec::new();
    let mut start = 0;
    for run in runs {
        let rows = &rows[start..run.end as usize];
        start = run.end as usize;
        idx.clear();
        idx.extend(rows.iter().map(|row| *row as IdxSize));
        let chunk = chunks[run.chunk as usize];
        unsafe { builder.gather_extend(chunk, &idx, ShareStrategy::Always) };
    }
    builder.freeze(chunks[0].name().clone())
}

fn take_raw(chunks: &[&Series], rows: &[RowRef]) -> Series {
    // Reads the rows of each chunk at once and then puts them in order.
    let mut order: Vec<IdxSize> = (0..rows.len() as IdxSize).collect();
    order.sort_by_key(|i| rows[*i as usize].chunk);
    let mut builder = SeriesBuilder::new(chunks[0].dtype().clone());
    builder.reserve(rows.len());
    let mut position = vec![0 as IdxSize; rows.len()];
    let mut idx = Vec::new();
    let mut next = 0;
    for order in order.chunk_by(|a, b| rows[*a as usize].chunk == rows[*b as usize].chunk) {
        idx.clear();
        for i in order {
            idx.push(rows[*i as usize].row as IdxSize);
            position[*i as usize] = next;
            next += 1;
        }
        let chunk = chunks[rows[order[0] as usize].chunk as usize];
        // SAFETY: the rows are in-bounds.
        unsafe { builder.gather_extend(chunk, &idx, ShareStrategy::Always) };
    }
    let series = builder.freeze(chunks[0].name().clone());
    // SAFETY: these are positions in the series.
    unsafe { series.take_slice_unchecked(&position) }
}

/// Whether arrays of this physical type have a format of their own.
fn has_format(physical: &DataType) -> bool {
    match physical {
        DataType::String
        | DataType::Binary
        | DataType::Boolean
        | DataType::Int128
        | DataType::UInt128 => true,
        DataType::List(inner) => has_format(inner),
        DataType::Struct(fields) => fields.iter().all(|field| has_format(field.dtype())),
        physical => with_packable!(physical, false, |$T| true),
    }
}

/// Whether arrays of this type can be read back from IPC. Those with lists of width zero cannot.
fn has_ipc_format(dtype: &ArrowDataType) -> bool {
    match dtype {
        ArrowDataType::FixedSizeList(field, width) => *width > 0 && has_ipc_format(field.dtype()),
        ArrowDataType::List(field) | ArrowDataType::LargeList(field) => {
            has_ipc_format(field.dtype())
        },
        ArrowDataType::Struct(fields) => fields.iter().all(|field| has_ipc_format(field.dtype())),
        _ => true,
    }
}

impl Values {
    fn new(column: &Column, indexable: bool, symbols: &SharedSymbols) -> Self {
        let series = column.as_materialized_series().rechunk();
        let physical = series.to_physical_repr();
        let array = physical.chunks()[0].as_ref();
        let has_format = !series.dtype().contains_objects()
            && (!indexable || !series.dtype().is_nested())
            && has_format(physical.dtype());
        if has_format {
            Self::from_array(array, physical.dtype(), symbols)
        } else if indexable || !has_ipc_format(array.dtype()) || series.dtype().contains_objects() {
            Self::Raw(series)
        } else {
            Self::Ipc(to_ipc(series.into()))
        }
    }

    /// The array must have this type, which must have a format of its own. `symbols` are for the
    /// values of strings, or of lists of them.
    fn from_array(array: &dyn Array, physical: &DataType, symbols: &SharedSymbols) -> Self {
        match physical {
            DataType::List(inner) => {
                let array: &ListArray<i64> = array.as_any().downcast_ref().unwrap();
                let first = *array.offsets().first();
                let offsets = array.offsets().iter().map(|offset| offset - first);
                let offsets = PrimitiveArray::from_vec(offsets.collect::<Vec<i64>>());
                let len = array.offsets().range() as usize;
                let values = array.values().sliced(first as usize, len);
                let validity = array.validity().filter(|v| v.unset_bits() > 0);
                return Self::List {
                    offsets: CompressedPrimitive::new(&offsets),
                    validity: validity.map(compact),
                    values: Box::new(Self::from_array(values.as_ref(), inner, symbols)),
                };
            },
            DataType::Struct(fields) => {
                let array: &StructArray = array.as_any().downcast_ref().unwrap();
                let validity = array.validity().filter(|v| v.unset_bits() > 0);
                let arrays = array.values().iter().zip(fields);
                return Self::Struct {
                    len: array.len(),
                    validity: validity.map(compact),
                    fields: arrays
                        .map(|(array, field)| {
                            let symbols = SharedSymbols::default();
                            Self::from_array(array.as_ref(), field.dtype(), &symbols)
                        })
                        .collect(),
                };
            },
            DataType::String => {
                let array: &Utf8ViewArray = array.as_any().downcast_ref().unwrap();
                return Self::Binary(CompressedBinary::new(&array.to_binview(), symbols));
            },
            DataType::Binary => {
                let array: &BinaryViewArray = array.as_any().downcast_ref().unwrap();
                return Self::Binary(CompressedBinary::new(array, symbols));
            },
            DataType::Boolean => {
                let array: &BooleanArray = array.as_any().downcast_ref().unwrap();
                let validity = array.validity().filter(|v| v.unset_bits() > 0);
                return Self::Boolean(compact(array.values()), validity.map(compact));
            },
            DataType::Int128 => {
                let array: &PrimitiveArray<i128> = array.as_any().downcast_ref().unwrap();
                return Self::wide(array, |v| v);
            },
            DataType::UInt128 => {
                let array: &PrimitiveArray<u128> = array.as_any().downcast_ref().unwrap();
                return Self::wide(array, |v| v as i128);
            },
            _ => {},
        }
        with_packable!(physical, unreachable!("no format for {physical}"), |$T| {
            let array: &PrimitiveArray<$T> = array.as_any().downcast_ref().unwrap();
            Self::Primitive(CompressedPrimitive::new(array))
        })
    }

    /// Some rows of the array, which has this type. Not for columns that are stored as a whole.
    fn decompress(&self, physical: &DataType, rows: Range<usize>) -> Box<dyn Array> {
        let arrow_dtype = || physical.to_arrow(CompatLevel::newest());
        match self {
            Self::Raw(_) | Self::Ipc(_) => unreachable!(),
            Self::Primitive(values) => with_packable!(physical, unreachable!(), |$T| {
                values.decompress::<$T>(arrow_dtype(), rows).boxed()
            }),
            Self::Wide(high, low) => wide_array(
                physical,
                high.decompress(
                    DataType::Int64.to_arrow(CompatLevel::newest()),
                    rows.clone(),
                ),
                low.decompress(DataType::UInt64.to_arrow(CompatLevel::newest()), rows),
            ),
            Self::Boolean(values, validity) => {
                let values = values.clone().sliced(rows.start, rows.len());
                BooleanArray::new(
                    arrow_dtype(),
                    values,
                    slice_validity(validity.as_ref(), rows),
                )
                .boxed()
            },
            // SAFETY: the values are those of an array of this type.
            Self::Binary(values) => unsafe { binary_array(physical, values.decompress(rows)) },
            Self::List {
                offsets,
                validity,
                values,
            } => {
                let DataType::List(inner) = physical else {
                    unreachable!()
                };
                let dtype = DataType::Int64.to_arrow(CompatLevel::newest());
                let offsets: PrimitiveArray<i64> =
                    offsets.decompress(dtype, rows.start..rows.end + 1);
                let offsets = offsets.values();
                let (first, last) = (offsets[0], offsets[rows.len()]);
                let offsets: Vec<i64> = offsets.iter().map(|offset| offset - first).collect();
                let offsets = OffsetsBuffer::try_from(offsets).unwrap();
                let values = values.decompress(inner, first as usize..last as usize);
                let validity = slice_validity(validity.as_ref(), rows);
                ListArray::<i64>::new(arrow_dtype(), offsets, values, validity).boxed()
            },
            Self::Struct {
                validity, fields, ..
            } => {
                let DataType::Struct(dtypes) = physical else {
                    unreachable!()
                };
                let arrays = fields.iter().zip(dtypes);
                let arrays =
                    arrays.map(|(values, field)| values.decompress(field.dtype(), rows.clone()));
                let arrays = arrays.collect();
                let validity = slice_validity(validity.as_ref(), rows.clone());
                StructArray::new(arrow_dtype(), rows.len(), arrays, validity).boxed()
            },
        }
    }

    fn wide<T: NativeType>(array: &PrimitiveArray<T>, to_int: impl Fn(T) -> i128) -> Self {
        let validity = array.validity().cloned();
        let high: Vec<i64> = array
            .values_iter()
            .map(|v| (to_int(*v) >> 64) as i64)
            .collect();
        let low: Vec<u64> = array.values_iter().map(|v| to_int(*v) as u64).collect();
        let high = PrimitiveArray::from_vec(high).with_validity(validity.clone());
        let low = PrimitiveArray::from_vec(low).with_validity(validity);
        Self::Wide(
            CompressedPrimitive::new(&high),
            CompressedPrimitive::new(&low),
        )
    }

    fn size(&self) -> usize {
        match self {
            Self::Raw(series) => series.estimated_size(),
            Self::Primitive(values) => values.size(),
            Self::Wide(high, low) => high.size() + low.size(),
            Self::Boolean(values, validity) => {
                validity_size(Some(values)) + validity_size(validity.as_ref())
            },
            Self::Binary(values) => values.size(),
            Self::List {
                offsets,
                validity,
                values,
            } => offsets.size() + validity_size(validity.as_ref()) + values.size(),
            Self::Struct {
                validity, fields, ..
            } => validity_size(validity.as_ref()) + fields.iter().map(Self::size).sum::<usize>(),
            Self::Ipc(ipc) => ipc.len(),
        }
    }

    fn decompressed_size(&self, physical: &DataType, len: usize) -> usize {
        match (self, physical) {
            (Self::Raw(series), _) => series.estimated_size(),
            (Self::Ipc(ipc), _) => ipc.len(),
            (Self::Binary(values), _) => values.decompressed_size(),
            (
                Self::List {
                    offsets, values, ..
                },
                DataType::List(inner),
            ) => {
                let len_of_values = offsets.last() as usize;
                len * size_of::<i64>() + values.decompressed_size(inner, len_of_values)
            },
            (Self::Struct { fields, .. }, DataType::Struct(dtypes)) => {
                let fields = fields.iter().zip(dtypes);
                (fields.map(|(field, dtype)| field.decompressed_size(dtype.dtype(), len))).sum()
            },
            (Self::Wide(..), _) => len * size_of::<i128>(),
            (Self::Boolean(..), _) => len.div_ceil(8),
            (_, physical) => with_packable!(physical, 0, |$T| len * size_of::<$T>()),
        }
    }
}

fn to_ipc(column: Column) -> Box<[u8]> {
    let mut df = column.into_frame();
    let mut buf = Vec::new();
    let mut writer = IpcStreamWriter::new(&mut buf).with_compat_level(CompatLevel::newest());
    let level = polars_config::config().ooc_spill_compression_level();
    if level > 0 {
        let level = ZstdLevel::try_new(level.try_into().unwrap()).unwrap();
        writer = writer.with_compression(Some(IpcCompression::ZSTD(level)));
    }
    writer
        .finish(&mut df)
        .unwrap_or_else(|e| panic!("failed to compress a column: {e}"));
    buf.into_boxed_slice()
}

fn from_ipc(ipc: &[u8]) -> Column {
    let df = IpcStreamReader::new(std::io::Cursor::new(ipc))
        .finish()
        .unwrap_or_else(|e| panic!("failed to decompress a column: {e}"));
    df.into_columns().pop().unwrap()
}

#[cfg(test)]
mod tests {
    use polars_core::prelude::*;

    use super::*;

    fn some_df() -> DataFrame {
        let n = 20_000;
        let mut df = df!(
            "i" => (0..n).map(|i| (i % 7 != 0).then_some(i % 100)).collect::<Vec<_>>(),
            "f" => (0..n).map(|i| if i % 5 == 0 { f64::NAN } else { -0.0 }).collect::<Vec<_>>(),
            "s" => (0..n).map(|i| format!("a string that is not inlined {}", i % 10)).collect::<Vec<_>>(),
            "b" => (0..n).map(|i| (i % 3 != 0).then_some(i % 2 == 0)).collect::<Vec<_>>(),
        )
        .unwrap();
        let ints = df.column("i").unwrap().clone();
        let wide = ints.cast(&DataType::Int128).unwrap();
        let wide = &(&wide * (1i64 << 62)) * 1000;
        let list = |i| Series::new("".into(), vec![i % 50; i as usize % 3]);
        let lists = Series::new("".into(), (0..n).map(list).collect::<Vec<_>>());
        for (name, column) in [
            ("wide", wide),
            ("date", ints.cast(&DataType::Date).unwrap()),
            ("list", lists.into()),
            (
                "null",
                Column::full_null("".into(), n as usize, &DataType::Null),
            ),
        ] {
            df.with_column(column.with_name(name.into())).unwrap();
        }
        df
    }

    #[test]
    fn test_roundtrip() {
        let df = some_df();
        let compressed = CompressedFrame::new(&df);
        assert!(compressed.size() * 4 < df.estimated_size(false));
        assert!(compressed.decompress().equals_missing(&df));
        assert_eq!(compressed.decompress().schema(), df.schema());
        let compressed = CompressedFrame::new_indexable(&df);
        assert!(compressed.decompress().equals_missing(&df));

        for (i, column) in df.columns().iter().enumerate() {
            for rows in [
                0..0,
                0..5,
                3..1025,
                1024..2048,
                5000..19_999,
                19_999..20_000,
            ] {
                let part = compressed.decompress_rows_of_column(i, rows.clone());
                assert!(
                    part.equals_missing(&column.slice(rows.clone())),
                    "{column:?} {rows:?}"
                );
                assert_eq!(part.dtype(), column.dtype());
            }
        }
    }

    #[test]
    fn test_lists_of_width_zero() {
        let dtype = DataType::Array(Box::new(DataType::Int64), 0);
        let nested = DataType::List(Box::new(dtype.clone()));
        for dtype in [dtype, nested] {
            let column = Column::full_null("a".into(), 3, &dtype);
            let df = DataFrame::new(3, vec![column]).unwrap();
            let decompressed = CompressedFrame::new(&df).decompress();
            assert_eq!(decompressed.schema(), df.schema());
            assert!(decompressed.equals_missing(&df));
        }
    }

    #[test]
    fn test_take() {
        let df = some_df();
        let mut chunks = Vec::new();
        let mut start = 0;
        for len in [0, 1, 7000, 0, 0, 12_000, 999, 0] {
            chunks.push(CompressedFrame::new_indexable(&df.slice((start, len))));
            start += len;
        }
        let chunks = CompressedChunks::new(chunks);
        assert_eq!(chunks.height(), df.height());
        let height = df.height() as IdxSize;
        let rows: Vec<IdxSize> = (0..height).map(|i| i * 7919 % height).collect();
        let names: Vec<_> = df.get_column_names_owned();
        let expected = unsafe { df.take_slice_unchecked(&rows) };
        let taken = chunks.take(&rows, &names);
        assert!(taken.equals_missing(&expected));
        assert_eq!(taken.schema(), df.schema());
        assert_eq!(chunks.take(&rows[..5], &names[2..3]).shape(), (5, 1));
        assert_eq!(chunks.take(&rows[..5], &[]).shape(), (5, 0));
        assert_eq!(chunks.take(&[], &names).shape(), (0, names.len()));

        for step in [1, 3, 5000] {
            let rows: Vec<IdxSize> = (step / 2..height).step_by(step as usize).collect();
            let expected = unsafe { df.take_slice_unchecked(&rows) };
            for range in [0..rows.len(), 1..2, 0..0] {
                let found = chunks.find_ascending(&rows[range.clone()]);
                for column in expected.columns() {
                    let taken = chunks.take_ascending(&found, column.name());
                    let expected = column.slice(range.clone());
                    assert!(taken.equals_missing(&expected));
                    assert_eq!(taken.dtype(), column.dtype());
                }
            }
        }

        for name in &names {
            let column = df.select([name.as_str()]).unwrap();
            let frame = CompressedFrame::new(&column);
            let dtype = column.columns()[0].dtype();
            let is_indexable = !dtype.is_nested() && !dtype.is_null();
            assert_eq!(frame.is_indexable(), is_indexable, "{name}");
            if is_indexable {
                let rows: Vec<_> = (0..height as u32)
                    .map(|i| i * 7919 % height as u32)
                    .map(|row| RowRef { chunk: 0, row })
                    .collect();
                let taken =
                    unsafe { CompressedFrame::take_first_column(&[frame], Rows::Single(&rows)) };
                assert!(taken.equals_missing(expected.column(name).unwrap()));
            }
        }
    }

    #[test]
    fn test_empty_and_zero_width() {
        for df in [
            DataFrame::empty(),
            DataFrame::empty_with_height(5),
            DataFrame::empty_with_schema(&Schema::from_iter([Field::new(
                "a".into(),
                DataType::Int32,
            )])),
        ] {
            let out = CompressedFrame::new(&df).decompress();
            assert_eq!(out.shape(), df.shape());
            assert_eq!(out.schema(), df.schema());
        }
    }
}
