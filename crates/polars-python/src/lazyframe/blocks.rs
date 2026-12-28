//! Operations that need all rows of a deferred DataFrame, but only once: they get one block after
//! another, so that the contents are never in memory as a whole. The counterpart for DataFrames that
//! arrive in blocks is here too.

use std::cell::RefCell;
use std::io::{BufReader, BufWriter};
#[cfg(feature = "json")]
use std::num::NonZeroUsize;
#[cfg(feature = "json")]
use std::sync::Arc;

use parking_lot::Mutex;
use polars::io::RowIndex;
#[cfg(feature = "avro")]
use polars::io::avro::{AvroCompression, AvroReader, AvroWriter};
use polars::prelude::*;
use polars_arrow::array::builder::ShareStrategy;
use polars_core::chunked_array::flags::StatisticsFlags;
use polars_core::frame::DataFrame;
use polars_core::runtime::busy_elsewhere;
use polars_core::series::IsSorted;
use polars_core::series::builder::SeriesBuilder;
use polars_core::with_match_physical_numeric_polars_type;
use polars_utils::aliases::PlSeedableRandomStateQuality;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

use super::PyLazyFrame;
use super::general::{PyCollected, collected};
use crate::PyDataFrame;
use crate::conversion::Wrap;
use crate::file::{get_file_like, get_mmap_bytes_reader};
use crate::interop::arrow::to_py::to_py_rb;
use crate::prelude::PyCompatLevel;
use crate::series::PySeries;
use crate::utils::EnterPolarsExt;

/// The rows of a block if it does not matter how many it has.
const BLOCK_ROWS: usize = 1 << 17;

/// Whether all values of a column are null, given the first rows. Such a column can be flagged as
/// sorted.
fn has_null_column(ldf: &LazyFrame, first: &DataFrame) -> PolarsResult<bool> {
    let columns = first.columns().iter();
    let columns = columns.filter(|c| c.null_count() == c.len());
    let is_null: Vec<_> = columns
        .map(|c| Expr::Column(c.name().clone()).is_null().all(false))
        .collect();
    if is_null.is_empty() {
        return Ok(false);
    }
    let is_null = ldf.clone().select(is_null).collect()?;
    let mut columns = is_null.columns().iter();
    Ok(columns.any(|c| matches!(c.get(0), Ok(AnyValue::Boolean(true)))))
}

#[pymethods]
impl PyLazyFrame {
    /// Runs this plan, and iterates over its result in blocks of at most `max_rows` rows.
    fn blocks(&self, py: Python<'_>, max_rows: Option<usize>) -> PyResult<PyBlocks> {
        let ldf = self.ldf.read().clone();
        let rows = BlockRows::AtMost(max_rows.unwrap_or(BLOCK_ROWS));
        let blocks = py.enter_polars(|| ldf.into_blocks(rows, false))?;
        Ok(PyBlocks {
            inner: Mutex::new(blocks),
        })
    }

    /// Reads the only column of the result, which has `height` rows, into one chunk.
    fn read_in_one_chunk(&self, py: Python<'_>, height: usize) -> PyResult<PySeries> {
        let ldf = self.ldf.read().clone();
        py.enter_polars(|| {
            let blocks = ldf.into_blocks(BlockRows::AtMost(BLOCK_ROWS), false)?;
            let schema = blocks.schema().clone();
            let (name, dtype) = schema.get_at_index(0).unwrap();
            let mut builder = SeriesBuilder::new(dtype.clone());
            builder.reserve(height);
            for df in blocks {
                let df = df?;
                let column = df.columns()[0].as_materialized_series();
                builder.extend(column, ShareStrategy::Always);
            }
            PolarsResult::Ok(builder.freeze(name.clone()).into())
        })
    }

    /// Returns the values of the only column of the result, which has `height` rows, as a list.
    fn to_list<'py>(&self, py: Python<'py>, height: usize) -> PyResult<Bound<'py, PyList>> {
        let ldf = self.ldf.read().clone();
        let rows = BlockRows::AtMost(BLOCK_ROWS);
        let mut blocks = py.enter_polars(|| ldf.into_blocks(rows, false))?;
        // This writes to the memory of the list. The system would map a page twice, and interrupt the
        // other threads, if it was read first, as `set_item` does.
        let list = PyList::new(py, [py.None()])?.as_sequence().repeat(height)?;
        let list = list.cast_into::<PyList>()?;
        let mut start = 0;
        while let Some(df) = py.enter_polars(|| blocks.next().transpose())? {
            let s = df.columns()[0].as_materialized_series();
            macro_rules! set_items {
                ($values:expr) => {
                    for (i, value) in $values.enumerate() {
                        list.set_item(start + i, value)?;
                    }
                };
            }
            match s.dtype() {
                DataType::Boolean => set_items!(s.bool().unwrap().iter()),
                dtype if dtype.is_primitive_numeric() => {
                    with_match_physical_numeric_polars_type!(s.dtype(), |$T| {
                        let ca: &ChunkedArray<$T> = s.as_ref().as_ref();
                        set_items!(ca.iter())
                    })
                },
                _ => {
                    let values = PySeries::from(s.clone()).to_list(py)?;
                    set_items!(values.cast_into::<PyList>()?.iter())
                },
            }
            start += s.len();
        }
        assert_eq!(start, height);
        Ok(list)
    }

    /// Reads the only column of the result, which has `height` numbers, into one chunk that has NaN
    /// for null, as NumPy has no nulls. Integers become Float64 for that, or Float32 if they have
    /// at most 16 bits and `prefer_f32` is set. Also returns whether there were nulls.
    fn read_with_nan(
        &self,
        py: Python<'_>,
        height: usize,
        prefer_f32: bool,
    ) -> PyResult<(PySeries, bool)> {
        let ldf = self.ldf.read().clone();
        py.enter_polars(|| {
            let blocks = ldf.into_blocks(BlockRows::AtMost(BLOCK_ROWS), false)?;
            let schema = blocks.schema().clone();
            let (name, dtype) = schema.get_at_index(0).unwrap();
            let float = match dtype {
                DataType::Float32 => DataType::Float32,
                DataType::Int8 | DataType::Int16 | DataType::UInt8 | DataType::UInt16
                    if prefer_f32 =>
                {
                    DataType::Float32
                },
                _ => DataType::Float64,
            };
            let new_builder = |dtype: &DataType| {
                let mut builder = SeriesBuilder::new(dtype.clone());
                builder.reserve(height);
                builder
            };
            let mut builder = new_builder(dtype);
            let mut has_nulls = false;
            for df in blocks {
                let df = df?;
                let column = df.columns()[0].as_materialized_series();
                if column.null_count() > 0 && !has_nulls {
                    has_nulls = true;
                    if *dtype != float {
                        let integers = builder.freeze_reset(name.clone());
                        builder = new_builder(&float);
                        builder.extend(&integers.cast(&float)?, ShareStrategy::Always);
                    }
                }
                if !has_nulls {
                    builder.extend(column, ShareStrategy::Always);
                    continue;
                }
                let column = column.cast(&float)?;
                let column = if float == DataType::Float32 {
                    column.f32()?.fill_null_with_values(f32::NAN)?.into_series()
                } else {
                    column.f64()?.fill_null_with_values(f64::NAN)?.into_series()
                };
                builder.extend(&column, ShareStrategy::Always);
            }
            PolarsResult::Ok((builder.freeze(name.clone()).into(), has_nulls))
        })
    }

    /// See [`LazyFrame::is_single_chunk`].
    fn is_single_chunk(&self, py: Python<'_>) -> PyResult<bool> {
        py.enter_polars(|| self.ldf.read().is_single_chunk())
    }

    /// See [`LazyFrame::has_aligned_chunks`].
    fn has_aligned_chunks(&self, py: Python<'_>) -> PyResult<bool> {
        py.enter_polars(|| self.ldf.read().has_aligned_chunks())
    }

    /// Aggregates the only column of this plan like the method of `PySeries` with this name. The
    /// first value of the result is false if that cannot be done without all of its values.
    fn reduce_column(
        &self,
        py: Python<'_>,
        function: &str,
        args: &Bound<'_, PyTuple>,
    ) -> PyResult<(bool, Option<f64>)> {
        let reduction = match function {
            "sum" => ColumnReduction::Sum,
            "mean" => ColumnReduction::Mean,
            "var" | "std" => {
                let (ddof,) = args.extract()?;
                ColumnReduction::Var { ddof }
            },
            "skew" => {
                let (bias,) = args.extract()?;
                ColumnReduction::Skew { bias }
            },
            "kurtosis" => {
                let (fisher, bias) = args.extract()?;
                ColumnReduction::Kurtosis { fisher, bias }
            },
            _ => return Ok((false, None)),
        };
        let ldf = self.ldf.read().clone();
        let value = py.enter_polars(|| busy_elsewhere(|| ldf.reduce_column(reduction)))?;
        Ok(match value {
            Some(value) if function == "std" => (true, value.map(f64::sqrt)),
            Some(value) => (true, value),
            None => (false, None),
        })
    }

    /// The size of the result in memory, in bytes.
    fn estimated_size(&self, py: Python<'_>) -> PyResult<usize> {
        let ldf = self.ldf.read().clone();
        py.enter_polars(|| {
            let mut blocks = ldf.into_blocks(BlockRows::AsChunks, false)?;
            blocks.try_fold(0, |size, df| {
                PolarsResult::Ok(size + df?.estimated_size(true))
            })
        })
    }

    #[cfg(feature = "json")]
    fn write_json(&self, py: Python<'_>, py_f: Py<PyAny>) -> PyResult<()> {
        let ldf = self.ldf.read().clone();
        let file = BufWriter::new(get_file_like(py_f, true)?);
        py.enter_polars(|| {
            busy_elsewhere(|| {
                let blocks = ldf.into_blocks(BlockRows::AtMost(BLOCK_ROWS), false)?;
                let schema = blocks.schema().clone();
                JsonWriter::new(file)
                    .with_json_format(JsonFormat::Json)
                    .finish_blocks(&schema, blocks.map(aligned))
            })
        })
    }

    #[cfg(feature = "ipc_streaming")]
    fn write_ipc_stream(
        &self,
        py: Python<'_>,
        py_f: Py<PyAny>,
        compression: Wrap<Option<IpcCompression>>,
        compat_level: PyCompatLevel,
        rechunk: bool,
    ) -> PyResult<()> {
        use polars::io::ipc::IPC_STREAM_BATCH_ROWS;

        let ldf = self.ldf.read().clone();
        let mut buf = get_file_like(py_f, true)?;
        py.enter_polars(|| {
            busy_elsewhere(|| {
                let rows = BlockRows::ForWriting(IPC_STREAM_BATCH_ROWS);
                let blocks = ldf.into_blocks(rows, rechunk)?;
                let schema = blocks.schema().clone();
                IpcStreamWriter::new(&mut buf)
                    .with_compression(compression.0)
                    .with_compat_level(compat_level.0)
                    .finish_blocks(&schema, blocks)
            })
        })
    }

    #[cfg(feature = "avro")]
    fn write_avro(
        &self,
        py: Python<'_>,
        py_f: Py<PyAny>,
        compression: Wrap<Option<AvroCompression>>,
        name: String,
    ) -> PyResult<()> {
        let ldf = self.ldf.read().clone();
        let mut buf = get_file_like(py_f, true)?;
        py.enter_polars(|| {
            busy_elsewhere(|| {
                let blocks = ldf.into_blocks(BlockRows::AsChunks, false)?;
                let schema = blocks.schema().clone();
                AvroWriter::new(&mut buf)
                    .with_compression(compression.0)
                    .with_name(name)
                    .finish_blocks(&schema, blocks)
            })
        })
    }

    /// Serializes the result of this plan like `PyDataFrame::serialize_binary`. Returns whether that
    /// was possible: not if the flags of a column are not known before it is read.
    fn serialize_rows(&self, py: Python<'_>, py_f: Py<PyAny>, rechunk: bool) -> PyResult<bool> {
        let mut ldf = self.ldf.read().clone();
        let mut writer = BufWriter::new(get_file_like(py_f, true)?);
        py.enter_polars(|| {
            busy_elsewhere(|| {
                let schema = ldf.collect_schema()?;
                if schema.iter_values().any(|dtype| dtype.is_nested()) {
                    return Ok(false);
                }
                let Some(sorted) = ldf.sorted_flags()? else {
                    return Ok(false);
                };
                let flags: Vec<_> = (sorted.into_iter())
                    .map(|sorted| match sorted {
                        IsSorted::Ascending => StatisticsFlags::IS_SORTED_ASC,
                        IsSorted::Descending => StatisticsFlags::IS_SORTED_DSC,
                        IsSorted::Not => StatisticsFlags::empty(),
                    })
                    .collect();
                let rows = BlockRows::ForWriting(polars_core::serde::df::SERIALIZED_BATCH_ROWS);
                let mut blocks = ldf.clone().into_blocks(rows, rechunk)?;
                let first = blocks.next().transpose()?;
                if let Some(df) = &first
                    && has_null_column(&ldf, df)?
                {
                    return Ok(false);
                }
                let blocks = first.into_iter().map(Ok).chain(blocks);
                DataFrame::serialize_blocks(&schema, &flags, blocks, &mut writer)?;
                PolarsResult::Ok(true)
            })
        })
    }

    /// Like `PyDataFrame::to_arrow`.
    fn to_arrow(
        &self,
        py: Python<'_>,
        compat_level: PyCompatLevel,
        rechunk: bool,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let ldf = self.ldf.read().clone();
        let mut blocks = py.enter_polars(|| ldf.into_blocks(BlockRows::AsChunks, rechunk))?;
        let pyarrow = py.import("pyarrow")?;
        let mut batches = Vec::new();
        while let Some(new) = py.enter_polars(|| {
            let Some(df) = blocks.next().transpose()? else {
                return Ok(None);
            };
            df.try_iter_chunks(compat_level.0, true)
                .collect::<PolarsResult<Vec<_>>>()
                .map(Some)
        })? {
            for batch in new {
                batches.push(to_py_rb(&batch, py, &pyarrow)?);
            }
        }
        Ok(batches)
    }

    /// Like `PyDataFrame::hash_rows`.
    fn hash_rows(&self, py: Python<'_>, seed: u64, height: usize) -> PyResult<PySeries> {
        let ldf = self.ldf.read().clone();
        py.enter_polars_series(|| {
            busy_elsewhere(|| {
                let hashes = PlSeedableRandomStateQuality::seed_from_u64(seed);
                let mut values = Vec::with_capacity(height);
                let mut name = PlSmallStr::EMPTY;
                for df in ldf.into_blocks(BlockRows::AtMost(BLOCK_ROWS), false)? {
                    let ca = df?.hash_rows(Some(hashes.clone()))?;
                    name = ca.name().clone();
                    for chunk in ca.downcast_iter() {
                        values.extend_from_slice(chunk.values());
                    }
                }
                Ok(UInt64Chunked::from_vec(name, values))
            })
        })
    }

    /// Like `PyDataFrame::is_sorted`, or `None` if a column can carry a flag that decides this.
    fn is_sorted(
        &self,
        py: Python<'_>,
        by: Vec<String>,
        descending: Vec<bool>,
        nulls_last: Vec<bool>,
    ) -> PyResult<Option<bool>> {
        let ldf = self.ldf.read().clone();
        py.enter_polars(|| {
            busy_elsewhere(|| {
                let by: Vec<PlSmallStr> = by.into_iter().map(|name| name.into()).collect();
                let exprs: Vec<Expr> = by.iter().map(|name| Expr::Column(name.clone())).collect();
                let mut ldf = ldf.select(exprs);
                let is_not_flagged = (ldf.sorted_flags()?)
                    .is_some_and(|flags| flags.iter().all(|flag| *flag == IsSorted::Not));
                if !is_not_flagged {
                    return PolarsResult::Ok(None);
                }
                // Each block starts with the last row of the one before.
                let mut last_row: Option<DataFrame> = None;
                for df in ldf.into_blocks(BlockRows::AtMost(BLOCK_ROWS), false)? {
                    let mut df = df?;
                    let next = df.tail(Some(1));
                    if let Some(mut rows) = last_row.take() {
                        rows.vstack_mut_owned(df)?;
                        df = rows;
                    }
                    if !df.is_sorted(&by, &descending, &nulls_last)? {
                        return Ok(Some(false));
                    }
                    last_row = Some(next);
                }
                Ok(Some(true))
            })
        })
    }
}

fn aligned(df: PolarsResult<DataFrame>) -> PolarsResult<DataFrame> {
    let mut df = df?;
    df.align_chunks_par();
    Ok(df)
}

#[pyclass(frozen)]
struct PyBlocks {
    inner: Mutex<Blocks>,
}

#[pymethods]
impl PyBlocks {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&self, py: Python<'_>) -> PyResult<Option<PyDataFrame>> {
        py.enter_polars(|| PolarsResult::Ok(self.inner.lock().next().transpose()?.map(Into::into)))
    }
}

/// Collects DataFrames that follow each other, compressed if they take `min_bytes` bytes or more.
#[pyclass(frozen)]
pub struct PyCollector {
    inner: Mutex<Option<Collector>>,
}

#[pymethods]
impl PyCollector {
    #[new]
    fn new(min_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(Some(Collector::with_flags(min_bytes))),
        }
    }

    fn push(&self, py: Python<'_>, df: &PyDataFrame) -> PyResult<()> {
        py.enter_polars_ok(|| {
            let df = df.df.read().clone();
            self.inner.lock().as_mut().unwrap().push(df);
        })
    }

    /// Returns the DataFrames as one. `empty` is returned if there are none.
    fn finish(&self, py: Python<'_>, empty: &PyDataFrame) -> PyResult<PyCollected> {
        py.enter_polars(|| {
            let collector = self.inner.lock().take().unwrap();
            let schema = empty.df.read().schema().clone();
            collected(collector.finish(&schema)?)
        })
    }
}

#[pymethods]
impl PyDataFrame {
    /// Like `read_ipc_stream`, but the result is kept compressed if it takes `min_bytes` bytes or
    /// more.
    #[staticmethod]
    #[cfg(feature = "ipc_streaming")]
    fn read_ipc_stream_compressed(
        py: Python<'_>,
        py_f: Bound<PyAny>,
        columns: Option<Vec<String>>,
        projection: Option<Vec<usize>>,
        n_rows: Option<usize>,
        row_index: Option<(String, IdxSize)>,
        min_bytes: usize,
    ) -> PyResult<PyCollected> {
        let row_index = row_index.map(|(name, offset)| RowIndex {
            name: name.into(),
            offset,
        });
        let reader = get_mmap_bytes_reader(&py_f)?;
        py.enter_polars(move || {
            let mut frames = Collector::with_flags(min_bytes);
            let schema = IpcStreamReader::new(reader)
                .with_projection(projection)
                .with_columns(columns)
                .with_n_rows(n_rows)
                .with_row_index(row_index)
                .read_batches(|df| frames.push(df))?;
            collected(frames.finish(&schema)?)
        })
    }

    /// Like `read_avro`, see `read_ipc_stream_compressed`.
    #[staticmethod]
    #[cfg(feature = "avro")]
    fn read_avro_compressed(
        py: Python<'_>,
        py_f: Py<PyAny>,
        columns: Option<Vec<String>>,
        projection: Option<Vec<usize>>,
        n_rows: Option<usize>,
        min_bytes: usize,
    ) -> PyResult<PyCollected> {
        let file = get_file_like(py_f, false)?;
        py.enter_polars(move || {
            let mut frames = Collector::with_flags(min_bytes);
            let schema = AvroReader::new(file)
                .with_projection(projection)
                .with_columns(columns)
                .with_n_rows(n_rows)
                .read_batches(|df| frames.push(df))?;
            collected(frames.finish(&schema)?)
        })
    }

    /// Like `read_json`, see `read_ipc_stream_compressed`.
    #[staticmethod]
    #[cfg(feature = "json")]
    fn read_json_compressed(
        py: Python<'_>,
        py_f: Bound<PyAny>,
        infer_schema_length: Option<usize>,
        schema: Option<Wrap<Schema>>,
        schema_overrides: Option<Wrap<Schema>>,
        min_bytes: usize,
    ) -> PyResult<PyCollected> {
        assert!(infer_schema_length != Some(0));
        let reader = get_mmap_bytes_reader(&py_f)?;
        py.enter_polars(move || {
            let mut reader = JsonReader::new(reader)
                .with_json_format(JsonFormat::Json)
                .infer_schema_len(infer_schema_length.and_then(NonZeroUsize::new));
            if let Some(schema) = schema {
                reader = reader.with_schema(Arc::new(schema.0));
            }
            if let Some(schema) = schema_overrides.as_ref() {
                reader = reader.with_schema_overwrite(&schema.0);
            }
            let mut frames = Collector::new(min_bytes);
            let rows = match reader.read_parts(|df| {
                frames.push(df);
                Ok(())
            })? {
                Some(schema) => frames.finish(&schema)?,
                None => Collected::Plain(reader.finish()?),
            };
            collected(rows)
        })
    }

    /// Like `deserialize_binary`, see `read_ipc_stream_compressed`.
    #[staticmethod]
    fn deserialize_compressed(
        py: Python<'_>,
        py_f: Py<PyAny>,
        min_bytes: usize,
    ) -> PyResult<PyCollected> {
        let mut file = BufReader::new(get_file_like(py_f, false)?);
        py.enter_polars(move || {
            let frames = RefCell::new(Collector::new(min_bytes));
            // A compressed table does not keep all flags of these.
            let start = |schema: &Schema| {
                if schema.iter_values().any(|dtype| dtype.is_nested()) {
                    *frames.borrow_mut() = Collector::new(usize::MAX);
                }
            };
            let push = |df| frames.borrow_mut().push(df);
            let (schema, flags) = DataFrame::deserialize_batches(&mut file, start, push)?;
            let mut rows = frames.into_inner().finish(&schema)?;
            if let Some(flags) = flags {
                rows.set_flags(&schema, &flags);
            }
            collected(rows)
        })
    }
}
