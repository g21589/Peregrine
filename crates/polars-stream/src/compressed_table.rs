//! Columns that stay in memory compressed.

use std::any::Any;
use std::ops::Range;
use std::sync::Arc;

use polars_arrow::array::builder::ShareStrategy;
use polars_core::prelude::*;
use polars_core::runtime::RAYON;
use polars_core::series::IsSorted;
use polars_core::series::builder::SeriesBuilder;
use polars_core::utils::accumulate_dataframes_vertical;
pub use polars_ooc::{CompressedFrame, release_unused_memory};
use polars_plan::dsl::{FileScanIR, ScanSources};
use polars_plan::plans::{AnonymousScan, AnonymousScanArgs, FileInfo, IR, ScanStats};
use polars_plan::prelude::{AnonymousScanOptions, UnifiedScanArgs};
use polars_utils::aliases::PlIndexMap;
use rayon::prelude::*;

/// If the rows are so large that a block takes more than this, it has fewer rows.
const BLOCK_BYTES: usize = 16 << 20;

/// Compresses frames that follow each other into the blocks of a [`CompressedTable`].
#[derive(Default)]
pub struct CompressedTableBuilder {
    /// The rows after the last block, and their size.
    rest: DataFrame,
    rest_bytes: usize,
    /// Blocks that are not compressed yet.
    pending: Vec<DataFrame>,
    schema: SchemaRef,
    columns: Vec<Vec<CompressedFrame>>,
    /// The number of the first row of every block.
    offsets: Vec<usize>,
    height: usize,
}

impl CompressedTableBuilder {
    /// Adds the next rows. The first frame has to have the columns, even if there are no rows.
    pub fn push(&mut self, df: DataFrame) {
        const BLOCK_ROWS: usize = CompressedTable::BLOCK_ROWS;
        if self.rest.height() == 0 {
            if df.height() == BLOCK_ROWS {
                self.push_blocks(df);
                return;
            }
            self.rest_bytes = df.estimated_size(false);
            self.rest = df;
        } else {
            self.rest_bytes += df.estimated_size(false);
            let rest = self.rest.vstack_mut_owned(df);
            rest.expect("all frames have the same columns");
        }
        while self.rest.height() >= BLOCK_ROWS {
            let (block, rest) = self.rest.split_at(BLOCK_ROWS as i64);
            self.push_blocks(block);
            self.rest_bytes = rest.estimated_size(false);
            self.rest = rest;
        }
        if self.rest_bytes >= BLOCK_BYTES {
            let rest = std::mem::take(&mut self.rest);
            self.push_blocks(rest);
            self.rest_bytes = 0;
        }
    }

    /// Adds a block, or several ones if the rows are large.
    fn push_blocks(&mut self, df: DataFrame) {
        let num_blocks = df.estimated_size(false) / BLOCK_BYTES;
        if num_blocks < 2 {
            self.push_block(df);
            return;
        }
        let rows = df.height().div_ceil(num_blocks);
        for start in (0..df.height()).step_by(rows) {
            self.push_block(df.slice((start as i64, rows)));
        }
    }

    fn push_block(&mut self, df: DataFrame) {
        self.offsets.push(self.height);
        self.height += df.height();
        self.pending.push(df);
        // Enough columns to compress for every thread.
        let n_columns = self.pending[0].width() * self.pending.len();
        if n_columns >= 4 * RAYON.current_num_threads() {
            self.compress();
        }
    }

    fn compress(&mut self) {
        let pending = std::mem::take(&mut self.pending);
        let Some(first) = pending.first() else {
            return;
        };
        if self.columns.is_empty() {
            self.schema = first.schema().clone();
            self.columns.resize_with(first.width(), Vec::new);
        }
        let (n_columns, n_frames) = (first.width(), pending.len());
        let compressed: Vec<CompressedFrame> = RAYON.install(|| {
            (0..n_columns * n_frames)
                .into_par_iter()
                .with_max_len(1)
                .map(|i| {
                    let df = &pending[i % n_frames];
                    let column = df.columns()[i / n_frames].clone();
                    // SAFETY: the height is that of the column.
                    let df = unsafe { DataFrame::new_unchecked(df.height(), vec![column]) };
                    CompressedFrame::new(&df)
                })
                .collect()
        });
        let mut compressed = compressed.into_iter();
        for column in &mut self.columns {
            column.extend(compressed.by_ref().take(n_frames));
        }
    }

    pub fn finish(mut self) -> CompressedTable {
        if self.rest.height() > 0 || self.offsets.is_empty() {
            let rest = std::mem::take(&mut self.rest);
            self.push_blocks(rest);
        }
        self.compress();
        let mut offsets = self.offsets.iter().enumerate();
        let blocks = if offsets.all(|(i, offset)| *offset == i * CompressedTable::BLOCK_ROWS) {
            Blocks::Even
        } else {
            self.offsets.push(self.height);
            Blocks::Offsets(self.offsets.into())
        };
        let fields = self.schema.iter_names_and_dtypes();
        let columns = fields.zip(self.columns).map(|((name, dtype), blocks)| {
            let column = TableColumn {
                dtype: dtype.clone(),
                blocks: blocks.into(),
                chunk_lengths: None,
                sorted: None,
            };
            (name.clone(), column)
        });
        CompressedTable {
            columns: columns.collect(),
            height: self.height,
            blocks,
        }
    }
}

/// Which rows are in which block.
#[derive(Clone, Default, PartialEq)]
enum Blocks {
    /// Every block except the last has [`CompressedTable::BLOCK_ROWS`] rows.
    #[default]
    Even,
    /// The number of the first row of every block, and the height.
    Offsets(Arc<[usize]>),
}

#[derive(Clone)]
struct TableColumn {
    /// The type of the contents, which can differ from the one that a plan promised.
    dtype: DataType,
    blocks: Arc<[CompressedFrame]>,
    chunk_lengths: Option<Arc<[usize]>>,
    sorted: Option<IsSorted>,
}

/// Columns that are kept compressed, in blocks that can be read one at a time.
///
/// All columns have the same blocks, so columns can be added later.
#[derive(Clone, Default)]
pub struct CompressedTable {
    columns: PlIndexMap<PlSmallStr, TableColumn>,
    height: usize,
    blocks: Blocks,
}

impl CompressedTable {
    /// The number of rows of every block except the last, unless they take up much more memory than
    /// usual.
    pub const BLOCK_ROWS: usize = 96 * 1024;

    /// A table without columns.
    pub fn new(height: usize) -> Self {
        Self {
            columns: Default::default(),
            height,
            blocks: Blocks::Even,
        }
    }

    pub fn height(&self) -> usize {
        self.height
    }

    /// The number of bytes the columns take up in memory.
    pub fn size(&self) -> usize {
        let blocks = self.columns.values().flat_map(|c| c.blocks.iter());
        blocks.map(|block| block.size()).sum()
    }

    pub fn names(&self) -> impl Iterator<Item = &PlSmallStr> {
        self.columns.keys()
    }

    pub fn schema(&self) -> Schema {
        let columns = self.columns.iter();
        columns
            .map(|(name, column)| (name.clone(), column.dtype.clone()))
            .collect()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.columns.contains_key(name)
    }

    /// Whether a column can be flagged as sorted when it is read.
    pub fn may_be_flagged_as_sorted(&self, name: &str) -> bool {
        let mut blocks = self.columns[name].blocks.iter();
        blocks.all(|block| block.is_flagged_as_sorted())
    }

    /// The number of rows in each chunk of the column in Polars, if they are known. The blocks are
    /// not divided in this way.
    pub fn chunk_lengths(&self, name: &str) -> Option<&Arc<[usize]>> {
        self.columns.get(name)?.chunk_lengths.as_ref()
    }

    pub fn set_chunk_lengths(&mut self, name: &str, lengths: Arc<[usize]>) {
        self.columns.get_mut(name).unwrap().chunk_lengths = Some(lengths);
    }

    /// The flag that the column has in Polars, if it is known. Those of the blocks do not tell
    /// whether the whole column is sorted.
    pub fn sorted_flag(&self, name: &str) -> Option<IsSorted> {
        self.columns.get(name)?.sorted
    }

    pub fn set_sorted_flag(&mut self, name: &str, sorted: IsSorted) {
        self.columns.get_mut(name).unwrap().sorted = Some(sorted);
    }

    /// Adds the columns of a table with as many rows.
    pub fn extend(&mut self, mut other: CompressedTable) {
        assert_eq!(other.height, self.height);
        if self.columns.is_empty() {
            self.blocks = other.blocks;
        } else if self.blocks != other.blocks {
            other.set_blocks(self.blocks.clone());
        }
        self.columns.extend(other.columns);
    }

    /// Divides the rows into other blocks.
    fn set_blocks(&mut self, blocks: Blocks) {
        let new = Self {
            columns: Default::default(),
            height: self.height,
            blocks,
        };
        let new_blocks = new.blocks_of(&(0..self.height));
        for name in self.columns.keys().cloned().collect::<Vec<_>>() {
            let column = self.select(std::iter::once(&name));
            let schema = column.schema();
            let compress = |block| {
                let rows = column.read(new.rows_of(block), &schema);
                CompressedFrame::new(&rows.expect("the blocks have the same columns"))
            };
            let compressed: Vec<_> =
                RAYON.install(|| (new_blocks.clone().into_par_iter().map(compress)).collect());
            self.columns[&name].blocks = compressed.into();
        }
        self.blocks = new.blocks;
    }

    /// The table with some of its columns only. Panics if one is missing.
    pub fn select<'a>(&self, names: impl Iterator<Item = &'a PlSmallStr>) -> Self {
        let columns = names.map(|name| (name.clone(), self.columns[name].clone()));
        Self {
            columns: columns.collect(),
            height: self.height,
            blocks: self.blocks.clone(),
        }
    }

    /// The column `name` under a new name. Panics if it is missing.
    pub fn select_as(&self, name: &str, new_name: PlSmallStr) -> Self {
        Self {
            columns: PlIndexMap::from_iter([(new_name, self.columns[name].clone())]),
            height: self.height,
            blocks: self.blocks.clone(),
        }
    }

    /// Decompresses the rows of one block that are in `rows`.
    pub fn read_block(&self, block: usize, rows: &Range<usize>) -> DataFrame {
        let Range {
            start: first,
            end: last,
        } = self.rows_of(block);
        let start = rows.start.clamp(first, last);
        let end = rows.end.clamp(start, last);
        let columns = self
            .columns
            .iter()
            .map(|(name, column)| {
                let mut columns = column.blocks[block].decompress().into_columns();
                // The column can have been renamed since.
                let mut rows = columns.pop().unwrap().with_name(name.clone());
                if let Some(sorted @ (IsSorted::Ascending | IsSorted::Descending)) = column.sorted {
                    rows.set_sorted_flag(sorted);
                }
                rows
            })
            .collect();
        // SAFETY: all columns have the same blocks.
        let df = unsafe { DataFrame::new_unchecked(last - first, columns) };
        if end - start == df.height() {
            df
        } else if end - start > df.height() / 2 {
            df.slice((start - first, end - start))
        } else {
            copy_rows(&df, start - first, end - start)
        }
    }

    /// The rows of a block.
    fn rows_of(&self, block: usize) -> Range<usize> {
        match &self.blocks {
            Blocks::Even => {
                let first = block * Self::BLOCK_ROWS;
                first..(first + Self::BLOCK_ROWS).min(self.height)
            },
            Blocks::Offsets(offsets) => offsets[block]..offsets[block + 1],
        }
    }

    /// The blocks that hold `rows`.
    pub fn blocks_of(&self, rows: &Range<usize>) -> Range<usize> {
        let (start, end) = match &self.blocks {
            Blocks::Even => (
                rows.start / Self::BLOCK_ROWS,
                rows.end.div_ceil(Self::BLOCK_ROWS),
            ),
            Blocks::Offsets(offsets) => {
                let (starts, ends) = (&offsets[..offsets.len() - 1], &offsets[1..]);
                (
                    ends.partition_point(|end| *end <= rows.start),
                    starts.partition_point(|start| *start < rows.end),
                )
            },
        };
        start..end.max(start)
    }

    /// Decompresses some rows of all columns, given the schema of the table.
    pub fn read(&self, rows: Range<usize>, schema: &Schema) -> PolarsResult<DataFrame> {
        let blocks: Vec<DataFrame> = RAYON.install(|| {
            self.blocks_of(&rows)
                .into_par_iter()
                .map(|block| self.read_block(block, &rows))
                .collect()
        });
        if blocks.is_empty() {
            return DataFrame::new(0, DataFrame::empty_with_schema(schema).into_columns());
        }
        let mut df = accumulate_dataframes_vertical(blocks)?;
        // SAFETY: the columns keep their names and lengths.
        for column in unsafe { df.columns_mut_retain_schema() } {
            if let Some(sorted) = self.sorted_flag(column.name()) {
                column.set_sorted_flag(sorted);
            }
        }
        Ok(df)
    }
}

/// Copies some rows. A slice would keep all rows in memory.
fn copy_rows(df: &DataFrame, start: usize, len: usize) -> DataFrame {
    let copy = |c: &Column| {
        let Column::Series(s) = c else {
            return c.slice((start, len));
        };
        let mut builder = SeriesBuilder::new(s.dtype().clone());
        builder.reserve(len);
        builder.subslice_extend(s, start, len, ShareStrategy::Never);
        let mut rows = builder.freeze(s.name().clone());
        rows.set_sorted_flag(s.is_sorted_flag());
        rows.into_column()
    };
    let columns = df.columns().iter().map(copy).collect();
    // SAFETY: the copies have the names of the columns, and the same height.
    unsafe { DataFrame::new_unchecked(len, columns) }
}

impl std::fmt::Debug for CompressedTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompressedTable")
            .field("columns", &self.columns.keys())
            .field("height", &self.height)
            .finish()
    }
}

/// Reads some rows of a [`CompressedTable`].
pub struct CompressedScan {
    pub table: CompressedTable,
    pub rows: Range<usize>,
    pub schema: SchemaRef,
}

const COMPRESSED: &str = "COMPRESSED COLUMNS";

impl CompressedScan {
    pub fn into_ir(self) -> IR {
        let mut unified_scan_args = UnifiedScanArgs::default();
        unified_scan_args.rechunk = false;
        IR::Scan {
            sources: ScanSources::default(),
            file_info: FileInfo::new(self.schema.clone(), None, ScanStats::unknown()),
            hive_parts: None,
            predicate: None,
            predicate_file_skip_applied: None,
            output_schema: None,
            scan_type: Box::new(FileScanIR::Anonymous {
                options: Arc::new(AnonymousScanOptions {
                    skip_rows: None,
                    fmt_str: COMPRESSED,
                }),
                function: Arc::new(self),
            }),
            unified_scan_args: Box::new(unified_scan_args),
            maintain_order: true,
        }
    }

    /// Returns `None` if this is another scan.
    pub fn from_scan_type(scan_type: &FileScanIR) -> Option<&Self> {
        match scan_type {
            // Not all implementations support `as_any`.
            FileScanIR::Anonymous { options, function } if options.fmt_str == COMPRESSED => {
                function.as_any().downcast_ref()
            },
            _ => None,
        }
    }
}

impl AnonymousScan for CompressedScan {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn scan(&self, _args: AnonymousScanArgs) -> PolarsResult<DataFrame> {
        self.table.read(self.rows.clone(), &self.schema)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lists of up to `width` numbers, and the numbers of the rows.
    fn lists(start: usize, height: usize, width: usize) -> DataFrame {
        let list = |row: usize| {
            let len = row * 7919 % (width + 1);
            let values: Vec<i64> = (0..len).map(|i| (row * i) as i64).collect();
            (row % 5 != 0).then(|| Series::new(PlSmallStr::EMPTY, values))
        };
        let rows = start..start + height;
        let lists: ListChunked = rows.clone().map(list).collect();
        let lists = lists
            .cast(&DataType::List(Box::new(DataType::Int64)))
            .unwrap();
        let numbers: Vec<u64> = rows.map(|row| row as u64).collect();
        DataFrame::new(
            height,
            vec![
                lists.with_name("list".into()).into(),
                Column::new("row".into(), numbers),
            ],
        )
        .unwrap()
    }

    #[test]
    fn test_blocks() {
        const BLOCK_ROWS: usize = CompressedTable::BLOCK_ROWS;
        for (height, width, num_blocks) in [
            (0, 3, 1..=1),
            (10, 3, 1..=1),
            (BLOCK_ROWS, 3, 1..=1),
            (2 * BLOCK_ROWS + 7, 3, 3..=3),
            // About 64 MB.
            (1000, 20_000, 3..=5),
        ] {
            let df = lists(0, height, width);
            for rows_per_frame in [height.max(1), 1 + height / 3, 1 + height / 200] {
                let mut builder = CompressedTableBuilder::default();
                for start in (0..height.max(1)).step_by(rows_per_frame) {
                    builder.push(df.slice((start as i64, rows_per_frame)));
                }
                let table = builder.finish();
                assert_eq!(table.height(), height);
                let blocks = &table.columns["list"].blocks;
                assert!(num_blocks.contains(&blocks.len()));

                let schema = table.schema();
                for (start, end) in [(0, height), (0, height / 2), (height / 3, height)] {
                    let rows = table.read(start..end, &schema).unwrap();
                    assert!(rows.equals_missing(&df.slice((start as i64, end - start))));
                    for block in table.blocks_of(&(start..end)) {
                        assert!(table.read_block(block, &(start..end)).height() > 0);
                    }
                }

                // Add columns in other blocks.
                let mut builder = CompressedTableBuilder::default();
                let row = df.select(["row"]).unwrap();
                for start in (0..height.max(1)).step_by(BLOCK_ROWS) {
                    builder.push(row.slice((start as i64, BLOCK_ROWS)));
                }
                let mut other = builder.finish().select_as("row", "other".into());
                let mut both = table.clone();
                both.extend(other.clone());
                other.extend(table);
                for table in [both, other] {
                    let rows = table.read(0..height, &table.schema()).unwrap();
                    let expected = df.column("row").unwrap();
                    let other = rows.column("other").unwrap();
                    assert!(other.equals_missing(&expected.clone().with_name("other".into())));
                    assert!(rows.select(["list", "row"]).unwrap().equals_missing(&df));
                }
            }
        }
    }
}
