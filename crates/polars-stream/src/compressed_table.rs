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

/// Compresses frames that follow each other into the blocks of a [`CompressedTable`].
#[derive(Default)]
pub struct CompressedTableBuilder {
    /// Frames that are not compressed yet.
    pending: Vec<DataFrame>,
    schema: SchemaRef,
    columns: Vec<Vec<CompressedFrame>>,
    height: usize,
}

impl CompressedTableBuilder {
    /// Adds the next [`CompressedTable::BLOCK_ROWS`] rows. Only the last frame can have fewer.
    pub fn push(&mut self, df: DataFrame) {
        assert!(self.height.is_multiple_of(CompressedTable::BLOCK_ROWS));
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
        self.compress();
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
        }
    }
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
}

impl CompressedTable {
    /// The number of rows of every block except the last.
    pub const BLOCK_ROWS: usize = 96 * 1024;

    /// A table without columns.
    pub fn new(height: usize) -> Self {
        Self {
            columns: Default::default(),
            height,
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
    pub fn extend(&mut self, other: CompressedTable) {
        assert_eq!(other.height, self.height);
        self.columns.extend(other.columns);
    }

    /// The table with some of its columns only. Panics if one is missing.
    pub fn select<'a>(&self, names: impl Iterator<Item = &'a PlSmallStr>) -> Self {
        let columns = names.map(|name| (name.clone(), self.columns[name].clone()));
        Self {
            columns: columns.collect(),
            height: self.height,
        }
    }

    /// The column `name` under a new name. Panics if it is missing.
    pub fn select_as(&self, name: &str, new_name: PlSmallStr) -> Self {
        Self {
            columns: PlIndexMap::from_iter([(new_name, self.columns[name].clone())]),
            height: self.height,
        }
    }

    /// Decompresses the rows of one block that are in `rows`.
    pub fn read_block(&self, block: usize, rows: &Range<usize>) -> DataFrame {
        let first = block * Self::BLOCK_ROWS;
        let last = (first + Self::BLOCK_ROWS).min(self.height);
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

    /// The blocks that hold `rows`.
    pub fn blocks_of(&self, rows: &Range<usize>) -> Range<usize> {
        let start = rows.start / Self::BLOCK_ROWS;
        start..rows.end.div_ceil(Self::BLOCK_ROWS).max(start)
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
