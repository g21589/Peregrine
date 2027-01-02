//! Columns that stay in memory compressed.

use std::any::Any;
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::Arc;

use crossbeam_channel::{Receiver, Sender, unbounded};
use polars_arrow::array::builder::ShareStrategy;
use polars_core::prelude::*;
use polars_core::runtime::RAYON;
use polars_core::series::IsSorted;
use polars_core::series::builder::SeriesBuilder;
use polars_core::utils::accumulate_dataframes_vertical;
pub use polars_ooc::{CompressedFrame, PeakGuard, SharedTables, release_unused_memory};
use polars_ooc::{RowRef, RowRun, Rows};
use polars_plan::dsl::{FileScanIR, ScanSources};
use polars_plan::plans::{AnonymousScan, AnonymousScanArgs, FileInfo, IR, ScanStats};
use polars_plan::prelude::{AnonymousScanOptions, UnifiedScanArgs};
use polars_utils::aliases::PlIndexMap;
use rayon::prelude::*;

/// If the rows are so large that a block takes more than this, it has fewer rows.
const BLOCK_BYTES: usize = 16 << 20;

/// The same for rows that take [`LARGE_ROW_BYTES`] or more, such as those with a list of all
/// values of a group. Several blocks are compressed at once, for which each is copied.
const BLOCK_BYTES_OF_LARGE_ROWS: usize = 2 << 20;
const LARGE_ROW_BYTES: usize = 1 << 10;

/// The size of a block for `height` rows that take this many bytes.
fn block_bytes(bytes: usize, height: usize) -> usize {
    if bytes / height.max(1) >= LARGE_ROW_BYTES {
        BLOCK_BYTES_OF_LARGE_ROWS
    } else {
        BLOCK_BYTES
    }
}

/// Blocks with more bytes than this are divided into morsels. They take up less memory while they
/// are processed, but each has its overhead.
const MORSEL_BYTES: usize = 4 << 20;
const MAX_MORSELS_OF_BLOCK: usize = 8;

/// The number of a column and of a block in it, and its rows unless the thread has panicked.
type CompressedBlock = (usize, usize, std::thread::Result<CompressedFrame>);

/// Compresses frames that follow each other into the blocks of a [`CompressedTable`].
#[derive(Default)]
pub struct CompressedTableBuilder {
    /// The rows after the last block, and their size.
    rest: DataFrame,
    rest_bytes: usize,
    schema: SchemaRef,
    /// The blocks of every column, if they are compressed already.
    columns: Vec<Vec<Option<CompressedFrame>>>,
    /// For every column.
    tables: Vec<Arc<SharedTables>>,
    /// Where the threads that compress blocks send them.
    compressed: Option<(Sender<CompressedBlock>, Receiver<CompressedBlock>)>,
    num_pending: usize,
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
        if self.rest_bytes >= block_bytes(self.rest_bytes, self.rest.height()) {
            let rest = std::mem::take(&mut self.rest);
            self.push_blocks(rest);
            self.rest_bytes = 0;
        }
    }

    /// Adds a block, or several ones if the rows are large.
    fn push_blocks(&mut self, df: DataFrame) {
        let bytes = df.estimated_size(false);
        let num_blocks = bytes / block_bytes(bytes, df.height());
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
        if self.offsets.is_empty() {
            self.schema = df.schema().clone();
            self.columns.resize_with(df.width(), Vec::new);
            self.tables.resize_with(df.width(), Default::default);
        }
        self.offsets.push(self.height);
        self.height += df.height();
        // The next rows can arrive while other threads compress these.
        for (i, column) in df.columns().iter().enumerate() {
            // SAFETY: the height is that of the column.
            let df = unsafe { DataFrame::new_unchecked(df.height(), vec![column.clone()]) };
            let block = self.columns[i].len();
            self.columns[i].push(None);
            let (sender, _) = self.compressed.get_or_insert_with(unbounded);
            let (sender, tables) = (sender.clone(), self.tables[i].clone());
            self.num_pending += 1;
            RAYON.spawn(move || {
                let compress = || CompressedFrame::new_similar(&df, &tables);
                let compressed = catch_unwind(AssertUnwindSafe(compress));
                drop(df);
                // Nobody receives it if the query has failed.
                _ = sender.send((i, block, compressed));
            });
        }
        drop(df);
        self.wait_until_pending(2 * RAYON.current_num_threads());
    }

    /// Waits until there are at most this many blocks of columns that are not compressed yet.
    fn wait_until_pending(&mut self, max_pending: usize) {
        while self.num_pending > max_pending {
            let (_, receiver) = self.compressed.as_ref().unwrap();
            let received = match receiver.try_recv() {
                Ok(received) => received,
                Err(_) => RAYON.block_on(|| receiver.recv()).unwrap(),
            };
            let (column, block, compressed) = received;
            match compressed {
                Ok(compressed) => self.columns[column][block] = Some(compressed),
                Err(panic) => resume_unwind(panic),
            }
            self.num_pending -= 1;
        }
    }

    /// Returns the rows as they were, if it turns out that they are few. There has to be a frame.
    pub fn decompress(mut self) -> PolarsResult<DataFrame> {
        self.wait_until_pending(0);
        let mut columns: Vec<_> = self.columns.into_iter().map(Vec::into_iter).collect();
        let blocks: Vec<Vec<CompressedFrame>> = (0..self.offsets.len())
            .map(|_| {
                let blocks = columns.iter_mut().map(|blocks| blocks.next().unwrap());
                blocks.map(Option::unwrap).collect()
            })
            .collect();
        // Frees every block once it is read.
        let mut frames: Vec<DataFrame> = RAYON.install(|| {
            let frames = blocks.into_par_iter().map(|block| {
                let height = block[0].height();
                let columns = block
                    .into_iter()
                    .map(|column| column.decompress_column_at(0));
                // SAFETY: the columns of a block have the same height.
                unsafe { DataFrame::new_unchecked(height, columns.collect()) }
            });
            frames.collect()
        });
        if self.rest.height() > 0 || frames.is_empty() {
            frames.push(self.rest);
        }
        accumulate_dataframes_vertical(frames)
    }

    pub fn finish(mut self) -> CompressedTable {
        if self.rest.height() > 0 || self.offsets.is_empty() {
            let rest = std::mem::take(&mut self.rest);
            self.push_blocks(rest);
        }
        self.wait_until_pending(0);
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
                blocks: blocks.into_iter().map(|block| block.unwrap()).collect(),
                order: None,
                chunk_lengths: None,
                sorted: None,
                constant: None,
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

impl Blocks {
    /// The rows of the block that has this row.
    fn block_of(&self, row: usize) -> (usize, Range<usize>) {
        match self {
            Self::Even => {
                let block = row / CompressedTable::BLOCK_ROWS;
                let first = block * CompressedTable::BLOCK_ROWS;
                (block, first..first + CompressedTable::BLOCK_ROWS)
            },
            Self::Offsets(offsets) => {
                let block = offsets.partition_point(|first| *first <= row) - 1;
                (block, offsets[block]..offsets[block + 1])
            },
        }
    }

    /// Finds the blocks that these rows are in.
    fn find(&self, mut rows: Vec<IdxSize>) -> FoundRows {
        let mut runs: Vec<RowRun> = Vec::new();
        let mut block_rows = 0..0;
        for (i, row) in rows.iter_mut().enumerate() {
            if !block_rows.contains(&(*row as usize)) {
                let block;
                (block, block_rows) = self.block_of(*row as usize);
                if let Some(run) = runs.last_mut() {
                    run.end = i as u32;
                }
                let chunk = block as u32;
                runs.push(RowRun { chunk, end: 0 });
            }
            *row -= block_rows.start as IdxSize;
        }
        if let Some(run) = runs.last_mut() {
            run.end = rows.len() as u32;
        }
        #[allow(clippy::unnecessary_cast)]
        let number = |row: &IdxSize| *row as u32;
        if runs.len() * MIN_ROWS_PER_RUN <= rows.len() {
            return FoundRows::Runs(rows.iter().map(number).collect(), runs);
        }
        let mut places = Vec::with_capacity(rows.len());
        for RowRun { chunk, end } in runs {
            let rows = rows[places.len()..end as usize].iter().map(number);
            places.extend(rows.map(|row| RowRef { chunk, row }));
        }
        FoundRows::Single(places)
    }
}

/// If fewer rows that follow each other are in the same block, they are read one by one.
const MIN_ROWS_PER_RUN: usize = 32;

/// See [`Rows`].
enum FoundRows {
    Single(Vec<RowRef>),
    Runs(Vec<u32>, Vec<RowRun>),
}

impl FoundRows {
    fn as_rows(&self) -> Rows<'_> {
        match self {
            Self::Single(rows) => Rows::Single(rows),
            Self::Runs(rows, runs) => Rows::Runs(rows, runs),
        }
    }
}

/// The numbers of rows, in the order in which to read them.
pub struct RowOrder {
    height: usize,
    /// Blocks of [`RowOrder::BLOCK_ROWS`] numbers.
    blocks: Vec<CompressedFrame>,
}

impl RowOrder {
    /// The rows that a thread reads at once. Finding a few of them reads one block.
    const BLOCK_ROWS: usize = 8 * 1024;

    /// Panics if a number is not below the number of rows.
    pub fn new(rows: &[IdxSize]) -> Self {
        let compress = |block: &[IdxSize]| {
            let mut numbers = block.iter();
            assert!(numbers.all(|row| (*row as usize) < rows.len()));
            let numbers = IdxCa::from_slice(PlSmallStr::EMPTY, block);
            CompressedFrame::new(&numbers.into_series().into_frame())
        };
        let blocks = rows.par_chunks(Self::BLOCK_ROWS);
        Self {
            height: rows.len(),
            blocks: RAYON.install(|| blocks.map(compress).collect()),
        }
    }

    /// The numbers of all rows.
    pub fn rows(&self) -> Vec<IdxSize> {
        self.read(0..self.height)
    }

    /// The numbers of the rows at some places in this order.
    fn read(&self, places: Range<usize>) -> Vec<IdxSize> {
        let mut rows = Vec::with_capacity(places.len());
        for block in places.start / Self::BLOCK_ROWS..places.end.div_ceil(Self::BLOCK_ROWS) {
            let first = block * Self::BLOCK_ROWS;
            let numbers = self.blocks[block].decompress_column_at(0);
            let numbers = numbers.idx().unwrap().cont_slice().unwrap();
            let start = places.start.max(first) - first;
            let end = places.end.min(first + Self::BLOCK_ROWS) - first;
            rows.extend_from_slice(&numbers[start..end]);
        }
        rows
    }
}

/// The order in which the rows of a column are read. The column itself is not changed.
#[derive(Clone)]
struct ColumnOrder {
    rows: Arc<RowOrder>,
    /// Which rows are in which block of the column.
    blocks: Blocks,
}

impl ColumnOrder {
    /// Whether the rows are in the same blocks.
    fn is_same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.rows, &other.rows) && self.blocks == other.blocks
    }
}

#[derive(Clone)]
struct TableColumn {
    /// The type of the contents, which can differ from the one that a plan promised.
    dtype: DataType,
    /// Those of the table, unless there is an order.
    blocks: Arc<[CompressedFrame]>,
    order: Option<ColumnOrder>,
    chunk_lengths: Option<Arc<[usize]>>,
    sorted: Option<IsSorted>,
    /// See [`CompressedTable::set_constant`].
    constant: Option<Scalar>,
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
        let column = &self.columns[name];
        let mut blocks = column.blocks.iter();
        column.constant.is_some()
            || (column.order.is_none() && blocks.all(|block| block.is_flagged_as_sorted()))
    }

    /// Whether [`in_order`](Self::in_order) supports a column. Panics if it is missing.
    pub fn can_be_ordered(&self, name: &str) -> bool {
        let column = &self.columns[name];
        column.order.is_none() && column.blocks.iter().all(|block| block.is_indexable())
    }

    /// The same columns with their rows in another order: row `i` is the one that has number `i` of
    /// `rows` here.
    ///
    /// The columns stay as they are, and each row is looked up when it is read. That takes several
    /// times as long as reading a whole block, but no memory. Panics if a column does not support
    /// this, see [`can_be_ordered`](Self::can_be_ordered).
    pub fn in_order(mut self, rows: &Arc<RowOrder>) -> Self {
        assert_eq!(rows.height, self.height);
        assert!(self.columns.keys().all(|name| self.can_be_ordered(name)));
        for column in self.columns.values_mut() {
            column.order = Some(ColumnOrder {
                rows: rows.clone(),
                blocks: self.blocks.clone(),
            });
            column.chunk_lengths = None;
            column.sorted = Some(IsSorted::Not);
        }
        self.blocks = Blocks::Even;
        self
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
        let column = self.columns.get(name)?;
        match column.constant {
            Some(_) => Some(IsSorted::Ascending),
            None => column.sorted,
        }
    }

    pub fn set_sorted_flag(&mut self, name: &str, sorted: IsSorted) {
        self.columns.get_mut(name).unwrap().sorted = Some(sorted);
    }

    /// The value of all rows, if the column is read as a scalar.
    pub fn constant(&self, name: &str) -> Option<&Scalar> {
        self.columns.get(name)?.constant.as_ref()
    }

    /// Reads a column as a scalar from now on, as the in-memory engine has it: that engine picks
    /// other rows by a scalar than by a column with as many equal values. All rows have to have
    /// this value.
    pub fn set_constant(&mut self, name: &str, value: Scalar) {
        self.columns.get_mut(name).unwrap().constant = Some(value);
    }

    /// The value of all rows, if they have the same.
    pub fn find_constant(&self, name: &str) -> Option<Scalar> {
        let column = self.select(std::iter::once(&PlSmallStr::from_str(name)));
        let mut value = None;
        for block in self.blocks_of(&(0..self.height)) {
            let rows = column.read_block(block, &(0..self.height));
            let found = constant_value(&rows.columns()[0])?;
            if value.get_or_insert_with(|| found.clone()) != &found {
                return None;
            }
        }
        value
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
            if self.columns[&name].order.is_some() {
                // It has blocks of its own.
                continue;
            }
            let column = self.select(std::iter::once(&name));
            let (schema, tables) = (column.schema(), SharedTables::default());
            let compress = |block| {
                let rows = column.read(new.rows_of(block), &schema);
                let rows = rows.expect("the blocks have the same columns");
                CompressedFrame::new_similar(&rows, &tables)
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
        // Most columns have the same order.
        let mut found: Option<(&ColumnOrder, FoundRows)> = None;
        let columns = self
            .columns
            .iter()
            .map(|(name, column)| {
                if let Some(value) = &column.constant {
                    return Column::new_scalar(name.clone(), value.clone(), end - start);
                }
                let values = match &column.order {
                    None => {
                        let rows = start - first..end - first;
                        column.blocks[block].decompress_rows_of_column(0, rows)
                    },
                    Some(order) => {
                        let (_, rows) = match found.take_if(|(other, _)| order.is_same(other)) {
                            Some(same) => found.insert(same),
                            None => {
                                let rows = order.rows.read(start..end);
                                found.insert((order, order.blocks.find(rows)))
                            },
                        };
                        // SAFETY: `RowOrder` checks the numbers of the rows, and `in_order` that
                        // the column has so many.
                        unsafe {
                            CompressedFrame::take_first_column(&column.blocks, rows.as_rows())
                        }
                    },
                };
                // The column can have been renamed since.
                let mut values = values.with_name(name.clone());
                if let Some(sorted @ (IsSorted::Ascending | IsSorted::Descending)) = column.sorted {
                    values.set_sorted_flag(sorted);
                }
                values
            })
            .collect();
        // SAFETY: all columns have a value for each of the rows.
        unsafe { DataFrame::new_unchecked(end - start, columns) }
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

    /// Divides `rows` into morsels: a block, or a part of one if the rows are large.
    pub fn morsels_of(&self, rows: &Range<usize>) -> Vec<(usize, Range<usize>)> {
        let blocks = self.blocks_of(rows);
        let columns = || self.columns.values().filter(|c| c.constant.is_none());
        let can_be_divided = columns()
            .all(|c| c.order.is_none() && (c.blocks.iter()).all(|b| b.can_decompress_rows()));
        let mut out = Vec::with_capacity(blocks.len());
        for block in blocks {
            let of_block = self.rows_of(block);
            let of_block = of_block.start.max(rows.start)..of_block.end.min(rows.end);
            let mut num_rows = of_block.len().max(1);
            if can_be_divided {
                let size: usize = columns().map(|c| c.blocks[block].decompressed_size()).sum();
                let num_morsels = (size * num_rows / self.rows_of(block).len().max(1))
                    .div_ceil(MORSEL_BYTES)
                    .clamp(1, MAX_MORSELS_OF_BLOCK);
                // Many functions work on 1024 values at a time.
                num_rows = num_rows.div_ceil(num_morsels).next_multiple_of(1024);
            }
            for start in of_block.clone().step_by(num_rows) {
                out.push((block, start..(start + num_rows).min(of_block.end)));
            }
        }
        out
    }

    /// Decompresses some rows of all columns, given the schema of the table.
    pub fn read(&self, rows: Range<usize>, schema: &Schema) -> PolarsResult<DataFrame> {
        let mut parts = Vec::new();
        let is_ordered = self.columns.values().all(|column| column.order.is_some());
        for block in self.blocks_of(&rows) {
            if is_ordered {
                // Every thread can read some of the rows, as none decompresses the whole block.
                let block_rows = self.rows_of(block);
                let first = block_rows.start.max(rows.start);
                let last = block_rows.end.min(rows.end);
                parts.extend((first..last).step_by(RowOrder::BLOCK_ROWS).map(|start| {
                    let end = (start + RowOrder::BLOCK_ROWS).min(last);
                    (block, start..end)
                }));
            } else {
                parts.push((block, rows.clone()));
            }
        }
        let blocks: Vec<DataFrame> = if parts.len() <= 1 {
            let mut parts = parts.iter();
            parts
                .next()
                .map(|(block, rows)| self.read_block(*block, rows))
                .into_iter()
                .collect()
        } else {
            RAYON.install(|| {
                parts
                    .par_iter()
                    .map(|(block, rows)| self.read_block(*block, rows))
                    .collect()
            })
        };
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

/// The value of all rows of a column, if they have the same. Returns `None` for types that cannot be
/// compared.
pub fn constant_value(column: &Column) -> Option<Scalar> {
    if let Column::Scalar(column) = column {
        return (!column.is_empty()).then(|| column.scalar().clone());
    }
    if column.is_empty() || column.dtype().contains_objects() {
        return None;
    }
    let value = Scalar::new(column.dtype().clone(), column.get(0).ok()?.into_static());
    let is_constant = if column.len() == 1 {
        true
    } else if value.is_null() {
        column.null_count() == column.len()
    } else {
        let is_same = |rows: Column| {
            let constant = Column::new_scalar(rows.name().clone(), value.clone(), rows.len());
            let is_same = rows.equal_missing(&constant);
            rows.null_count() == 0 && is_same.is_ok_and(|is_same| is_same.all())
        };
        // Most columns that are not constant end with another value.
        is_same(column.tail(Some(1))) && is_same(column.clone())
    };
    is_constant.then_some(value)
}

/// Selects some of the rows of a column. Copies them if they are few, as a slice would keep all rows
/// in memory.
pub fn select_rows(column: Column, start: usize, len: usize) -> Column {
    if len == column.len() {
        return column;
    }
    let Column::Series(s) = &column else {
        return column.slice((start, len));
    };
    if len > column.len() / 2 {
        return column.slice((start, len));
    }
    let mut builder = SeriesBuilder::new(s.dtype().clone());
    builder.reserve(len);
    builder.subslice_extend(s, start, len, ShareStrategy::Never);
    let mut rows = builder.freeze(s.name().clone());
    rows.set_sorted_flag(s.is_sorted_flag());
    rows.into_column()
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
    fn test_constants() {
        let height = CompressedTable::BLOCK_ROWS + 7;
        let table = |values: Vec<Column>| {
            let df = DataFrame::new(height, values).unwrap();
            let mut builder = CompressedTableBuilder::default();
            for start in (0..height).step_by(CompressedTable::BLOCK_ROWS) {
                builder.push(df.slice((start as i64, CompressedTable::BLOCK_ROWS)));
            }
            builder.finish()
        };
        let full = |value: Option<f64>| {
            Float64Chunked::from_iter_options("x".into(), std::iter::repeat_n(value, height))
        };
        let constant = |values: Column| table(vec![values]).find_constant("x");
        assert_eq!(constant(full(Some(2.5)).into_column()), Some(2.5f64.into()));
        let null = constant(full(None).into_column()).unwrap();
        assert!(null.is_null() && null.dtype() == &DataType::Float64);
        // Another value or null in one row, in either block.
        for row in [0, 5, height - 1] {
            for value in [None, Some(3.0)] {
                let values = (0..height).map(|i| if i == row { value } else { Some(2.5) });
                let values = Float64Chunked::from_iter_options("x".into(), values);
                assert_eq!(constant(values.into_column()), None);
            }
        }

        let mut table = table(vec![
            full(Some(2.5)).into_column(),
            Column::new("row".into(), (0..height as u64).collect::<Vec<_>>()),
        ]);
        assert_eq!(table.find_constant("row"), None);
        assert_eq!(table.constant("x"), None);
        table.set_constant("x", 2.5f64.into());
        assert_eq!(table.sorted_flag("x"), Some(IsSorted::Ascending));
        assert_eq!(table.sorted_flag("row"), None);
        for rows in [0..height, 3..9, height - 2..height] {
            let df = table.read(rows.clone(), &table.schema()).unwrap();
            let x = df.column("x").unwrap();
            assert!(x.equals(&full(Some(2.5)).into_column().slice(0..rows.len())));
            let expected: Vec<u64> = rows.map(|row| row as u64).collect();
            let expected = Column::new("row".into(), expected);
            assert!(df.column("row").unwrap().equals(&expected));
        }
    }

    #[test]
    fn test_blocks() {
        const BLOCK_ROWS: usize = CompressedTable::BLOCK_ROWS;
        for (height, width, num_blocks) in [
            (0, 3, 1..=1),
            (10, 3, 1..=1),
            (BLOCK_ROWS, 3, 1..=1),
            (2 * BLOCK_ROWS + 7, 3, 3..=3),
            // About 64 MB in large rows.
            (1000, 20_000, 24..=48),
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
                assert!(
                    num_blocks.contains(&blocks.len()),
                    "{} blocks",
                    blocks.len()
                );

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
                for table in [&both, &other] {
                    let rows = table.read(0..height, &table.schema()).unwrap();
                    let expected = df.column("row").unwrap();
                    let other = rows.column("other").unwrap();
                    assert!(other.equals_missing(&expected.clone().with_name("other".into())));
                    assert!(rows.select(["list", "row"]).unwrap().equals_missing(&df));
                }

                // Read the rows of these columns in another order.
                let order: Vec<IdxSize> = (0..height as IdxSize)
                    .map(|row| row * 7919 % height as IdxSize)
                    .collect();
                let expected = unsafe { df.take_slice_unchecked(&order) };
                let order = Arc::new(RowOrder::new(&order));
                assert!(!both.can_be_ordered("list"));
                for table in [&both, &other] {
                    let columns = ["row".into(), "other".into()];
                    let ordered = table.select(columns.iter()).in_order(&order);
                    assert!(!ordered.can_be_ordered("row"));
                    // These have the blocks of the first table.
                    let mut with_others = both.select_as("list", "in blocks".into());
                    with_others.extend(ordered.clone());
                    for (start, end) in [(0, height), (0, height / 2), (height / 3, height)] {
                        let expected = expected.slice((start as i64, end - start));
                        let expected = expected.column("row").unwrap();
                        for table in [&ordered, &with_others] {
                            let rows = table.read(start..end, &table.schema()).unwrap();
                            assert!(rows.column("row").unwrap().equals_missing(expected));
                            let other = rows.column("other").unwrap().clone();
                            assert!(other.with_name("row".into()).equals_missing(expected));
                        }
                    }
                }
            }
        }
    }
}
