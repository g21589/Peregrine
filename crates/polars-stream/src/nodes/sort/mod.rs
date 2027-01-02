//! A sort that keeps its data in memory in a compressed form.
//!
//! 1. The input is compressed as it arrives.
//! 2. The rows are divided into up to 1024 buckets by their keys, which takes about 12 bits for
//!    each row.
//! 3. The compressed blocks are divided into parts with some of the buckets, which are in order there.
//!    So a bucket is read from ranges of rows, which takes much less time than to read rows from all
//!    over the memory, and a part is freed once its buckets were sent. Columns that would take more
//!    memory this way, such as numbers that go up in the input, stay as they are.
//! 4. For one morsel of the output after another, the keys of its bucket are packed into one
//!    integer per row, and sorted.
//! 5. The other columns are read in the order of the bucket, and then put in that of the keys.
//!
//! Rows with equal keys are returned in the same order as by the in-memory engine. If that engine
//! sorts them with an unstable sort, all rows are sorted before the first morsel.
//!
//! If the only key is the whole output, its values are counted where that is possible.

mod buckets;
mod counts;
mod keys;
pub mod quantile;
#[cfg(feature = "rank")]
pub mod rank;
mod tuning;

use std::borrow::Cow;
use std::cell::OnceCell;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use parking_lot::Mutex;
use polars_arrow::array::builder::ShareStrategy;
use polars_async::executor::{JoinHandle, TaskPriority, TaskScope};
use polars_core::chunked_array::ops::sort::arg_bottom_k::{
    _arg_bottom_k, arg_bottom_k_of_groups, is_arg_bottom_k_stable,
};
use polars_core::chunked_array::ops::sort::is_arg_sort_stable;
use polars_core::chunked_array::ops::sort::options::SortMultipleOptions;
use polars_core::frame::DataFrame;
use polars_core::prelude::{Column, IdxCa, InitHashMaps, IntoColumn, PlHashSet, Series};
use polars_core::runtime::RAYON;
use polars_core::schema::Schema;
use polars_core::series::IsSorted;
use polars_core::series::builder::SeriesBuilder;
use polars_core::utils::accumulate_dataframes_vertical_unchecked;
use polars_error::PolarsResult;
use polars_ooc::{
    AscendingRows, CompressedChunks, CompressedFrame, CompressedNumbers, RowRun, SharedTables,
    Split,
};
use polars_utils::IdxSize;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::slice_enum::Slice;
use polars_utils::sync::SyncPtr;
use rayon::prelude::*;

use self::buckets::{Buckets, SAMPLES_PER_BUCKET, Splitter};
use self::counts::{SortedValues, ValueCounter, ValueCounts};
pub use self::keys::is_sortable;
use self::keys::{KeyBlocks, KeyPart, PartRange, SortKey, SortedRows, sort_rows};
use self::tuning::SortTuning;
use super::in_memory_source::{InMemorySourceNode, in_memory_morsel_size, spawn_in_memory_senders};
use super::{ComputeNode, NodeMemoryUsage};
use crate::execute::StreamingExecutionState;
use crate::graph::PortState;
use crate::morsel::MorselSeq;
use crate::pipe::{RecvPort, SendPort};

enum BlockData {
    Raw(DataFrame),
    Compressed(CompressedFrame),
}

impl BlockData {
    fn height(&self) -> usize {
        match self {
            Self::Raw(df) => df.height(),
            Self::Compressed(df) => df.height(),
        }
    }

    fn column(&self, name: &str) -> Column {
        match self {
            Self::Raw(df) => df.column(name).unwrap().clone(),
            Self::Compressed(df) => df.decompress_column(name).unwrap(),
        }
    }

    fn compress(self, tables: &SharedTables) -> CompressedFrame {
        match self {
            Self::Raw(df) => CompressedFrame::new_indexable(&df, tables),
            Self::Compressed(df) => df,
        }
    }
}

/// A part of the input.
struct Block {
    seq: MorselSeq,
    data: BlockData,
    key_ranges: Vec<PartRange>,
    /// The first and the last value of the first key, which tell with their sorted flag whether
    /// the whole key is flagged as sorted.
    key_ends: Series,
    /// The nulls in the first key.
    key_nulls: usize,
    /// Whether the values were counted, so that the block is not needed.
    is_counted: bool,
}

impl Block {
    fn new(
        seq: MorselSeq,
        df: DataFrame,
        keys: &[SortKey],
        // If it has to be compressed.
        tables: Option<&SharedTables>,
        is_counted: bool,
    ) -> Self {
        let data = BlockData::Raw(df);
        let (parts, _) = key_parts(|name| data.column(name), keys);
        let key_ranges = parts.iter().map(PartRange::of).collect();
        let (key_ends, key_nulls) = ends_and_nulls(&data.column(&keys[0].name));
        Self {
            seq,
            data: match tables {
                Some(tables) => BlockData::Compressed(data.compress(tables)),
                None => data,
            },
            key_ranges,
            key_ends,
            key_nulls,
            is_counted,
        }
    }
}

#[derive(Default)]
struct Buffer {
    blocks: Mutex<Vec<Block>>,
    tables: SharedTables,
    /// Set if it is enough to know how many rows have each value of the only key.
    counter: Option<ValueCounter>,
    /// The size of the input before compression.
    bytes: AtomicU64,
}

enum Buffered {
    /// A small input.
    Whole(DataFrame),
    /// The blocks in the order of the input.
    Blocks(Vec<Block>),
    /// The values of the only column.
    Values(SortedValues),
}

impl Buffer {
    /// Starts to receive the input.
    fn spawn_receivers<'env, 's>(
        &'env self,
        scope: &'s TaskScope<'s, 'env>,
        recv: RecvPort<'_>,
        keys: &'env [SortKey],
        tuning: &'env SortTuning,
        join_handles: &mut Vec<JoinHandle<PolarsResult<()>>>,
    ) {
        for mut recv in recv.parallel() {
            join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                let mut blocks: Vec<Block> = Vec::new();
                let mut counts = ValueCounts::default();
                while let Ok(mut morsel) = recv.recv().await {
                    morsel.take_consume_token();
                    let seq = morsel.seq();
                    let df = morsel.into_df().await;
                    if df.height() == 0 {
                        continue;
                    }
                    let size = df.estimated_size(false) as u64;
                    let total = self.bytes.fetch_add(size, Ordering::Relaxed) + size;
                    let is_large = total > tuning.compress_threshold_bytes;
                    let is_counted = self.counter.as_ref().is_some_and(|counter| {
                        let values = df.column(&keys[0].name).unwrap();
                        counter.count(values.as_materialized_series(), &mut counts)
                    });
                    if is_large && is_counted {
                        blocks.retain(|block| !block.is_counted);
                        continue;
                    }
                    let tables = is_large.then_some(&self.tables);
                    blocks.push(Block::new(seq, df, keys, tables, is_counted));
                }
                if let Some(counter) = &self.counter {
                    counter.add(counts);
                }
                self.blocks.lock().append(&mut blocks);
                Ok(())
            }));
        }
    }

    fn finish(self, tuning: &SortTuning, input_schema: &Schema, keys: &[SortKey]) -> Buffered {
        let mut blocks = self.blocks.into_inner();
        blocks.sort_by_key(|block| block.seq);
        let is_large = self.bytes.into_inner() > tuning.compress_threshold_bytes;
        if is_large && let Some(values) = self.counter.and_then(ValueCounter::finish) {
            blocks.retain(|block| !block.is_counted);
            if blocks.is_empty() {
                return Buffered::Values(values);
            }
            // The other blocks have to be sorted, and these values with them.
            let height = values.height();
            let starts = (0..height).into_par_iter().step_by(ROWS_PER_COUNTED_BLOCK);
            blocks.par_extend(starts.map(|start| {
                let range = start..height.min(start + ROWS_PER_COUNTED_BLOCK);
                let df = values.rows(range).into_frame();
                Block::new(MorselSeq::new(0), df, keys, Some(&self.tables), false)
            }));
            return Buffered::Blocks(blocks);
        }
        if blocks.is_empty() {
            return Buffered::Whole(DataFrame::empty_with_schema(input_schema));
        }
        if is_large {
            return Buffered::Blocks(blocks);
        }
        let frames = blocks.into_iter().map(|block| match block.data {
            BlockData::Raw(df) => df,
            BlockData::Compressed(df) => df.decompress(),
        });
        Buffered::Whole(accumulate_dataframes_vertical_unchecked(frames))
    }
}

/// Compresses the blocks that are not yet, and gets the ranges of all keys.
fn compress_blocks(blocks: Vec<Block>, keys: &[SortKey]) -> (CompressedChunks, Keys) {
    let (_, key_of_part) = key_parts(|name| blocks[0].data.column(name), keys);
    let mut ranges = blocks[0].key_ranges.clone();
    for block in &blocks[1..] {
        for (range, other) in ranges.iter_mut().zip(&block.key_ranges) {
            range.extend(other.clone());
        }
    }
    let tables = SharedTables::default();
    let chunks = blocks
        .into_par_iter()
        .map(|block| block.data.compress(&tables));
    let keys = Keys {
        keys: keys.to_vec(),
        ranges: ranges.into_iter().zip(key_of_part).collect(),
    };
    (CompressedChunks::new(chunks.collect()), keys)
}

/// The input and the order to return it in.
struct SortedChunks {
    /// `None` if the values were counted.
    chunks: Option<CompressedChunks>,
    /// The number of rows of the input.
    height: usize,
    order: RowOrder,
    /// The rows of each morsel.
    morsels: Vec<MorselRows>,
    /// The next morsel to send.
    seq: AtomicU64,
}

enum RowOrder {
    /// The rows of the output, by their number in the input.
    Rows(Vec<IdxSize>),
    /// The rows of one bucket after another.
    Buckets(BucketSort),
    /// The rows themselves, which have only the key.
    Values(SortedValues),
}

struct MorselRows {
    bucket: usize,
    /// Within the bucket, or within all rows if these are sorted.
    range: Range<usize>,
}

/// Positions of rows in their bucket, in as few bits as they need.
struct Positions(CompressedNumbers);

impl Positions {
    fn new(positions: impl Iterator<Item = IdxSize>) -> Self {
        #[allow(clippy::useless_conversion)]
        let positions: Vec<u64> = positions.map(u64::from).collect();
        Self(CompressedNumbers::new(&positions))
    }

    fn get(&self, range: Range<usize>) -> Vec<IdxSize> {
        let mut out = Vec::with_capacity(range.len());
        self.0.for_each(range, |positions| {
            out.extend(positions.iter().map(|position| *position as IdxSize));
        });
        out
    }
}

/// Keeps the lower 32 bits of integers, in the memory that they had.
fn lower_bits(mut data: Vec<u64>) -> Vec<u64> {
    let len = data.len();
    let source = data.as_mut_ptr();
    for i in 0..len {
        // SAFETY: both are in bounds, and integers that are not read yet are not overwritten.
        unsafe {
            source
                .cast::<u32>()
                .add(i)
                .write(source.add(i).read() as u32)
        };
    }
    data.truncate(len.div_ceil(2));
    data.shrink_to_fit();
    data
}

/// The keys to sort by, and what is known about their values.
struct Keys {
    keys: Vec<SortKey>,
    /// The ranges of the parts of the keys, and the index of the key that each belongs to.
    ranges: Vec<(PartRange, usize)>,
}

struct BucketSort {
    keys: Keys,
    buckets: Buckets,
    /// Some of the columns, divided into parts that have so many buckets each.
    parts: Vec<Part>,
    buckets_per_part: usize,
    /// The names of these columns.
    divided: PlHashSet<PlSmallStr>,
    /// The sorted rows of each bucket, if they had to be sorted at once.
    sorted: Option<Vec<Positions>>,
    /// The keys that are in the output.
    output_keys: Vec<PlSmallStr>,
    /// The buckets that more than one morsel reads.
    shared: Vec<SharedBucket>,
}

/// A part of every block, in which the rows have the order of their buckets.
struct Part {
    chunks: Mutex<Option<Arc<CompressedChunks>>>,
    /// The number of morsels that did not read it yet.
    morsels_left: AtomicUsize,
}

#[derive(Default)]
struct SharedBucket {
    sorted: Mutex<Option<Arc<SortedBucket>>>,
    /// The number of morsels that did not read it yet.
    morsels_left: AtomicUsize,
}

/// The order of the rows of a bucket.
struct SortedBucket {
    /// The positions in the bucket of the sorted rows.
    order: Vec<IdxSize>,
    /// The key columns that are in the output, sorted.
    keys: Vec<Column>,
}

/// Some of the rows of a bucket, which are in the order of the input.
enum Selected {
    Range(Range<usize>),
    /// By their position.
    Positions(Vec<IdxSize>),
}

impl Selected {
    /// Selects the rows at these positions. Also returns the positions of these within the selected
    /// rows.
    fn new(order: Cow<'_, [IdxSize]>, height: usize) -> (Self, Cow<'_, [IdxSize]>) {
        if order.len() == height {
            return (Self::Range(0..height), order);
        }
        // For each row the position in the order from one on, or zero if it is not there.
        let mut positions = vec![0 as IdxSize; height];
        for (i, row) in order.iter().enumerate() {
            positions[*row as usize] = i as IdxSize + 1;
        }
        let mut rows = Vec::with_capacity(order.len());
        let mut order = vec![0 as IdxSize; order.len()];
        for (row, position) in positions.into_iter().enumerate() {
            if position > 0 {
                order[position as usize - 1] = rows.len() as IdxSize;
                rows.push(row as IdxSize);
            }
        }
        (Self::Positions(rows), Cow::Owned(order))
    }
}

/// Reads some rows of a bucket.
struct BucketReader<'a> {
    sort: &'a BucketSort,
    bucket: usize,
    selected: Selected,
    /// The blocks with the columns that are not divided, and where the rows are there.
    chunks: &'a CompressedChunks,
    rows: OnceCell<AscendingRows>,
    /// The same for the other columns.
    part: Option<Arc<CompressedChunks>>,
    places: OnceCell<AscendingRows>,
}

impl BucketReader<'_> {
    /// The numbers of the rows in the input.
    fn row_numbers(&self) -> Vec<IdxSize> {
        let buckets = &self.sort.buckets;
        match &self.selected {
            Selected::Range(range) => buckets.rows(self.bucket, range.clone()),
            Selected::Positions(positions) => {
                let all = buckets.rows(self.bucket, 0..buckets.height(self.bucket));
                positions.iter().map(|i| all[*i as usize]).collect()
            },
        }
    }

    fn find_rows(&self) -> AscendingRows {
        let buckets = &self.sort.buckets;
        let (rows, runs) = match &self.selected {
            Selected::Range(range) => buckets.rows_of_blocks(self.bucket, range.clone()),
            Selected::Positions(positions) => {
                let all = 0..buckets.height(self.bucket);
                let (rows, runs) = buckets.rows_of_blocks(self.bucket, all);
                let blocks = runs.iter().map(|run| (run.chunk, run.end as usize));
                select_positions(positions, blocks, |_, position| rows[position])
            },
        };
        self.chunks.runs(rows, runs)
    }

    fn find_places(&self, part: &CompressedChunks) -> AscendingRows {
        let buckets = &self.sort.buckets;
        let first = self.bucket / self.sort.buckets_per_part * self.sort.buckets_per_part;
        match &self.selected {
            Selected::Range(range) => {
                part.ranges(buckets.places(self.bucket, range.clone(), first))
            },
            Selected::Positions(positions) => {
                let all = 0..buckets.height(self.bucket);
                let ranges = buckets.places(self.bucket, all, first);
                let mut end = 0;
                let blocks = ranges.iter().map(|range| {
                    end += (range.end - range.start) as usize;
                    (range.chunk, end)
                });
                let blocks: Vec<_> = blocks.collect();
                let place =
                    |i: usize, position: usize| ranges[i].end - (blocks[i].1 - position) as u32;
                let (rows, runs) = select_positions(positions, blocks.iter().copied(), place);
                part.runs(rows, runs)
            },
        }
    }

    /// Panics if there is no such column.
    fn column(&self, name: &PlSmallStr) -> Column {
        if let Some(part) = &self.part
            && self.sort.divided.contains(name)
        {
            let places = self.places.get_or_init(|| self.find_places(part));
            return part.take_ascending(places, name);
        }
        let rows = self.rows.get_or_init(|| self.find_rows());
        self.chunks.take_ascending(rows, name)
    }
}

/// Finds the rows at positions that go up. `blocks` are the blocks of all rows, with the position
/// after the last one in each, and `row` tells the number of a row in its block, given the position of
/// the block in `blocks` and that of the row.
fn select_positions(
    positions: &[IdxSize],
    blocks: impl Iterator<Item = (u32, usize)>,
    row: impl Fn(usize, usize) -> u32,
) -> (Vec<u32>, Vec<RowRun>) {
    let mut rows = Vec::with_capacity(positions.len());
    let mut runs = Vec::new();
    for (i, (chunk, end)) in blocks.enumerate() {
        let start = rows.len();
        let of_block = positions[start..].iter().map(|position| *position as usize);
        rows.extend(
            of_block
                .take_while(|position| *position < end)
                .map(|at| row(i, at)),
        );
        if rows.len() > start {
            let end = rows.len() as u32;
            runs.push(RowRun { chunk, end });
        }
    }
    (rows, runs)
}

/// The size of morsels with more columns than this is reduced.
const COLUMNS_PER_MORSEL: usize = 4;
const MIN_MORSEL_ROWS: usize = 1 << 14;

const ROWS_PER_COUNTED_BLOCK: usize = 1 << 18;

/// How many row numbers of a bucket to look up at a time.
const ROWS_PER_STEP: usize = 1 << 17;

enum SortState {
    Buffer(Buffer),
    /// The rows of a small input, sorted by the in-memory engine.
    Source(InMemorySourceNode),
    Sorted(SortedChunks),
    Done,
}

/// What a sort returns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SortOutput {
    /// The sorted rows.
    Rows,
    /// The first rows. Of rows with equal keys these are the ones that the in-memory `top_k_by`
    /// picks.
    TopK(IdxSize),
    /// The number that each of the sorted rows has in the input, in a column of this name.
    RowNumbers(PlSmallStr),
}

/// Sorts its input by columns of which [`is_sortable`] holds.
pub struct SortNode {
    state: SortState,
    keys: Vec<SortKey>,
    input_schema: Arc<Schema>,
    /// The names of the output columns.
    output: Vec<PlSmallStr>,
    slice: Option<Slice>,
    sort_options: SortMultipleOptions,
    limit: Option<IdxSize>,
    /// Set for the first rows only, and to return those that the in-memory `top_k_by` picks from
    /// rows with equal keys. The limit is the same.
    top_k: Option<IdxSize>,
    /// The output column for the numbers of the rows in the input.
    row_numbers: Option<PlSmallStr>,
    tuning: SortTuning,
}

struct Blocks<'a> {
    keys: &'a [SortKey],
    chunks: &'a CompressedChunks,
}

impl KeyBlocks for Blocks<'_> {
    fn heights(&self) -> Vec<usize> {
        let chunks = self.chunks.chunks().iter();
        chunks.map(CompressedFrame::height).collect()
    }

    fn parts(&self, block: usize) -> Vec<KeyPart> {
        let chunk = &self.chunks.chunks()[block];
        key_parts(|name| chunk.decompress_column(name).unwrap(), self.keys).0
    }
}

/// The parts of all keys, and the index of the key that each belongs to.
fn key_parts(
    column: impl Fn(&PlSmallStr) -> Column,
    keys: &[SortKey],
) -> (Vec<KeyPart>, Vec<usize>) {
    let mut parts = Vec::with_capacity(keys.len());
    let mut key_of_part = Vec::with_capacity(keys.len());
    for (i, key) in keys.iter().enumerate() {
        KeyPart::from_column(&column(&key.name), &mut parts);
        key_of_part.resize(parts.len(), i);
    }
    (parts, key_of_part)
}

/// The first and the last value of a column that is not empty, and its number of nulls.
fn ends_and_nulls(column: &Column) -> (Series, usize) {
    let series = column.as_materialized_series();
    // Slices would keep the whole column in memory.
    let mut builder = SeriesBuilder::new(series.dtype().clone());
    builder.subslice_extend(series, 0, 1, ShareStrategy::Never);
    if series.len() > 1 {
        builder.subslice_extend(series, series.len() - 1, 1, ShareStrategy::Never);
    }
    let mut ends = builder.freeze(series.name().clone());
    if series.len() > 1 {
        ends.set_sorted_flag(series.is_sorted_flag());
    }
    (ends, series.null_count())
}

impl SortNode {
    pub fn new(
        keys: Vec<PlSmallStr>,
        input_schema: Arc<Schema>,
        projection: Option<Vec<PlSmallStr>>,
        slice: Option<Slice>,
        mut sort_options: SortMultipleOptions,
        output: SortOutput,
    ) -> Self {
        assert_eq!(sort_options.descending.len(), keys.len());
        assert_eq!(sort_options.nulls_last.len(), keys.len());
        let limit = sort_options.limit.take();
        let (top_k, row_numbers) = match output {
            SortOutput::Rows => (None, None),
            SortOutput::TopK(k) => (Some(k), None),
            SortOutput::RowNumbers(name) => (None, Some(name)),
        };
        let limit = top_k.or(limit);
        let output = projection.unwrap_or_else(|| {
            let input = input_schema.iter_names_cloned();
            input.chain(row_numbers.clone()).collect()
        });
        let keys = keys
            .into_iter()
            .zip(&sort_options.descending)
            .zip(&sort_options.nulls_last)
            .map(|((name, descending), nulls_last)| SortKey {
                name,
                descending: *descending,
                nulls_last: *nulls_last,
            })
            .collect::<Vec<_>>();
        let counter = match keys.as_slice() {
            // It does not matter which of equal rows comes first if they have nothing else.
            [key] if output == [key.name.clone()] && row_numbers.is_none() && top_k.is_none() => {
                ValueCounter::new(key.clone(), input_schema.get(&key.name).unwrap())
            },
            _ => None,
        };
        Self {
            state: SortState::Buffer(Buffer {
                counter,
                ..Default::default()
            }),
            keys,
            input_schema,
            output,
            slice,
            sort_options,
            limit,
            top_k,
            row_numbers,
            tuning: SortTuning::from_env(),
        }
    }

    /// The rows of the sorted output to emit. The limit applies before the slice.
    fn output_range(&self, height: usize) -> Range<usize> {
        let height = self
            .limit
            .map_or(height, |limit| height.min(limit as usize));
        self.slice.map_or(0..height, |s| s.resolve(height))
    }

    /// Turns the buffered input into the state that emits the sorted output.
    fn finish_buffer(&self, buffer: Buffer, num_pipelines: usize) -> PolarsResult<SortState> {
        match RAYON.install(|| buffer.finish(&self.tuning, &self.input_schema, &self.keys)) {
            Buffered::Values(values) => {
                let height = values.height();
                Ok(SortState::Sorted(SortedChunks::new(
                    None,
                    height,
                    RowOrder::Values(values),
                    self.output_range(height),
                    in_memory_morsel_size(height, num_pipelines),
                )))
            },
            Buffered::Blocks(blocks) => {
                let sorted = RAYON.install(|| self.sort_blocks(blocks, num_pipelines));
                Ok(SortState::Sorted(sorted))
            },
            Buffered::Whole(df) => Ok(SortState::Source(InMemorySourceNode::new(
                Arc::new(self.sort_in_memory(df)?),
                MorselSeq::new(0),
            ))),
        }
    }

    fn sort_in_memory(&self, mut df: DataFrame) -> PolarsResult<DataFrame> {
        let range = self.output_range(df.height());
        let by_columns = df.select_to_vec(self.keys.iter().map(|key| key.name.clone()))?;
        if let Some(name) = &self.row_numbers {
            df = df.with_row_index(name.clone(), None)?;
        }
        if let Some(k) = self.top_k {
            df = df.select(self.output.iter().cloned())?;
            let rows = _arg_bottom_k(k as usize, &by_columns, self.sort_options.clone())?;
            // SAFETY: these are numbers of rows.
            let df = unsafe { df.take_unchecked(&rows.into_inner()) };
            return Ok(df.slice(range));
        }
        df = df.select(self.output.iter().cloned())?;
        if df.width() == 0 {
            // `sort_impl` returns early for frames without columns and ignores the slice.
            return Ok(df.slice(range));
        }
        if range.start == 0 {
            // With a slice that starts at 0, `sort_impl` looks for the smallest rows, which
            // encodes the keys.
            let df = df.sort_impl(by_columns, self.sort_options.clone(), None)?;
            return Ok(df.slice(Slice::head(range.len())));
        }
        df.sort_impl(by_columns, self.sort_options.clone(), Some(range.into()))
    }

    /// Whether the in-memory engine keeps rows with equal keys in order.
    fn is_stable(&self, ranges: &[(PartRange, usize)]) -> bool {
        let mut has_nulls = vec![false; self.keys.len()];
        for (range, key) in ranges {
            has_nulls[*key] |= range.has_nulls();
        }
        let dtypes = self.keys.iter().map(|key| self.input_schema.get(&key.name));
        let dtypes: Vec<_> = dtypes.map(|dtype| dtype.unwrap().clone()).collect();
        if self.top_k.is_some() {
            return is_arg_bottom_k_stable(&dtypes, &has_nulls, &self.sort_options);
        }
        is_arg_sort_stable(&dtypes, &has_nulls, &self.sort_options)
    }

    /// If the only key is flagged as sorted the other way, the in-memory engine reverses its
    /// values, and with them the order of rows with equal keys. Returns the rows in this order.
    fn reversed_rows(&self, blocks: &[Block]) -> Option<Vec<IdxSize>> {
        let [key] = self.keys.as_slice() else {
            return None;
        };
        if self.sort_options.maintain_order || self.top_k.is_some() {
            return None;
        }
        let mut ends = blocks[0].key_ends.clone();
        for block in &blocks[1..] {
            ends.append(&block.key_ends).unwrap();
        }
        let reverse = if key.descending {
            IsSorted::Ascending
        } else {
            IsSorted::Descending
        };
        let height: usize = blocks.iter().map(|block| block.data.height()).sum();
        let num_nulls: usize = blocks.iter().map(|block| block.key_nulls).sum();
        if ends.is_sorted_flag() != reverse || num_nulls == height {
            return None;
        }
        let (nulls, values) = if ends.get(0).unwrap().is_null() {
            (0..num_nulls, num_nulls..height)
        } else {
            (height - num_nulls..height, 0..height - num_nulls)
        };
        let nulls = nulls.map(|row| row as IdxSize);
        let values = values.rev().map(|row| row as IdxSize);
        Some(if key.nulls_last {
            values.chain(nulls).collect()
        } else {
            nulls.chain(values).collect()
        })
    }

    fn sort_blocks(&self, blocks: Vec<Block>, num_pipelines: usize) -> SortedChunks {
        let reversed_rows = self.reversed_rows(&blocks);
        let (mut chunks, keys) = compress_blocks(blocks, &self.keys);
        let start = std::time::Instant::now();
        let height = chunks.height();
        let range = self.output_range(height);
        let morsel_size = in_memory_morsel_size(chunks.height(), num_pipelines);
        // Smaller morsels if there are many columns to put in order.
        let morsel_size = (COLUMNS_PER_MORSEL * morsel_size / self.output.len().max(1))
            .clamp(MIN_MORSEL_ROWS.min(morsel_size), morsel_size);
        let order = if let Some(rows) = reversed_rows {
            RowOrder::Rows(rows)
        } else {
            let is_stable = self.is_stable(&keys.ranges);
            let num_buckets = chunks.height().div_ceil(morsel_size);
            let mut sort = BucketSort::new(keys, &chunks, num_buckets);
            if !is_stable && let Some(k) = self.top_k {
                RowOrder::Rows(sort.top_k_unstable(&chunks, k as usize, &self.sort_options))
            } else {
                let needs_rows = self.row_numbers.is_some();
                let mut can_forget_rows = false;
                // It takes longer to divide all rows than to read a few.
                if range.len() > height / 4 {
                    can_forget_rows = sort.divide(&mut chunks, &self.output, needs_rows);
                }
                if is_stable {
                    let is_key = |name: &PlSmallStr| self.keys.iter().any(|key| key.name == *name);
                    let output_keys = self.output.iter().filter(|name| is_key(name));
                    sort.output_keys = output_keys.cloned().collect();
                } else {
                    sort.sort_all_unstable(&chunks);
                }
                if can_forget_rows {
                    sort.buckets.forget_rows();
                }
                RowOrder::Buckets(sort)
            }
        };
        let size = chunks.size();
        let sorted = SortedChunks::new(Some(chunks), height, order, range, morsel_size);
        if polars_core::config::verbose() {
            eprintln!(
                "sort: ordered the keys of {} rows in {:.3}s, holding {} bytes",
                sorted.height,
                start.elapsed().as_secs_f64(),
                size,
            );
        }
        sorted
    }
}

impl Keys {
    fn ranges(&self) -> Vec<(&PartRange, &SortKey)> {
        let ranges = self.ranges.iter();
        ranges
            .map(|(range, key)| (range, &self.keys[*key]))
            .collect()
    }

    /// The key columns of some rows.
    fn read(&self, num_rows: usize, column: impl Fn(&PlSmallStr) -> Column) -> DataFrame {
        let mut names: Vec<_> = self.keys.iter().map(|key| &key.name).collect();
        names.sort_unstable();
        names.dedup();
        let columns = names.into_iter().map(column);
        // SAFETY: the columns have different names and a value for every row.
        unsafe { DataFrame::new_unchecked(num_rows, columns.collect()) }
    }

    fn parts(&self, columns: &DataFrame) -> Vec<KeyPart> {
        key_parts(|name| columns.column(name).unwrap().clone(), &self.keys).0
    }

    /// Divides the rows into about so many buckets of similar sizes.
    fn splitter(&self, chunks: &CompressedChunks, num_buckets: usize) -> Splitter {
        let height = chunks.height();
        // One row from each of so many parts of the input, not always from the same place there.
        let num_samples = (num_buckets * SAMPLES_PER_BUCKET).clamp(1, height);
        let sample: Vec<_> = (0..num_samples)
            .map(|i| {
                let part = i * height / num_samples..(i + 1) * height / num_samples;
                let noise = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
                (part.start + noise as usize % part.len()) as IdxSize
            })
            .collect();
        let found = chunks.find_ascending(&sample);
        let sample = self.read(num_samples, |name| chunks.take_ascending(&found, name));
        let sample = self.parts(&sample);
        Splitter::new(&self.ranges(), &sample, num_samples, num_buckets)
    }
}

impl BucketSort {
    fn new(keys: Keys, chunks: &CompressedChunks, num_buckets: usize) -> Self {
        let splitter = keys.splitter(chunks, num_buckets);
        let blocks = Blocks {
            keys: &keys.keys,
            chunks,
        };
        let buckets = Buckets::new(&blocks, &splitter);
        let mut shared = Vec::new();
        shared.resize_with(buckets.len(), Default::default);
        Self {
            keys,
            buckets,
            parts: Vec::new(),
            buckets_per_part: 1,
            divided: PlHashSet::new(),
            sorted: None,
            output_keys: Vec::new(),
            shared,
        }
    }

    /// Divides the blocks into parts with the same buckets, in those of the keys and the output
    /// columns where this does not take much more memory. Returns whether these are all of them, so
    /// that the numbers of the rows are not needed to read them.
    fn divide(
        &mut self,
        chunks: &mut CompressedChunks,
        output: &[PlSmallStr],
        needs_rows: bool,
    ) -> bool {
        /// With fewer buckets, each has many rows that are close to each other.
        const MIN_BUCKETS: usize = 8;
        const MAX_PARTS: usize = 16;
        /// About how many rows a part of a block needs to take no more memory than with others.
        const MIN_ROWS: usize = 4096;
        const NUM_SAMPLES: usize = 3;

        if self.buckets.len() < MIN_BUCKETS {
            return false;
        }
        let num_chunks = chunks.chunks().len();
        let num_parts = (chunks.height() / num_chunks / MIN_ROWS).clamp(1, MAX_PARTS);
        let buckets_per_part = self.buckets.len().div_ceil(num_parts);
        let keys = self.keys.keys.iter().map(|key| &key.name);
        let mut columns: Vec<_> = (output.iter().chain(keys))
            .filter_map(|name| chunks.position(name))
            .collect();
        columns.sort_unstable();
        columns.dedup();

        // The sizes of each column in some of the blocks, before and after.
        let mut samples: Vec<_> = (0..NUM_SAMPLES)
            .map(|i| i * (num_chunks - 1) / (NUM_SAMPLES - 1))
            .collect();
        samples.dedup();
        let orders = samples
            .iter()
            .map(|i| self.buckets.order(*i, buckets_per_part));
        let orders: Vec<_> = orders.collect();
        let sizes = |column: &usize| {
            let (mut before, mut after) = (0, 0);
            for (i, (rows, ends)) in samples.iter().zip(&orders) {
                let chunk = &chunks.chunks()[*i];
                if !chunk.can_split(*column) {
                    return None;
                }
                before += chunk.size_of_column(*column);
                let parts = chunk.split(&[*column], Split::new(rows, ends));
                after += parts.iter().map(|part| part.size()).sum::<usize>();
            }
            Some((before, after))
        };
        let sizes: Vec<_> = columns.par_iter().map(sizes).collect();
        let size_of_rows = samples.iter().map(|i| self.buckets.size_of_rows(*i)).sum();
        let growth: Option<Vec<_>> = (sizes.iter())
            .map(|sizes| sizes.map(|(before, after)| after.saturating_sub(before)))
            .collect();
        let is_all = !needs_rows && growth.is_some_and(|g| g.iter().sum::<usize>() <= size_of_rows);
        let mut others: Vec<usize> = Vec::new();
        if !is_all {
            // A bit for each row does not count.
            let num_rows: usize = samples.iter().map(|i| chunks.chunks()[*i].height()).sum();
            let limit = |before: usize| before + before / 4 + num_rows / 8;
            let is_small = |(before, after)| after <= limit(before);
            let mut is_small = sizes.iter().map(|sizes| sizes.is_some_and(is_small));
            (columns, others) = (columns.into_iter()).partition(|_| is_small.next().unwrap());
            if columns.is_empty() {
                return false;
            }
        }

        self.divided = columns.iter().map(|i| chunks.name(*i).clone()).collect();
        self.buckets_per_part = buckets_per_part;
        let divided: Vec<_> = (chunks.chunks_mut().par_iter_mut().enumerate())
            .map(|(i, chunk)| {
                let (rows, ends) = self.buckets.order(i, buckets_per_part);
                let parts = chunk.split(&columns, Split::new(&rows, &ends));
                // Frees the memory of the others.
                chunk.select(&others);
                parts
            })
            .collect();
        let num_parts = self.buckets.len().div_ceil(buckets_per_part);
        let mut parts: Vec<_> = (0..num_parts)
            .map(|_| Vec::with_capacity(num_chunks))
            .collect();
        for frames in divided {
            for (part, frame) in parts.iter_mut().zip(frames) {
                part.push(frame);
            }
        }
        let parts = parts.into_iter().map(|chunks| Part {
            chunks: Mutex::new(Some(Arc::new(CompressedChunks::new(chunks)))),
            morsels_left: AtomicUsize::new(0),
        });
        self.parts = parts.collect();
        is_all
    }

    fn part(&self, bucket: usize) -> Option<&Part> {
        self.parts.get(bucket / self.buckets_per_part)
    }

    fn reader<'a>(
        &'a self,
        chunks: &'a CompressedChunks,
        bucket: usize,
        selected: Selected,
    ) -> BucketReader<'a> {
        BucketReader {
            sort: self,
            bucket,
            selected,
            chunks,
            rows: OnceCell::new(),
            part: self
                .part(bucket)
                .and_then(|part| part.chunks.lock().clone()),
            places: OnceCell::new(),
        }
    }

    /// The key columns of a bucket.
    fn read_keys(&self, chunks: &CompressedChunks, bucket: usize) -> DataFrame {
        let height = self.buckets.height(bucket);
        let reader = self.reader(chunks, bucket, Selected::Range(0..height));
        self.keys.read(height, |name| reader.column(name))
    }

    /// The positions of the rows of a bucket in the order of their keys.
    fn sorted_positions(&self, chunks: &CompressedChunks, bucket: usize) -> SortedRows {
        let parts = self.keys.parts(&self.read_keys(chunks, bucket));
        let height = self.buckets.height(bucket);
        sort_rows(&parts, height, &self.keys.ranges(), true)
    }

    /// The same as numbers of rows in the input.
    fn sorted_rows(&self, chunks: &CompressedChunks, bucket: usize) -> SortedRows {
        let rows = self.buckets.rows(bucket, 0..self.buckets.height(bucket));
        let mut sorted = self.sorted_positions(chunks, bucket);
        for row in &mut sorted.rows {
            *row = rows[*row as usize];
        }
        sorted
    }

    /// Sorts the rows of a bucket. Runs in the thread pool of Rayon.
    fn sort(&self, chunks: &CompressedChunks, bucket: usize) -> SortedBucket {
        let keys = self.read_keys(chunks, bucket);
        let parts = self.keys.parts(&keys);
        let order = sort_rows(&parts, keys.height(), &self.keys.ranges(), false).rows;
        let output_keys = self.output_keys.iter().map(|name| {
            let key = keys.column(name).unwrap();
            // SAFETY: these are positions in the bucket.
            unsafe { key.take_slice_unchecked(&order) }
        });
        let keys = output_keys.collect();
        SortedBucket { order, keys }
    }

    /// The rows of a bucket for one of the morsels that read it.
    fn sorted_bucket(&self, chunks: &CompressedChunks, bucket: usize) -> Arc<SortedBucket> {
        let shared = &self.shared[bucket];
        let mut sorted = shared.sorted.lock();
        let result =
            sorted.get_or_insert_with(|| Arc::new(RAYON.install(|| self.sort(chunks, bucket))));
        let result = result.clone();
        if shared.morsels_left.fetch_sub(1, Ordering::Relaxed) == 1 {
            *sorted = None;
        }
        result
    }

    /// The first `k` rows. Of those with equal keys, the ones that the in-memory engine picks.
    fn top_k_unstable(
        &self,
        chunks: &CompressedChunks,
        k: usize,
        options: &SortMultipleOptions,
    ) -> Vec<IdxSize> {
        // It does not matter how the engine picks them if there are no equal keys up to the first
        // row that is not returned.
        let mut rows = Vec::new();
        for bucket in 0..self.buckets.len() {
            if rows.len() > k {
                break;
            }
            let SortedRows { rows: more, is_tie } = self.sorted_rows(chunks, bucket);
            if is_tie[..is_tie.len().min(k + 1 - rows.len())].contains(&true) {
                return self.top_k_with_ties(chunks, k, options);
            }
            rows.extend(more);
        }
        rows.truncate(k);
        rows
    }

    /// As in `sort_all_unstable`, this sorts numbers that compare like the keys, in items like
    /// those of the in-memory engine.
    fn top_k_with_ties(
        &self,
        chunks: &CompressedChunks,
        k: usize,
        options: &SortMultipleOptions,
    ) -> Vec<IdxSize> {
        let items = self.group_rows(chunks);
        let groups = items.into_iter().map(|item| item >> 32);
        arg_bottom_k_of_groups(groups, k, options.multithreaded)
    }

    /// Sorts all rows. Those with equal keys are put in the order in which Rayon's unstable sort
    /// leaves them. That order only depends on the results of the comparisons, so it is enough to
    /// sort numbers that compare like the keys.
    fn sort_all_unstable(&mut self, chunks: &CompressedChunks) {
        let heights = self.heights();
        // Nothing else has to be done if all keys are different. Else this is soon found out.
        let is_tied = |bucket: usize| self.buckets.is_constant(bucket) && heights[bucket] > 1;
        if !(0..heights.len()).any(is_tied) {
            let sort = |bucket: usize| {
                let sorted = self.sorted_positions(chunks, bucket);
                (!sorted.is_tie.contains(&true)).then(|| Positions::new(sorted.rows.into_iter()))
            };
            self.sorted = (0..heights.len()).into_par_iter().map(sort).collect();
            if self.sorted.is_some() {
                return;
            }
        }
        let mut items = self.group_rows(chunks);
        items.par_sort_unstable_by_key(|item| item >> 32);
        let items = lower_bits(items);
        // SAFETY: there is one for every row.
        let items = unsafe { std::slice::from_raw_parts(items.as_ptr().cast(), chunks.height()) };
        let mut rest: &[u32] = items;
        let parts: Vec<_> = (heights.iter())
            .map(|height| {
                let part;
                (part, rest) = rest.split_at(*height);
                part
            })
            .collect();
        let pack = |part: &[u32]| Positions::new(part.iter().map(|i| *i as IdxSize));
        self.sorted = Some(parts.into_par_iter().map(pack).collect());
    }

    fn heights(&self) -> Vec<usize> {
        let buckets = 0..self.buckets.len();
        buckets.map(|bucket| self.buckets.height(bucket)).collect()
    }

    /// For every row, the position of the first row with the same keys, which identifies them, above
    /// the position of the row in its bucket.
    fn group_rows(&self, chunks: &CompressedChunks) -> Vec<u64> {
        let heights = self.heights();
        let mut items = vec![0u64; chunks.height()];
        let target = unsafe { SyncPtr::new(items.as_mut_ptr()) };
        let write = |group: usize, row: IdxSize, position: usize| {
            let item = ((group as u64) << 32) | position as u64;
            // SAFETY: every row is in one bucket.
            unsafe { target.get().add(row as usize).write(item) };
        };
        let mut start = 0;
        let starts: Vec<_> = heights
            .iter()
            .map(|height| {
                start += height;
                start - height
            })
            .collect();
        starts.par_iter().enumerate().for_each(|(bucket, start)| {
            if self.buckets.is_constant(bucket) {
                for i in (0..heights[bucket]).step_by(ROWS_PER_STEP) {
                    let range = i..heights[bucket].min(i + ROWS_PER_STEP);
                    let rows = self.buckets.rows(bucket, range);
                    (rows.into_iter().zip(i..)).for_each(|(row, i)| write(*start, row, i));
                }
                return;
            }
            let mut group = *start;
            let rows = self.buckets.rows(bucket, 0..heights[bucket]);
            let sorted = self.sorted_positions(chunks, bucket);
            for (i, (position, is_tie)) in sorted.rows.into_iter().zip(sorted.is_tie).enumerate() {
                if !is_tie {
                    group = start + i;
                }
                write(group, rows[position as usize], position as usize);
            }
        });
        items
    }
}

impl SortedChunks {
    /// The rows of the output are a range of the sorted rows.
    fn new(
        chunks: Option<CompressedChunks>,
        height: usize,
        mut order: RowOrder,
        range: Range<usize>,
        morsel_size: usize,
    ) -> Self {
        let mut morsels = Vec::new();
        let mut split = |bucket: usize, range: Range<usize>| {
            // Buckets differ a bit in size.
            let num_morsels = ((range.len() + morsel_size / 2) / morsel_size).max(1);
            let start = |i: usize| range.start + i * range.len() / num_morsels;
            morsels.extend((0..num_morsels).map(|i| MorselRows {
                bucket,
                range: start(i)..start(i + 1),
            }));
            num_morsels
        };
        match &mut order {
            _ if range.is_empty() => {},
            RowOrder::Rows(_) | RowOrder::Values(_) => _ = split(0, range),
            RowOrder::Buckets(sort) => {
                let mut start = 0;
                for (bucket, shared) in sort.shared.iter_mut().enumerate() {
                    let end = start + sort.buckets.height(bucket);
                    let (first, last) = (start.max(range.start), end.min(range.end));
                    if first < last {
                        let num_morsels = split(bucket, first - start..last - start);
                        *shared.morsels_left.get_mut() = num_morsels;
                        if let Some(part) = sort.parts.get_mut(bucket / sort.buckets_per_part) {
                            *part.morsels_left.get_mut() += num_morsels;
                        }
                    }
                    start = end;
                }
                for part in &mut sort.parts {
                    if *part.morsels_left.get_mut() == 0 {
                        *part.chunks.get_mut() = None;
                    }
                }
            },
        }
        Self {
            chunks,
            height,
            order,
            morsels,
            seq: AtomicU64::new(0),
        }
    }

    /// Whether every morsel was sent.
    fn is_finished(&self) -> bool {
        self.seq.load(Ordering::Relaxed) >= self.morsels.len() as u64
    }

    /// The rows of a morsel, or `None` after the last one. `first_key` is flagged as sorted.
    fn morsel(
        &self,
        seq: u64,
        columns: &[PlSmallStr],
        row_numbers: Option<&PlSmallStr>,
        first_key: Option<&SortKey>,
    ) -> Option<DataFrame> {
        let MorselRows { bucket, range } = self.morsels.get(seq as usize)?;
        let chunks = self.chunks.as_ref();
        let mut df = match &self.order {
            RowOrder::Values(values) => values.rows(range.clone()).into_frame(),
            RowOrder::Rows(rows) => {
                let rows = &rows[range.clone()];
                let stored = columns.iter().filter(|name| Some(*name) != row_numbers);
                let stored: Vec<_> = stored.cloned().collect();
                let mut stored = match stored.is_empty() {
                    true => Vec::new(),
                    false => chunks.unwrap().take(rows, &stored).into_columns(),
                }
                .into_iter();
                let columns = columns.iter().map(|name| match Some(name) == row_numbers {
                    true => IdxCa::from_vec(name.clone(), rows.to_vec()).into_column(),
                    false => stored.next().unwrap(),
                });
                // SAFETY: all columns have this height, and the names are those of the output.
                unsafe { DataFrame::new_unchecked(rows.len(), columns.collect()) }
            },
            RowOrder::Buckets(sort) => sort.morsel(
                chunks.unwrap(),
                *bucket,
                range.clone(),
                columns,
                row_numbers,
            ),
        };
        flag_as_sorted(&mut df, first_key);
        Some(df)
    }
}

impl BucketSort {
    /// Some of the sorted rows of a bucket.
    fn morsel(
        &self,
        chunks: &CompressedChunks,
        bucket: usize,
        range: Range<usize>,
        columns: &[PlSmallStr],
        row_numbers: Option<&PlSmallStr>,
    ) -> DataFrame {
        let height = self.buckets.height(bucket);
        let sorted;
        let mut keys = &[][..];
        // The rows are read in the order of the bucket, which is faster, and then sorted.
        let (selected, order) = if let Some(sorted) = &self.sorted {
            let (selected, order) = Selected::new(sorted[bucket].get(range.clone()).into(), height);
            (selected, Some(order))
        } else if self.buckets.is_constant(bucket) {
            (Selected::Range(range.clone()), None)
        } else {
            sorted = self.sorted_bucket(chunks, bucket);
            keys = &sorted.keys;
            let (selected, order) = Selected::new(sorted.order[range.clone()].into(), height);
            (selected, Some(order))
        };
        let reader = self.reader(chunks, bucket, selected);
        let columns = columns.iter().map(|name| {
            if let Some(key) = keys.iter().find(|key| key.name() == name) {
                return key.slice(range.clone());
            }
            let column = match Some(name) == row_numbers {
                true => IdxCa::from_vec(name.clone(), reader.row_numbers()).into_column(),
                false => reader.column(name),
            };
            match &order {
                // SAFETY: these are positions in the rows.
                Some(order) => unsafe { column.take_slice_unchecked(order) },
                None => column,
            }
        });
        let columns = columns.collect();
        drop(reader);
        if let Some(part) = self.part(bucket)
            && part.morsels_left.fetch_sub(1, Ordering::AcqRel) == 1
        {
            *part.chunks.lock() = None;
        }
        // SAFETY: all columns have this height, and the names are those of the output.
        unsafe { DataFrame::new_unchecked(range.len(), columns) }
    }

    /// Whether memory becomes free before the last morsel.
    fn is_draining(&self) -> bool {
        self.parts.len() > 1
    }
}

/// Flags the first key as sorted, if it is in the output.
fn flag_as_sorted(df: &mut DataFrame, first_key: Option<&SortKey>) {
    let Some(key) = first_key else {
        return;
    };
    let sorted = if key.descending {
        IsSorted::Descending
    } else {
        IsSorted::Ascending
    };
    df.apply(&key.name, |column| {
        let mut column = column.clone();
        column.set_sorted_flag(sorted);
        column
    })
    .unwrap();
}

impl ComputeNode for SortNode {
    fn name(&self) -> &str {
        "sort"
    }

    fn update_state(
        &mut self,
        recv: &mut [PortState],
        send: &mut [PortState],
        state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        assert!(recv.len() == 1 && send.len() == 1);

        // State transitions.
        match &mut self.state {
            // If the output doesn't want any more data, transition to being done.
            _ if send[0] == PortState::Done => self.state = SortState::Done,
            // The input is done, sort what we buffered.
            SortState::Buffer(buffer) if recv[0] == PortState::Done => {
                let buffer = core::mem::take(buffer);
                self.state = self.finish_buffer(buffer, state.num_pipelines)?;
            },
            // Defer to source node implementation.
            SortState::Source(src) => {
                src.update_state(&mut [], send, state)?;
                if send[0] == PortState::Done {
                    self.state = SortState::Done;
                }
            },
            SortState::Sorted(sorted) if sorted.is_finished() => self.state = SortState::Done,
            // Nothing to change.
            SortState::Done | SortState::Buffer(_) | SortState::Sorted(_) => {},
        }

        // Communicate our state.
        match &mut self.state {
            SortState::Buffer(_) => {
                recv[0] = PortState::Ready;
                send[0] = PortState::Blocked;
            },
            SortState::Source(_) | SortState::Sorted(_) => {
                recv[0] = PortState::Done;
                send[0] = PortState::Ready;
            },
            SortState::Done => {
                recv[0] = PortState::Done;
                send[0] = PortState::Done;
            },
        }
        Ok(())
    }

    fn memory_usage(&self) -> NodeMemoryUsage {
        match &self.state {
            SortState::Buffer(_) => NodeMemoryUsage::Accumulating,
            SortState::Sorted(sorted) => match &sorted.order {
                RowOrder::Buckets(sort) if sort.is_draining() => NodeMemoryUsage::Draining,
                _ => NodeMemoryUsage::HoldingUntilDone,
            },
            SortState::Source(src) => src.memory_usage(),
            SortState::Done => NodeMemoryUsage::Bounded,
        }
    }

    fn spawn<'env, 's>(
        &'env mut self,
        scope: &'s TaskScope<'s, 'env>,
        recv_ports: &mut [Option<RecvPort<'_>>],
        send_ports: &mut [Option<SendPort<'_>>],
        state: &'s StreamingExecutionState,
        join_handles: &mut Vec<JoinHandle<PolarsResult<()>>>,
    ) {
        assert!(recv_ports.len() == 1 && send_ports.len() == 1);
        let Self {
            state: sort_state,
            keys,
            output,
            row_numbers,
            tuning,
            ..
        } = self;

        match sort_state {
            SortState::Buffer(buffer) => {
                assert!(send_ports[0].is_none());
                let recv = recv_ports[0].take().unwrap();
                buffer.spawn_receivers(scope, recv, keys, tuning, join_handles);
            },
            SortState::Source(source) => {
                assert!(recv_ports[0].is_none());
                source.spawn(scope, &mut [], send_ports, state, join_handles);
            },
            SortState::Sorted(sorted) => {
                assert!(recv_ports[0].is_none());
                let senders = send_ports[0].take().unwrap().parallel();
                let (sorted, output, row_numbers) = (&*sorted, &*output, row_numbers.as_ref());
                let first_key = output.contains(&keys[0].name).then_some(&keys[0]);
                // A morsel uses all threads, so that some take much longer than others.
                let limit = 3 * senders.len();
                spawn_in_memory_senders(
                    scope,
                    senders,
                    &sorted.seq,
                    MorselSeq::new(0),
                    limit,
                    move |seq| {
                        let morsel = sorted.morsel(seq, output, row_numbers, first_key);
                        std::future::ready(Ok(morsel))
                    },
                    join_handles,
                );
            },
            SortState::Done => unreachable!(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_selected_rows() {
        let order: Vec<IdxSize> = (0..1000).map(|i| i * 77 % 1000).collect();
        for range in [0..1000, 0..1, 999..1000, 0..500, 123..877, 5..5] {
            let (selected, positions) = Selected::new(order[range.clone()].into(), order.len());
            let rows = match selected {
                Selected::Range(rows) => rows.map(|row| row as IdxSize).collect(),
                Selected::Positions(rows) => rows,
            };
            assert!(rows.is_sorted());
            assert_eq!(rows.len(), range.len());
            assert!(
                positions
                    .iter()
                    .map(|i| &rows[*i as usize])
                    .eq(&order[range])
            );
        }
    }

    #[test]
    fn test_positions() {
        for len in [0, 1, 7, 100_000] {
            let items: Vec<u64> = (0..len).map(|i| i << 32 | i * 7 % len).collect();
            let expected: Vec<_> = items.iter().map(|item| *item as u32).collect();
            let words = lower_bits(items);
            let halves =
                unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u32>(), len as usize) };
            assert_eq!(halves, expected);
            let positions: Vec<_> = expected.iter().map(|i| *i as IdxSize).collect();
            let packed = Positions::new(positions.iter().copied());
            for range in [0..len as usize, len as usize / 3..len as usize / 2] {
                assert_eq!(packed.get(range.clone()), positions[range]);
            }
        }
    }
}
