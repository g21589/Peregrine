//! A sort that keeps its data in memory in a compressed form.
//!
//! 1. The input is compressed as it arrives.
//! 2. The keys are packed into one integer per row, which are sorted. This gives the row of the
//!    input for every row of the output.
//! 3. The output is read from the compressed input.
//!
//! Rows with equal keys are returned in the same order as by the in-memory engine.

mod keys;
mod tuning;

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;
use polars_arrow::array::builder::ShareStrategy;
use polars_async::executor::{JoinHandle, TaskPriority, TaskScope};
use polars_core::chunked_array::ops::sort::is_arg_sort_stable;
use polars_core::chunked_array::ops::sort::options::SortMultipleOptions;
use polars_core::frame::DataFrame;
use polars_core::prelude::{Column, Series};
use polars_core::runtime::RAYON;
use polars_core::schema::Schema;
use polars_core::series::IsSorted;
use polars_core::series::builder::SeriesBuilder;
use polars_core::utils::accumulate_dataframes_vertical_unchecked;
use polars_error::PolarsResult;
use polars_ooc::{CompressedChunks, CompressedFrame};
use polars_utils::IdxSize;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::slice_enum::Slice;
use rayon::prelude::*;

pub use self::keys::is_sortable;
use self::keys::{KeyBlocks, KeyPart, PartRange, SortKey, TieOrder, sort_rows};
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

    fn compress(self) -> CompressedFrame {
        match self {
            Self::Raw(df) => CompressedFrame::new_indexable(&df),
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
}

#[derive(Default)]
struct Buffer {
    blocks: Mutex<Vec<Block>>,
    /// The size of the input before compression.
    bytes: AtomicU64,
}

/// The input and the order to return it in.
struct SortedChunks {
    chunks: CompressedChunks,
    /// The rows of the output, by their number in the input.
    rows: Vec<IdxSize>,
    morsel_size: usize,
    /// The next morsel to send.
    seq: AtomicU64,
}

enum SortState {
    Buffer(Buffer),
    /// The rows of a small input, sorted by the in-memory engine.
    Source(InMemorySourceNode),
    Sorted(SortedChunks),
    Done,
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
    tuning: SortTuning,
}

struct Blocks<'a> {
    keys: &'a [SortKey],
    blocks: &'a [BlockData],
}

impl KeyBlocks for Blocks<'_> {
    fn heights(&self) -> Vec<usize> {
        self.blocks.iter().map(BlockData::height).collect()
    }

    fn parts(&self, block: usize) -> Vec<KeyPart> {
        key_parts(&self.blocks[block], self.keys).0
    }
}

/// The parts of all keys, and the index of the key that each belongs to.
fn key_parts(block: &BlockData, keys: &[SortKey]) -> (Vec<KeyPart>, Vec<usize>) {
    let mut parts = Vec::with_capacity(keys.len());
    let mut key_of_part = Vec::with_capacity(keys.len());
    for (i, key) in keys.iter().enumerate() {
        KeyPart::from_column(&block.column(&key.name), &mut parts);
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
    ) -> Self {
        assert_eq!(sort_options.descending.len(), keys.len());
        assert_eq!(sort_options.nulls_last.len(), keys.len());
        let limit = sort_options.limit.take();
        let output = projection.unwrap_or_else(|| input_schema.iter_names_cloned().collect());
        let keys = keys
            .into_iter()
            .zip(&sort_options.descending)
            .zip(&sort_options.nulls_last)
            .map(|((name, descending), nulls_last)| SortKey {
                name,
                descending: *descending,
                nulls_last: *nulls_last,
            })
            .collect();
        Self {
            state: SortState::Buffer(Buffer::default()),
            keys,
            input_schema,
            output,
            slice,
            sort_options,
            limit,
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
        let mut blocks = buffer.blocks.into_inner();
        blocks.sort_by_key(|block| block.seq);
        let total_bytes = buffer.bytes.into_inner();
        if total_bytes > self.tuning.compress_threshold_bytes && !blocks.is_empty() {
            let sorted = RAYON.install(|| self.sort_blocks(blocks, num_pipelines));
            return Ok(SortState::Sorted(sorted));
        }

        let df = if blocks.is_empty() {
            DataFrame::empty_with_schema(&self.input_schema)
        } else {
            accumulate_dataframes_vertical_unchecked(blocks.into_iter().map(|b| match b.data {
                BlockData::Raw(df) => df,
                BlockData::Compressed(df) => df.decompress(),
            }))
        };
        Ok(SortState::Source(InMemorySourceNode::new(
            Arc::new(self.sort_in_memory(df)?),
            MorselSeq::new(0),
        )))
    }

    fn sort_in_memory(&self, mut df: DataFrame) -> PolarsResult<DataFrame> {
        let range = self.output_range(df.height());
        let by_columns = df.select_to_vec(self.keys.iter().map(|key| key.name.clone()))?;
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

    /// The number in the input of every row of the output.
    fn sorted_rows(&self, blocks: &[BlockData], key_ranges: &[PartRange]) -> Vec<IdxSize> {
        let (_, key_of_part) = key_parts(&blocks[0], &self.keys);
        let mut has_nulls = vec![false; self.keys.len()];
        for (range, key) in key_ranges.iter().zip(&key_of_part) {
            has_nulls[*key] |= range.has_nulls();
        }
        let key_dtypes: Vec<_> = self
            .keys
            .iter()
            .map(|key| self.input_schema.get(&key.name).unwrap().clone())
            .collect();
        let tie_order = if is_arg_sort_stable(&key_dtypes, &has_nulls, &self.sort_options) {
            TieOrder::Stable
        } else {
            TieOrder::RayonUnstable
        };
        let ranges: Vec<_> = key_ranges
            .iter()
            .zip(key_of_part)
            .map(|(range, key)| (range, &self.keys[key]))
            .collect();
        let blocks = Blocks {
            keys: &self.keys,
            blocks,
        };
        sort_rows(&blocks, &ranges, tie_order)
    }

    /// If the only key is flagged as sorted the other way, the in-memory engine reverses its
    /// values, and with them the order of rows with equal keys. Returns the rows in this order.
    fn reversed_rows(&self, blocks: &[Block]) -> Option<Vec<IdxSize>> {
        let [key] = self.keys.as_slice() else {
            return None;
        };
        if self.sort_options.maintain_order {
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
        let mut key_ranges = blocks[0].key_ranges.clone();
        for block in &blocks[1..] {
            for (range, other) in key_ranges.iter_mut().zip(&block.key_ranges) {
                range.extend(other.clone());
            }
        }
        let blocks: Vec<_> = blocks.into_iter().map(|block| block.data).collect();

        let start = std::time::Instant::now();
        let mut rows = reversed_rows.unwrap_or_else(|| self.sorted_rows(&blocks, &key_ranges));
        let sort_seconds = start.elapsed().as_secs_f64();

        let range = self.output_range(rows.len());
        rows.truncate(range.end);
        rows.drain(..range.start);
        // The first blocks are not compressed.
        let chunks = blocks.into_par_iter().map(BlockData::compress).collect();
        let chunks = CompressedChunks::new(chunks);
        if polars_core::config::verbose() {
            eprintln!(
                "sort: sorted the keys of {} rows in {sort_seconds:.3}s, holding {} bytes in {} \
                 compressed blocks",
                chunks.height(),
                chunks.size(),
                chunks.chunks().len(),
            );
        }
        SortedChunks {
            morsel_size: in_memory_morsel_size(rows.len(), num_pipelines),
            chunks,
            rows,
            seq: AtomicU64::new(0),
        }
    }
}

impl SortedChunks {
    /// Whether every morsel was sent.
    fn is_finished(&self) -> bool {
        self.seq.load(Ordering::Relaxed) * self.morsel_size as u64 >= self.rows.len() as u64
    }

    /// The rows of a morsel, or `None` after the last one. `first_key` is flagged as sorted.
    fn morsel(
        &self,
        seq: u64,
        columns: &[PlSmallStr],
        first_key: Option<&SortKey>,
    ) -> Option<DataFrame> {
        let rows = self.rows.chunks(self.morsel_size).nth(seq as usize)?;
        let mut df = self.chunks.take(rows, columns);
        if let Some(key) = first_key {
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
        Some(df)
    }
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
            SortState::Sorted(_) => NodeMemoryUsage::HoldingUntilDone,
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
            tuning,
            ..
        } = self;

        match sort_state {
            SortState::Buffer(buffer) => {
                assert!(send_ports[0].is_none());
                let (keys, buffer) = (&*keys, &*buffer);
                let threshold = tuning.compress_threshold_bytes;
                for mut recv in recv_ports[0].take().unwrap().parallel() {
                    join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                        let mut blocks = Vec::new();
                        while let Ok(mut morsel) = recv.recv().await {
                            morsel.take_consume_token();
                            let seq = morsel.seq();
                            let df = morsel.into_df().await;
                            if df.height() == 0 {
                                continue;
                            }
                            let size = df.estimated_size(false) as u64;
                            let total = buffer.bytes.fetch_add(size, Ordering::Relaxed) + size;
                            let data = BlockData::Raw(df);
                            let (parts, _) = key_parts(&data, keys);
                            let key_ranges = parts.iter().map(PartRange::of).collect();
                            let (key_ends, key_nulls) = ends_and_nulls(&data.column(&keys[0].name));
                            let data = match data {
                                BlockData::Raw(df) if total > threshold => {
                                    BlockData::Compressed(CompressedFrame::new_indexable(&df))
                                },
                                data => data,
                            };
                            blocks.push(Block {
                                seq,
                                data,
                                key_ranges,
                                key_ends,
                                key_nulls,
                            });
                        }
                        buffer.blocks.lock().append(&mut blocks);
                        Ok(())
                    }));
                }
            },
            SortState::Source(source) => {
                assert!(recv_ports[0].is_none());
                source.spawn(scope, &mut [], send_ports, state, join_handles);
            },
            SortState::Sorted(sorted) => {
                assert!(recv_ports[0].is_none());
                let senders = send_ports[0].take().unwrap().parallel();
                let (sorted, output) = (&*sorted, &*output);
                let first_key = output.contains(&keys[0].name).then_some(&keys[0]);
                spawn_in_memory_senders(
                    scope,
                    senders,
                    &sorted.seq,
                    MorselSeq::new(0),
                    move |seq| std::future::ready(Ok(sorted.morsel(seq, output, first_key))),
                    join_handles,
                );
            },
            SortState::Done => unreachable!(),
        }
    }
}
