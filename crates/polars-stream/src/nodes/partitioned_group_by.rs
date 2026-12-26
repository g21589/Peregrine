//! Group-bys with aggregations that need all rows of a group at once, such as a median.
//!
//! 1. The rows are partitioned by key as they arrive, and kept compressed. If only the first or
//!    last rows of each group are needed, most others are dropped before, see
//!    [`super::rows_per_group`].
//! 2. The in-memory engine aggregates one partition per pipeline at a time.
//!
//! The rows of a group keep their order. The groups are returned in any order. A small input is
//! aggregated at once.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;
use polars_arrow::array::builder::ShareStrategy;
use polars_async::executor::{JoinHandle, TaskPriority, TaskScope};
use polars_core::frame::DataFrame;
use polars_core::frame::builder::DataFrameBuilder;
use polars_core::prelude::{Column, PlRandomState};
use polars_core::runtime::RAYON;
use polars_core::schema::SchemaRef;
use polars_core::series::builder::SeriesBuilder;
use polars_core::series::{IsSorted, Series};
use polars_core::utils::accumulate_dataframes_vertical_unchecked;
use polars_error::PolarsResult;
use polars_expr::hash_keys::{HashKeys, KeyEncoder};
use polars_expr::prelude::{ExecutionState, PhysicalExpr};
use polars_mem_engine::group_by_helper;
use polars_ooc::{CompressedFrame, memory_manager};
use polars_plan::plans::options::InMemoryAggregation;
use polars_utils::hashing::HashPartitioner;
use polars_utils::pl_str::PlSmallStr;
use rayon::prelude::*;

use super::in_memory_source::{InMemorySourceNode, spawn_in_memory_senders};
use super::rows_per_group::{RowSelector, RowsPerGroup};
use super::{ComputeNode, NodeMemoryUsage};
use crate::execute::StreamingExecutionState;
use crate::graph::PortState;
use crate::hash_shuffle::split::{NullRows, split};
use crate::morsel::MorselSeq;
use crate::pipe::{RecvPort, SendPort};

/// The size of the input from which on it is partitioned.
const DEFAULT_MIN_BYTES: u64 = 32 << 20;

/// The partitions buffer about this much together before they compress their rows.
const BUFFER_BYTES: usize = 64 << 20;

/// The rows that are moved to the partitions at once.
const BLOCK_BYTES: usize = 1 << 20;
const MIN_BLOCK_ROWS: usize = 4096;

const MIN_PARTITIONS: usize = 64;
const PARTITIONS_PER_PIPELINE: usize = 8;

struct Params {
    /// The names of the keys in the input and in the output.
    keys: Vec<(PlSmallStr, PlSmallStr)>,
    aggs: Vec<Arc<dyn PhysicalExpr>>,
    in_memory: Option<InMemoryAggregation>,
    input_schema: SchemaRef,
    output_schema: SchemaRef,
    key_encoder: KeyEncoder,
    random_state: PlRandomState,
    partitioner: HashPartitioner,
    min_bytes: u64,
    /// Set if the aggregations read no other rows.
    rows_per_group: Option<RowsPerGroup>,
}

/// Rows of one partition from several morsels.
struct Frame {
    rows: FrameRows,
    /// The size before compression.
    bytes: usize,
    /// The morsels that the rows come from, with the number of rows from each.
    morsels: Vec<(MorselSeq, usize)>,
}

enum FrameRows {
    /// The rows are being compressed.
    Pending,
    Plain(DataFrame),
    Compressed(CompressedFrame),
}

#[derive(Default)]
struct Partition {
    builder: Option<DataFrameBuilder>,
    /// The estimated size of the rows in `builder`.
    builder_bytes: usize,
    /// The morsels of the rows in `builder`.
    morsels: Vec<(MorselSeq, usize)>,
    /// In the order in which their rows arrived.
    frames: Vec<Frame>,
}

impl Partition {
    /// Moves the buffered rows to a new frame.
    fn freeze(&mut self) -> Option<DataFrame> {
        let builder = self.builder.as_mut().filter(|b| !b.is_empty())?;
        let df = builder.freeze_reset();
        self.frames.push(Frame {
            rows: FrameRows::Pending,
            bytes: std::mem::take(&mut self.builder_bytes),
            morsels: std::mem::take(&mut self.morsels),
        });
        Some(df)
    }

    fn bytes(&self) -> usize {
        self.frames.iter().map(|frame| frame.bytes).sum()
    }

    /// All rows in the order of the input.
    fn into_df(self, num_columns: usize) -> DataFrame {
        let mut parts = Vec::new();
        let mut frames = Vec::with_capacity(self.frames.len());
        let mut num_rows = 0;
        for (i, frame) in self.frames.into_iter().enumerate() {
            let mut offset = 0;
            for (seq, height) in frame.morsels {
                parts.push((seq, i, offset, height));
                offset += height;
            }
            num_rows += offset;
            frames.push(frame.rows);
        }
        // Parts of the same morsel sequence number are in the order in which they arrived.
        if parts.is_sorted() && frames.len() == 1 {
            return match frames.pop().unwrap() {
                FrameRows::Plain(df) => df,
                FrameRows::Compressed(df) => df.decompress(),
                FrameRows::Pending => unreachable!(),
            };
        }
        parts.sort_unstable();
        // One column after the other, so that the parts are still in the cache when they are
        // copied.
        let columns = (0..num_columns)
            .map(|i| {
                let parts_of_column: Vec<Series> = frames
                    .iter()
                    .map(|rows| match rows {
                        FrameRows::Plain(df) => df.columns()[i].as_materialized_series().clone(),
                        FrameRows::Compressed(df) => {
                            df.decompress_column_at(i).take_materialized_series()
                        },
                        FrameRows::Pending => unreachable!(),
                    })
                    .collect();
                let mut builder = SeriesBuilder::new(parts_of_column[0].dtype().clone());
                builder.reserve(num_rows);
                for (_, i, offset, height) in &parts {
                    let part = &parts_of_column[*i];
                    builder.subslice_extend(part, *offset, *height, ShareStrategy::Always);
                }
                builder.freeze(parts_of_column[0].name().clone()).into()
            })
            .collect();
        // SAFETY: the columns have all rows, and their names are those of the input.
        unsafe { DataFrame::new_unchecked(num_rows, columns) }
    }
}

struct Sink {
    /// The size of the input so far.
    bytes: AtomicU64,
    /// Morsels that are not partitioned.
    whole: Mutex<Vec<(MorselSeq, DataFrame)>>,
    partitions: Vec<Mutex<Partition>>,
}

impl Sink {
    fn new(num_partitions: usize) -> Self {
        Self {
            bytes: AtomicU64::new(0),
            whole: Mutex::default(),
            partitions: (0..num_partitions).map(|_| Mutex::default()).collect(),
        }
    }

    /// Adds the rows of a morsel to their partitions.
    fn insert(&self, seq: MorselSeq, mut df: DataFrame, params: &Params) -> PolarsResult<()> {
        // Gathering rows by index needs single-chunk columns.
        df.rechunk_mut();
        let row_bytes = df.estimated_size(false) as f64 / df.height() as f64;
        let keys = params.hash_keys(&df)?;
        let split = split(&keys, None, &params.partitioner, NullRows::FirstPartition);
        let split = split.expect("there are several partitions");
        drop(keys);

        let num_partitions = self.partitions.len();
        let frame_bytes = BUFFER_BYTES / num_partitions;
        // The partitions take the rows of one block after the other, which stays in the cache.
        let block_rows = ((BLOCK_BYTES as f64 / row_bytes.max(1.0)) as usize).max(MIN_BLOCK_ROWS);
        // With room for the last of these blocks.
        let frame_rows = (frame_bytes as f64 / row_bytes.max(1.0)) as usize * 9 / 8;
        let mut done = vec![0; num_partitions];
        // Threads that work at the same time start at different partitions, to not wait for locks.
        let first = seq.to_u64() as usize;
        for end in (0..df.height())
            .step_by(block_rows)
            .map(|start| start + block_rows)
        {
            for p in (0..num_partitions).map(|p| (first + p) % num_partitions) {
                let rows = &split.partition(p)[done[p]..];
                let rows = &rows[..rows.partition_point(|row| (*row as usize) < end)];
                if rows.is_empty() {
                    continue;
                }
                done[p] += rows.len();
                let (frame, df) = {
                    let mut partition = self.partitions[p].lock();
                    let builder = partition
                        .builder
                        .get_or_insert_with(|| DataFrameBuilder::new(df.schema().clone()));
                    if builder.is_empty() {
                        builder.reserve(frame_rows);
                    }
                    // SAFETY: the rows were split from `df`.
                    unsafe { builder.gather_extend(&df, rows, ShareStrategy::Never) };
                    match partition.morsels.last_mut() {
                        Some((last, height)) if *last == seq => *height += rows.len(),
                        _ => partition.morsels.push((seq, rows.len())),
                    }
                    partition.builder_bytes += (rows.len() as f64 * row_bytes) as usize;
                    if partition.builder_bytes < frame_bytes {
                        continue;
                    }
                    let df = partition.freeze().unwrap();
                    (partition.frames.len() - 1, df)
                };
                let rows = FrameRows::Compressed(CompressedFrame::new(&df));
                self.partitions[p].lock().frames[frame].rows = rows;
            }
        }
        Ok(())
    }

    /// The partitions that have rows, the largest first.
    fn into_partitions(self) -> Vec<Partition> {
        let mut partitions: Vec<_> = self
            .partitions
            .into_iter()
            .filter_map(|partition| {
                let mut partition = partition.into_inner();
                if let Some(df) = partition.freeze() {
                    partition.frames.last_mut().unwrap().rows = FrameRows::Plain(df);
                }
                (!partition.frames.is_empty()).then_some(partition)
            })
            .collect();
        partitions.sort_by_key(|partition| std::cmp::Reverse(partition.bytes()));
        partitions
    }
}

struct Partitions {
    partitions: Vec<Mutex<Option<Partition>>>,
    /// The next partition to aggregate.
    next: AtomicU64,
}

/// Flags these columns as sorted, or as descending if set. Clears the flags of all others.
pub fn set_sorted_flags(df: &mut DataFrame, sorted: &[(PlSmallStr, bool)]) {
    // SAFETY: the columns keep their names and lengths.
    for column in unsafe { df.columns_mut_retain_schema() } {
        column.set_sorted_flag(
            match sorted.iter().find(|(name, _)| name == column.name()) {
                Some((_, true)) => IsSorted::Descending,
                Some((_, false)) => IsSorted::Ascending,
                None => IsSorted::Not,
            },
        );
    }
}

enum State {
    Sink(Sink),
    Partitions(Partitions),
    /// The result for a small input.
    Source(InMemorySourceNode),
    Done,
}

pub struct PartitionedGroupByNode {
    params: Params,
    state: State,
}

impl PartitionedGroupByNode {
    pub fn new(
        keys: Vec<(PlSmallStr, PlSmallStr)>,
        aggs: Vec<Arc<dyn PhysicalExpr>>,
        in_memory: Option<InMemoryAggregation>,
        input_schema: SchemaRef,
        output_schema: SchemaRef,
        num_pipelines: usize,
        rows_per_group: Option<RowsPerGroup>,
    ) -> Self {
        const MIN_BYTES: &str = "POLARS_PARTITIONED_GROUP_BY_MIN_BYTES";
        let min_bytes = match std::env::var(MIN_BYTES) {
            Ok(v) => (v.parse()).unwrap_or_else(|_| panic!("invalid value for {MIN_BYTES}: {v}")),
            Err(_) => DEFAULT_MIN_BYTES,
        };
        let key_schema = input_schema
            .try_project(keys.iter().map(|(name, _)| name))
            .expect("the input has the keys");
        let num_partitions = (PARTITIONS_PER_PIPELINE * num_pipelines).max(MIN_PARTITIONS);
        Self {
            params: Params {
                keys,
                aggs,
                in_memory,
                input_schema,
                output_schema,
                key_encoder: KeyEncoder::new(Arc::new(key_schema), true, &[]),
                random_state: PlRandomState::default(),
                partitioner: HashPartitioner::new(num_partitions, 0),
                min_bytes,
                rows_per_group,
            },
            state: State::Sink(Sink::new(num_partitions)),
        }
    }
}

impl Params {
    fn hash_keys(&self, df: &DataFrame) -> PolarsResult<HashKeys> {
        let keys = df.select(self.keys.iter().map(|(name, _)| name.clone()))?;
        let random_state = self.random_state.clone();
        Ok(self.key_encoder.hash_keys(&keys, random_state, true))
    }

    fn aggregate(&self, mut df: DataFrame, state: &ExecutionState) -> PolarsResult<DataFrame> {
        if let Some(in_memory) = &self.in_memory {
            set_sorted_flags(&mut df, &in_memory.sorted);
        }
        let keys: Vec<Column> = self
            .keys
            .iter()
            .map(|(name, output_name)| Ok(df.column(name)?.clone().with_name(output_name.clone())))
            .collect::<PolarsResult<_>>()?;
        group_by_helper(
            df,
            keys,
            &self.aggs,
            None,
            state,
            false,
            &self.output_schema,
            None,
        )
    }

    fn finish_sink(&self, sink: Sink, state: &ExecutionState) -> PolarsResult<State> {
        let mut whole = std::mem::take(&mut *sink.whole.lock());
        // Keeps the order of morsels with the same sequence number: they come from one pipeline.
        whole.sort_by_key(|(seq, _)| *seq);
        if sink.bytes.load(Ordering::Relaxed) > self.min_bytes {
            RAYON.install(|| {
                whole
                    .par_chunk_by(|(seq, _), (next_seq, _)| seq == next_seq)
                    .try_for_each(|morsels| {
                        let mut morsels = morsels.iter();
                        morsels.try_for_each(|(seq, df)| sink.insert(*seq, df.clone(), self))
                    })
            })?;
            drop(whole);
            let partitions = sink.into_partitions();
            if polars_core::config::verbose() {
                eprintln!("group-by: aggregating {} partitions", partitions.len());
            }
            return Ok(State::Partitions(Partitions {
                partitions: partitions
                    .into_iter()
                    .map(|p| Mutex::new(Some(p)))
                    .collect(),
                next: AtomicU64::new(0),
            }));
        }

        if whole.is_empty() && (self.in_memory.as_ref()).is_some_and(|m| !m.is_required) {
            // Another node has the rows, see `group_by_choice`.
            let empty = DataFrame::empty_with_schema(&self.output_schema);
            let source = InMemorySourceNode::new(Arc::new(empty), MorselSeq::default());
            return Ok(State::Source(source));
        }
        let df = if whole.is_empty() {
            DataFrame::empty_with_schema(&self.input_schema)
        } else {
            accumulate_dataframes_vertical_unchecked(whole.into_iter().map(|(_, df)| df))
        };
        Ok(State::Source(InMemorySourceNode::new(
            Arc::new(self.aggregate(df, state)?),
            MorselSeq::default(),
        )))
    }
}

impl Partitions {
    /// Aggregates the partition with this number, or returns `None` after the last one.
    async fn aggregate(
        &self,
        i: u64,
        params: &Params,
        state: &ExecutionState,
    ) -> PolarsResult<Option<DataFrame>> {
        let Some(partition) = self.partitions.get(i as usize) else {
            return Ok(None);
        };
        let partition = partition.lock().take().unwrap();
        // The rows and what the in-memory engine needs to aggregate them.
        let _reservation = memory_manager().reserve(2 * partition.bytes() as u64).await;
        params
            .aggregate(partition.into_df(params.input_schema.len()), state)
            .map(Some)
    }
}

impl ComputeNode for PartitionedGroupByNode {
    fn name(&self) -> &str {
        "partitioned-group-by"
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
            _ if send[0] == PortState::Done => self.state = State::Done,
            State::Sink(_) if recv[0] == PortState::Done => {
                let State::Sink(sink) = std::mem::replace(&mut self.state, State::Done) else {
                    unreachable!()
                };
                let state = &state.in_memory_exec_state;
                self.state = self.params.finish_sink(sink, state)?;
            },
            State::Partitions(partitions)
                if partitions.next.load(Ordering::Relaxed)
                    >= partitions.partitions.len() as u64 =>
            {
                self.state = State::Done;
            },
            _ => {},
        }
        if let State::Source(source) = &mut self.state {
            source.update_state(&mut [], send, state)?;
            if send[0] == PortState::Done {
                self.state = State::Done;
            }
        }

        // Communicate our state.
        (recv[0], send[0]) = match &self.state {
            State::Sink(_) => (PortState::Ready, PortState::Blocked),
            State::Partitions(_) | State::Source(_) => (PortState::Done, PortState::Ready),
            State::Done => (PortState::Done, PortState::Done),
        };
        Ok(())
    }

    fn memory_usage(&self) -> NodeMemoryUsage {
        match &self.state {
            State::Sink(_) => NodeMemoryUsage::Accumulating,
            State::Partitions(_) => NodeMemoryUsage::Draining,
            State::Source(source) => source.memory_usage(),
            State::Done => NodeMemoryUsage::Bounded,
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
        let params = &self.params;
        match &mut self.state {
            State::Sink(sink) => {
                assert!(send_ports[0].is_none());
                let sink = &*sink;
                let receivers = recv_ports[0].take().unwrap().parallel();
                let max_held_bytes = params.min_bytes as usize / receivers.len();
                for mut recv in receivers {
                    join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                        let mut whole = Vec::new();
                        let mut insert = |seq, df: DataFrame| {
                            let size = df.estimated_size(false) as u64;
                            whole.push((seq, df));
                            let bytes = sink.bytes.fetch_add(size, Ordering::Relaxed) + size;
                            if bytes > params.min_bytes {
                                for (seq, df) in whole.drain(..) {
                                    sink.insert(seq, df, params)?;
                                }
                            }
                            PolarsResult::Ok(())
                        };
                        let mut selector = params.rows_per_group.map(|limit| {
                            RowSelector::new(limit, &params.key_encoder, max_held_bytes)
                        });
                        let mut selected = Vec::new();
                        while let Ok(mut morsel) = recv.recv().await {
                            morsel.take_consume_token();
                            let seq = morsel.seq();
                            let mut df = morsel.into_df().await;
                            if df.height() == 0 {
                                continue;
                            }
                            match &mut selector {
                                Some(selector) if selector.is_useful() => {
                                    df.rechunk_mut();
                                    let keys = params.hash_keys(&df)?;
                                    selector.push(seq, &df, &keys, &mut selected);
                                    for (seq, df) in selected.drain(..) {
                                        insert(seq, df)?;
                                    }
                                },
                                _ => insert(seq, df)?,
                            }
                        }
                        if let Some(selector) = &mut selector {
                            selector.flush(&mut selected);
                            for (seq, df) in selected.drain(..) {
                                insert(seq, df)?;
                            }
                        }
                        sink.whole.lock().append(&mut whole);
                        Ok(())
                    }));
                }
            },
            State::Partitions(partitions) => {
                assert!(recv_ports[0].is_none());
                let partitions = &*partitions;
                let senders = send_ports[0].take().unwrap().parallel();
                spawn_in_memory_senders(
                    scope,
                    senders,
                    &partitions.next,
                    MorselSeq::default(),
                    move |i| partitions.aggregate(i, params, &state.in_memory_exec_state),
                    join_handles,
                );
            },
            State::Source(source) => {
                assert!(recv_ports[0].is_none());
                source.spawn(scope, &mut [], send_ports, state, join_handles);
            },
            State::Done => unreachable!(),
        }
    }
}
