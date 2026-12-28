//! Group-bys with aggregations that need all rows of a group at once, such as a median.
//!
//! 1. The rows are partitioned by key as they arrive, and kept compressed. If only the first or
//!    last rows of each group are needed, most others are dropped before, see
//!    [`super::rows_per_group`].
//! 2. The in-memory engine aggregates one partition per pipeline at a time.
//!
//! The rows of a group keep their order. The groups are returned in any order. A small input is
//! aggregated at once.
//!
//! Dynamic and rolling windows of groups are aggregated in the same way. The windows of a group
//! follow each other in the output.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;
use polars_async::executor::{JoinHandle, TaskPriority, TaskScope};
use polars_core::frame::DataFrame;
use polars_core::frame::group_by::with_expected_groups;
use polars_core::prelude::{Column, PlRandomState};
use polars_core::runtime::RAYON;
use polars_core::schema::SchemaRef;
use polars_core::series::IsSorted;
use polars_core::utils::accumulate_dataframes_vertical_unchecked;
use polars_error::PolarsResult;
use polars_expr::hash_keys::{HashKeys, KeyEncoder, KeyRange};
use polars_expr::prelude::{ExecutionState, PhysicalExpr};
use polars_mem_engine::group_by_helper;
#[cfg(feature = "dynamic_group_by")]
use polars_mem_engine::{group_by_dynamic_helper, group_by_rolling_helper};
use polars_ooc::memory_manager;
use polars_plan::plans::options::GroupbyOptionsIR;
use polars_utils::pl_str::PlSmallStr;
use rayon::prelude::*;

use super::in_memory_source::{InMemorySourceNode, spawn_in_memory_senders};
use super::rows_per_group::{RowSelector, RowsPerGroup};
use super::{ComputeNode, NodeMemoryUsage};
use crate::execute::StreamingExecutionState;
use crate::graph::PortState;
use crate::hash_shuffle::split::RowPartitioner;
use crate::morsel::{InFlightLimit, MorselSeq};
use crate::pipe::{RecvPort, SendPort};
use crate::utils::partitioned_rows::{
    DEFAULT_BUFFER_BYTES, Partition, PartitionedRows, default_num_partitions,
};

/// The size of the input from which on it is partitioned.
const DEFAULT_MIN_BYTES: u64 = 32 << 20;

struct Params {
    /// The names of the keys in the input and in the output.
    keys: Vec<(PlSmallStr, PlSmallStr)>,
    aggs: Vec<Arc<dyn PhysicalExpr>>,
    options: Arc<GroupbyOptionsIR>,
    input_schema: SchemaRef,
    output_schema: SchemaRef,
    key_encoder: KeyEncoder,
    random_state: PlRandomState,
    partitioner: RowPartitioner,
    min_bytes: u64,
    /// Set if the aggregations read no other rows.
    rows_per_group: Option<RowsPerGroup>,
}

/// Aggregating a partition of so many rows takes little memory.
const ROWS_PER_PARTITION: usize = 100_000;

/// How the rows are divided.
#[derive(Clone, Copy)]
struct Sizes {
    num_partitions: usize,
    /// The partitions buffer about this much together before they compress their rows.
    buffer_bytes: usize,
}

impl Sizes {
    /// `max_rows` is the most rows that arrive, if this is known.
    fn new(num_pipelines: usize, max_rows: Option<usize>) -> Self {
        let num_partitions = default_num_partitions(num_pipelines);
        // Half of the partitions are enough for few rows. It takes 15% less time to divide them
        // into fewer and larger pieces.
        let is_small = max_rows.is_some_and(|n| n <= num_partitions / 2 * ROWS_PER_PARTITION);
        if is_small {
            Self {
                num_partitions: num_partitions / 2,
                buffer_bytes: DEFAULT_BUFFER_BYTES / 2 * 3,
            }
        } else {
            Self {
                num_partitions,
                buffer_bytes: DEFAULT_BUFFER_BYTES,
            }
        }
    }
}

struct Sink {
    /// The size of the input so far.
    bytes: AtomicU64,
    /// Morsels that are not partitioned.
    whole: Mutex<Vec<(MorselSeq, DataFrame)>>,
    partitions: PartitionedRows,
}

impl Sink {
    fn new(sizes: Sizes) -> Self {
        Self {
            bytes: AtomicU64::new(0),
            whole: Mutex::default(),
            partitions: PartitionedRows::new(sizes.num_partitions, sizes.buffer_bytes),
        }
    }

    /// Adds the rows of a morsel to their partitions.
    fn insert(&self, seq: MorselSeq, mut df: DataFrame, params: &Params) -> PolarsResult<()> {
        // Gathering rows by index needs single-chunk columns.
        df.rechunk_mut();
        let keys = df.select(params.keys.iter().map(|(name, _)| name.clone()))?;
        let hash_keys = || params.hash_keys(&df);
        let split = params.partitioner.split(keys.columns(), hash_keys)?;
        self.partitions.insert(seq, &df, &split);
        Ok(())
    }

    /// The partitions that have rows, the largest first.
    fn into_partitions(self) -> Vec<Partition> {
        let mut partitions = self.partitions.into_partitions();
        partitions.retain(|partition| !partition.is_empty());
        partitions.sort_by_key(|partition| std::cmp::Reverse(partition.bytes()));
        partitions
    }
}

struct Partitions {
    partitions: Vec<Mutex<Option<Partition>>>,
    /// The next partition to aggregate.
    next: AtomicU64,
    /// The groups for every `2^20` rows of the partition that was aggregated last. Those of the
    /// others are likely to be as large.
    group_rate: AtomicU64,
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
        options: Arc<GroupbyOptionsIR>,
        input_schema: SchemaRef,
        output_schema: SchemaRef,
        num_pipelines: usize,
        max_rows: Option<usize>,
        rows_per_group: Option<RowsPerGroup>,
        key_ranges: &[KeyRange],
    ) -> Self {
        const MIN_BYTES: &str = "POLARS_PARTITIONED_GROUP_BY_MIN_BYTES";
        let min_bytes = match std::env::var(MIN_BYTES) {
            Ok(v) => (v.parse()).unwrap_or_else(|_| panic!("invalid value for {MIN_BYTES}: {v}")),
            Err(_) => DEFAULT_MIN_BYTES,
        };
        let key_schema = input_schema
            .try_project(keys.iter().map(|(name, _)| name))
            .expect("the input has the keys");
        let sizes = Sizes::new(num_pipelines, max_rows);
        Self {
            params: Params {
                keys,
                aggs,
                options,
                input_schema,
                output_schema,
                key_encoder: KeyEncoder::new(Arc::new(key_schema), true, &[]),
                random_state: PlRandomState::default(),
                partitioner: RowPartitioner::new(sizes.num_partitions, key_ranges),
                min_bytes,
                rows_per_group,
            },
            state: State::Sink(Sink::new(sizes)),
        }
    }
}

impl Params {
    fn hash_keys(&self, df: &DataFrame) -> PolarsResult<HashKeys> {
        let keys = df.select(self.keys.iter().map(|(name, _)| name.clone()))?;
        let random_state = self.random_state.clone();
        Ok(self.key_encoder.hash_keys(&keys, random_state, true))
    }

    /// Whether the groups are windows of the rows with equal keys.
    fn has_windows(&self) -> bool {
        self.options.is_dynamic() || self.options.is_rolling()
    }

    fn aggregate(&self, mut df: DataFrame, state: &ExecutionState) -> PolarsResult<DataFrame> {
        match &self.options.in_memory {
            Some(in_memory) => set_sorted_flags(&mut df, &in_memory.sorted),
            None if self.has_windows() => set_sorted_flags(&mut df, &[]),
            None => {},
        }
        let keys: Vec<Column> = self
            .keys
            .iter()
            .map(|(name, output_name)| Ok(df.column(name)?.clone().with_name(output_name.clone())))
            .collect::<PolarsResult<_>>()?;

        #[cfg(feature = "dynamic_group_by")]
        if let Some(windows) = &self.options.dynamic {
            let schema = &self.output_schema;
            return group_by_dynamic_helper(
                df, keys, &self.aggs, windows, None, state, schema, None,
            );
        } else if let Some(windows) = &self.options.rolling {
            let schema = &self.output_schema;
            return group_by_rolling_helper(
                df, keys, &self.aggs, windows, None, state, schema, None,
            );
        }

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
                group_rate: AtomicU64::new(0),
            }));
        }

        if whole.is_empty() && (self.options.in_memory.as_ref()).is_some_and(|m| !m.is_required) {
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
        let height = partition.height();
        // With some more room, as the numbers of groups differ a little.
        let rate = self.group_rate.load(Ordering::Relaxed) / 16 * 17;
        let expected = ((height as u64 * rate) >> 20).min(height as u64) as usize;
        let groups =
            with_expected_groups(expected, || params.aggregate(partition.into_df(), state))?;
        let rate = ((groups.height() as u64) << 20) / height as u64;
        self.group_rate.store(rate, Ordering::Relaxed);
        Ok(Some(groups))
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
                let limit = InFlightLimit::default_size(senders.len());
                spawn_in_memory_senders(
                    scope,
                    senders,
                    &partitions.next,
                    MorselSeq::default(),
                    limit,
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
