//! Compares the keys of each row with those of all others, for functions such as `is_duplicated`
//! and `unique`.
//!
//! 1. The keys are partitioned by their hash as they arrive, and kept compressed.
//! 2. The groups of one partition per pipeline at a time are found.
//! 3. If the output has the order of the input, the results of all partitions are kept compressed
//!    until the last one is done.
//!
//! Unlike the nodes that keep a table of all distinct keys, this takes little memory if there are
//! many of them. A small input is not partitioned.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use parking_lot::Mutex;
use polars_arrow::array::BooleanArray;
use polars_arrow::bitmap::{Bitmap, MutableBitmap};
use polars_async::executor::{JoinHandle, TaskPriority, TaskScope};
use polars_core::frame::DataFrame;
use polars_core::prelude::*;
use polars_core::runtime::RAYON;
use polars_core::schema::SchemaRef;
use polars_core::utils::accumulate_dataframes_vertical_unchecked;
use polars_error::PolarsResult;
use polars_expr::groups::new_hash_grouper;
use polars_expr::hash_keys::{HashKeys, KeyEncoder};
use polars_ooc::memory_manager;
use polars_utils::hashing::HashPartitioner;
use polars_utils::pl_str::PlSmallStr;
use rayon::prelude::*;

use super::in_memory_source::{InMemorySourceNode, spawn_in_memory_senders};
use super::{ComputeNode, NodeMemoryUsage};
use crate::execute::StreamingExecutionState;
use crate::graph::PortState;
use crate::hash_shuffle::split::{NullRows, split};
use crate::morsel::{InFlightLimit, MorselSeq};
use crate::pipe::{RecvPort, SendPort};
use crate::utils::partitioned_rows::{
    DEFAULT_BUFFER_BYTES, Partition, PartitionedRows, ResultsInOrder, SplitMorsel,
    default_num_partitions,
};

/// The size of the input from which on it is partitioned.
const MIN_BYTES: usize = 8 << 20;

/// What the node returns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DistinctOutput {
    /// All rows in their order, with a column that tells which of them are kept. The other columns
    /// are those of the input that are in the output schema.
    Mask {
        name: PlSmallStr,
        keep: KeptRow,
        /// The column tells which rows are not kept instead.
        is_negated: bool,
    },
    /// The first row of each key, with the number of rows that have it in the column `count`. The
    /// input has no other columns than the keys.
    Keys {
        count: Option<PlSmallStr>,
        /// Whether the rows have the order of the input.
        maintain_order: bool,
    },
}

/// The row that is kept of those with the same key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeptRow {
    First,
    Last,
    /// The row if there is only one.
    Single,
}

impl fmt::Display for DistinctOutput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mask {
                name,
                keep,
                is_negated,
            } => {
                let function = match (keep, is_negated) {
                    (KeptRow::First, false) => "is_first_distinct",
                    (KeptRow::First, true) => "not is_first_distinct",
                    (KeptRow::Last, false) => "is_last_distinct",
                    (KeptRow::Last, true) => "not is_last_distinct",
                    (KeptRow::Single, false) => "is_unique",
                    (KeptRow::Single, true) => "is_duplicated",
                };
                write!(f, "{name} = {function}")
            },
            Self::Keys {
                count,
                maintain_order,
            } => {
                f.write_str("keys")?;
                if let Some(count) = count {
                    write!(f, ", {count} = len")?;
                }
                if *maintain_order {
                    f.write_str(", in order")?;
                }
                Ok(())
            },
        }
    }
}

struct Params {
    keys: Vec<PlSmallStr>,
    output: DistinctOutput,
    output_schema: SchemaRef,
    /// The keys that are in the output.
    output_keys: Vec<PlSmallStr>,
    /// The other columns of the input that are in the output.
    other_columns: Vec<PlSmallStr>,
    key_encoder: KeyEncoder,
    random_state: PlRandomState,
    partitioner: HashPartitioner,
}

/// The groups of some rows, numbered in the order of their first rows.
struct Groups {
    group_of_row: Vec<IdxSize>,
    num_groups: usize,
}

impl Groups {
    fn sizes(&self) -> Vec<IdxSize> {
        let mut sizes = vec![0; self.num_groups];
        for group in &self.group_of_row {
            sizes[*group as usize] += 1;
        }
        sizes
    }

    fn first_rows(&self) -> Bitmap {
        let mut num_seen = 0;
        let is_first = self.group_of_row.iter().map(|group| {
            let is_first = *group == num_seen;
            num_seen += is_first as IdxSize;
            is_first
        });
        is_first.collect()
    }

    fn kept_rows(&self, keep: KeptRow) -> Bitmap {
        match keep {
            KeptRow::First => self.first_rows(),
            KeptRow::Last => {
                let mut is_seen = MutableBitmap::from_len_zeroed(self.num_groups);
                let mut is_last = MutableBitmap::from_len_zeroed(self.group_of_row.len());
                for (row, group) in self.group_of_row.iter().enumerate().rev() {
                    if !is_seen.get(*group as usize) {
                        is_seen.set(*group as usize, true);
                        is_last.set(row, true);
                    }
                }
                is_last.into()
            },
            KeptRow::Single => {
                let sizes = self.sizes();
                let rows = self.group_of_row.iter();
                rows.map(|group| sizes[*group as usize] == 1).collect()
            },
        }
    }
}

impl Params {
    fn hash_keys(&self, df: &DataFrame) -> PolarsResult<HashKeys> {
        let keys = df.select(self.keys.iter().cloned())?;
        Ok((self.key_encoder).hash_keys(&keys, self.random_state.clone(), true))
    }

    fn find_groups(&self, df: &DataFrame) -> PolarsResult<Groups> {
        let keys = self.hash_keys(df)?;
        let rows: Vec<IdxSize> = (0..df.height() as IdxSize).collect();
        let mut grouper = new_hash_grouper(&self.key_encoder);
        let mut group_of_row = Vec::with_capacity(df.height());
        // SAFETY: there is one key per row.
        unsafe { grouper.insert_keys_subset(&keys, &rows, Some(&mut group_of_row)) };
        Ok(Groups {
            group_of_row,
            num_groups: grouper.num_groups() as usize,
        })
    }

    /// The results for the rows in `df`, and which rows have one if not all of them do.
    fn evaluate(&self, mut df: DataFrame) -> PolarsResult<(DataFrame, Option<Bitmap>)> {
        df.rechunk_mut();
        let groups = self.find_groups(&df)?;
        match &self.output {
            DistinctOutput::Mask {
                name,
                keep,
                is_negated,
            } => {
                let mut mask = groups.kept_rows(*keep);
                if *is_negated {
                    mask = !&mask;
                }
                let mask = BooleanArray::from(mask);
                let mask = BooleanChunked::with_chunk(name.clone(), mask).into_column();
                let mut results = df.select(self.output_keys.iter().cloned())?;
                results.with_column(mask)?;
                Ok((results, None))
            },
            DistinctOutput::Keys { count, .. } => {
                let kept = groups.first_rows();
                let mask = BooleanArray::from(kept.clone());
                let mask = BooleanChunked::with_chunk(PlSmallStr::EMPTY, mask);
                let mut keys = df.filter_seq(&mask)?;
                if let Some(name) = count {
                    let sizes = IdxCa::from_vec(name.clone(), groups.sizes());
                    keys.with_column(sizes.into_column())?;
                }
                Ok((keys, Some(kept)))
            },
        }
    }

    fn in_order_of_schema(&self, df: DataFrame) -> PolarsResult<DataFrame> {
        if df.width() == 1 {
            return Ok(df);
        }
        df.select(self.output_schema.iter_names_cloned())
    }

    fn maintains_order(&self) -> bool {
        match self.output {
            DistinctOutput::Mask { .. } => true,
            DistinctOutput::Keys { maintain_order, .. } => maintain_order,
        }
    }
}

struct Sink {
    /// The size of the rows in `whole`.
    whole_bytes: AtomicUsize,
    /// Morsels that are not partitioned.
    whole: Mutex<Vec<(MorselSeq, DataFrame)>>,
    is_partitioning: AtomicBool,
    partitions: PartitionedRows,
    /// If the output has the order of the input, what is needed for that.
    morsels: Mutex<Vec<(MorselSeq, SplitMorsel)>>,
}

impl Sink {
    fn new(num_partitions: usize) -> Self {
        Self {
            whole_bytes: AtomicUsize::new(0),
            whole: Mutex::default(),
            is_partitioning: AtomicBool::new(false),
            partitions: PartitionedRows::new(num_partitions, DEFAULT_BUFFER_BYTES),
            morsels: Mutex::default(),
        }
    }

    fn insert(&self, seq: MorselSeq, df: DataFrame, params: &Params) -> PolarsResult<()> {
        if self.is_partitioning.load(Ordering::Relaxed) {
            return self.partition(seq, df, params);
        }
        let bytes = df.estimated_size(false);
        let total = self.whole_bytes.fetch_add(bytes, Ordering::Relaxed) + bytes;
        if total > MIN_BYTES {
            self.is_partitioning.store(true, Ordering::Relaxed);
        }
        self.whole.lock().push((seq, df));
        Ok(())
    }

    fn partition(&self, seq: MorselSeq, mut df: DataFrame, params: &Params) -> PolarsResult<()> {
        // Gathering rows by index needs single-chunk columns.
        df.rechunk_mut();
        let keys = params.hash_keys(&df)?;
        let split = split(&keys, None, &params.partitioner, NullRows::FirstPartition);
        let split = split.expect("there are several partitions");
        drop(keys);
        let keys = df.select(params.keys.iter().cloned())?;
        self.partitions.insert(seq, &keys, &split);
        if params.maintains_order() {
            let others = (!params.other_columns.is_empty())
                .then(|| df.select(params.other_columns.iter().cloned()))
                .transpose()?;
            let num_partitions = self.partitions.num_partitions();
            let morsel = SplitMorsel::new(df.height(), &split, num_partitions, others.as_ref());
            self.morsels.lock().push((seq, morsel));
        }
        Ok(())
    }

    fn finish(self, params: &Params, input_schema: &SchemaRef) -> PolarsResult<State> {
        let mut whole = std::mem::take(&mut *self.whole.lock());
        // Keeps the order of morsels with the same sequence number: they come from one pipeline.
        whole.sort_by_key(|(seq, _)| *seq);
        if !self.is_partitioning.load(Ordering::Relaxed) {
            let df = if whole.is_empty() {
                DataFrame::empty_with_schema(input_schema)
            } else {
                accumulate_dataframes_vertical_unchecked(whole.into_iter().map(|(_, df)| df))
            };
            let (mut results, _) = params.evaluate(df.clone())?;
            for name in &params.other_columns {
                results.with_column(df.column(name)?.clone())?;
            }
            let output = params.in_order_of_schema(results)?;
            let source = InMemorySourceNode::new(Arc::new(output), MorselSeq::default());
            return Ok(State::Source(source));
        }

        RAYON.install(|| {
            whole
                .par_chunk_by(|(seq, _), (next_seq, _)| seq == next_seq)
                .try_for_each(|morsels| {
                    let mut morsels = morsels.iter();
                    morsels.try_for_each(|(seq, df)| self.partition(*seq, df.clone(), params))
                })
        })?;
        drop(whole);
        let num_partitions = self.partitions.num_partitions();
        let mut partitions: Vec<_> = (self.partitions.into_partitions().into_iter().enumerate())
            .filter(|(_, partition)| !partition.is_empty())
            .collect();
        partitions.sort_by_key(|(_, partition)| std::cmp::Reverse(partition.bytes()));
        if !params.maintains_order() {
            let partitions = partitions.into_iter();
            return Ok(State::Partitions {
                partitions: partitions.map(|(_, p)| Mutex::new(Some(p))).collect(),
                next: AtomicU64::new(0),
            });
        }

        let mut morsels = self.morsels.into_inner();
        morsels.sort_by_key(|(seq, _)| *seq);
        let morsels = morsels.into_iter().map(|(_, morsel)| morsel).collect();
        let results = ResultsInOrder::new(morsels, num_partitions);
        RAYON.install(|| {
            // One after the other, so that no thread holds more than one.
            partitions
                .into_par_iter()
                .with_max_len(1)
                .try_for_each(|(p, partition)| {
                    let (rows, kept) = params.evaluate(partition.into_df())?;
                    results.insert(p, &rows, kept.as_ref());
                    PolarsResult::Ok(())
                })
        })?;
        Ok(State::Ordered {
            results,
            next: AtomicU64::new(0),
        })
    }
}

enum State {
    Sink(Sink),
    /// The output has any order. The results of a partition are computed when it is sent.
    Partitions {
        partitions: Vec<Mutex<Option<Partition>>>,
        next: AtomicU64,
    },
    /// The output has the order of the input.
    Ordered {
        results: ResultsInOrder,
        next: AtomicU64,
    },
    /// The output for a small input.
    Source(InMemorySourceNode),
    Done,
}

pub struct PartitionedDistinctNode {
    params: Params,
    input_schema: SchemaRef,
    state: State,
}

impl PartitionedDistinctNode {
    pub fn new(
        keys: Vec<PlSmallStr>,
        output: DistinctOutput,
        input_schema: SchemaRef,
        output_schema: SchemaRef,
        num_pipelines: usize,
    ) -> Self {
        let key_schema = input_schema
            .try_project(keys.iter())
            .expect("the input has the keys");
        let (output_keys, other_columns): (Vec<_>, Vec<_>) = output_schema
            .iter_names_cloned()
            .filter(|name| input_schema.contains(name))
            .partition(|name| key_schema.contains(name));
        assert!(other_columns.is_empty() || matches!(output, DistinctOutput::Mask { .. }));
        let num_partitions = default_num_partitions(num_pipelines);
        Self {
            params: Params {
                keys,
                output,
                output_schema,
                output_keys,
                other_columns,
                key_encoder: KeyEncoder::new(Arc::new(key_schema), true, &[]),
                random_state: PlRandomState::default(),
                partitioner: HashPartitioner::new(num_partitions, 0),
            },
            input_schema,
            state: State::Sink(Sink::new(num_partitions)),
        }
    }
}

impl ComputeNode for PartitionedDistinctNode {
    fn name(&self) -> &str {
        "partitioned-distinct"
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
                self.state = sink.finish(&self.params, &self.input_schema)?;
            },
            State::Partitions { partitions, next }
                if next.load(Ordering::Relaxed) >= partitions.len() as u64 =>
            {
                self.state = State::Done;
            },
            State::Ordered { results, next }
                if next.load(Ordering::Relaxed) >= results.num_ranges() as u64 =>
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
            State::Partitions { .. } | State::Ordered { .. } | State::Source(_) => {
                (PortState::Done, PortState::Ready)
            },
            State::Done => (PortState::Done, PortState::Done),
        };
        Ok(())
    }

    fn memory_usage(&self) -> NodeMemoryUsage {
        match &self.state {
            State::Sink(_) => NodeMemoryUsage::Accumulating,
            State::Partitions { .. } | State::Ordered { .. } => NodeMemoryUsage::Draining,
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
                for mut recv in recv_ports[0].take().unwrap().parallel() {
                    join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                        while let Ok(mut morsel) = recv.recv().await {
                            morsel.take_consume_token();
                            let seq = morsel.seq();
                            let df = morsel.into_df().await;
                            if df.height() > 0 {
                                sink.insert(seq, df, params)?;
                            }
                        }
                        Ok(())
                    }));
                }
            },
            State::Partitions { partitions, next } => {
                assert!(recv_ports[0].is_none());
                let partitions = &*partitions;
                let senders = send_ports[0].take().unwrap().parallel();
                let limit = InFlightLimit::default_size(senders.len());
                spawn_in_memory_senders(
                    scope,
                    senders,
                    next,
                    MorselSeq::default(),
                    limit,
                    async move |i| {
                        let Some(partition) = partitions.get(i as usize) else {
                            return Ok(None);
                        };
                        let partition = partition.lock().take().unwrap();
                        // The rows and their groups.
                        let bytes = 2 * partition.bytes() as u64;
                        let _reservation = memory_manager().reserve(bytes).await;
                        let (results, _) = params.evaluate(partition.into_df())?;
                        Ok(Some(params.in_order_of_schema(results)?))
                    },
                    join_handles,
                );
            },
            State::Ordered { results, next } => {
                assert!(recv_ports[0].is_none());
                let results = &*results;
                let senders = send_ports[0].take().unwrap().parallel();
                let limit = InFlightLimit::default_size(senders.len());
                spawn_in_memory_senders(
                    scope,
                    senders,
                    next,
                    MorselSeq::default(),
                    limit,
                    async move |i| {
                        if i as usize >= results.num_ranges() {
                            return Ok(None);
                        }
                        let morsels = results.take(i as usize);
                        if morsels.is_empty() {
                            return Ok(Some(DataFrame::empty_with_schema(&params.output_schema)));
                        }
                        let df = accumulate_dataframes_vertical_unchecked(morsels);
                        Ok(Some(params.in_order_of_schema(df)?))
                    },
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
