//! Asof joins within groups of rows with equal `by` columns, whose inputs are not sorted by them.
//!
//! 1. The columns that decide which rows match, and all of the right side, are partitioned by the
//!    `by` columns as they arrive, and kept compressed. The other columns of the left side are kept
//!    as they are, compressed too.
//! 2. The in-memory engine joins one partition per thread.
//! 3. The matches are put back in the order of the left side.
//!
//! Small inputs are joined at once.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;
use polars_core::frame::DataFrame;
use polars_core::prelude::{Column, DataType, PlIndexSet, PlRandomState};
use polars_core::runtime::RAYON;
use polars_core::schema::{Schema, SchemaRef};
use polars_core::utils::accumulate_dataframes_vertical_unchecked;
use polars_defs::join::{JoinArgs, JoinType};
use polars_expr::hash_keys::KeyEncoder;
use polars_ops::frame::DataFrameJoinOps;
use polars_utils::hashing::HashPartitioner;
use polars_utils::pl_str::PlSmallStr;
use rayon::prelude::*;

use crate::hash_shuffle::split::{NullRows, SplitRows, split};
use crate::morsel::InFlightLimit;
use crate::nodes::NodeMemoryUsage;
use crate::nodes::compute_node_prelude::*;
use crate::nodes::in_memory_source::{InMemorySourceNode, spawn_in_memory_senders};
use crate::utils::partitioned_rows::{
    DEFAULT_BUFFER_BYTES, Partition, PartitionedRows, ResultsInOrder, SplitMorsel,
    default_num_partitions,
};

/// The size of both inputs from which on they are partitioned.
const DEFAULT_MIN_BYTES: u64 = 32 << 20;

/// The most working memory that the partitions joined at the same time may need together.
const MAX_WORK_BYTES: usize = 128 << 20;

struct Side {
    schema: SchemaRef,
    on: PlSmallStr,
    by: Vec<PlSmallStr>,
    key_encoder: KeyEncoder,
}

impl Side {
    fn new(schema: SchemaRef, on: PlSmallStr, by: Vec<PlSmallStr>) -> Self {
        let by_schema = schema.try_project(&by).expect("the input has the columns");
        Self {
            schema,
            on,
            by,
            key_encoder: KeyEncoder::new(Arc::new(by_schema), true, &[]),
        }
    }

    /// The columns that decide which rows match.
    fn is_read(&self, name: &PlSmallStr) -> bool {
        *name == self.on || self.by.contains(name)
    }

    fn concat(&self, mut morsels: Vec<(MorselSeq, DataFrame)>) -> DataFrame {
        if morsels.is_empty() {
            return DataFrame::empty_with_schema(&self.schema);
        }
        // Keeps the order of morsels with the same sequence number: they come from one pipeline.
        morsels.sort_by_key(|(seq, _)| *seq);
        accumulate_dataframes_vertical_unchecked(morsels.into_iter().map(|(_, df)| df))
    }
}

struct Params {
    left: Side,
    right: Side,
    args: JoinArgs,
    /// The columns of the left side that are output.
    kept: Vec<PlSmallStr>,
    /// The names in the output of the columns from the right side.
    new: Vec<PlSmallStr>,
    partitioner: HashPartitioner,
    random_state: PlRandomState,
    min_bytes: u64,
}

impl Params {
    fn split(&self, df: &DataFrame, side: &Side) -> PolarsResult<SplitRows> {
        let by = df.select(side.by.iter().cloned())?;
        let keys = side
            .key_encoder
            .hash_keys(&by, self.random_state.clone(), true);
        let split = split(&keys, None, &self.partitioner, NullRows::FirstPartition);
        Ok(split.expect("there are several partitions"))
    }

    fn join(&self, left: &DataFrame, right: &DataFrame, args: JoinArgs) -> PolarsResult<DataFrame> {
        left.join(right, [&self.left.on], [&self.right.on], args, None)
    }

    /// Returns the columns from the right side for the rows of a partition of the left side.
    fn join_partition(
        &self,
        left: Partition,
        right: Partition,
        args: JoinArgs,
    ) -> PolarsResult<DataFrame> {
        let mut left = left.into_df();
        left.rechunk_mut();
        // The names in the output depend on those of all columns of the left side.
        let height = left.height();
        let columns = (self.left.schema.iter_names())
            .map(|name| {
                if self.left.is_read(name) {
                    return left.column(name).cloned();
                }
                Ok(Column::full_null(name.clone(), height, &DataType::Null))
            })
            .collect::<PolarsResult<Vec<_>>>()?;
        let left = DataFrame::new(height, columns)?;
        let right = if right.is_empty() {
            DataFrame::empty_with_schema(&self.right.schema)
        } else {
            let mut right = right.into_df();
            right.rechunk_mut();
            right
        };
        self.join(&left, &right, args)?
            .select(self.new.iter().cloned())
    }
}

struct Sink {
    /// The size of both inputs so far.
    bytes: AtomicU64,
    /// Morsels of the left and of the right side that are not partitioned.
    whole: [Mutex<Vec<(MorselSeq, DataFrame)>>; 2],
    partitions: [PartitionedRows; 2],
    /// The other columns of the left side, and in which partitions its rows are.
    morsels: Mutex<Vec<(MorselSeq, SplitMorsel)>>,
}

impl Sink {
    fn new(num_partitions: usize) -> Self {
        Self {
            bytes: AtomicU64::new(0),
            whole: Default::default(),
            partitions: [(); 2]
                .map(|()| PartitionedRows::new(num_partitions, DEFAULT_BUFFER_BYTES)),
            morsels: Mutex::default(),
        }
    }

    /// Adds the rows of a morsel to their partitions.
    fn insert(
        &self,
        side: usize,
        seq: MorselSeq,
        mut df: DataFrame,
        params: &Params,
    ) -> PolarsResult<()> {
        if df.height() == 0 {
            return Ok(());
        }
        // Gathering rows by index needs single-chunk columns.
        df.rechunk_mut();
        if side == 1 {
            let split = params.split(&df, &params.right)?;
            self.partitions[1].insert(seq, &df, &split);
            return Ok(());
        }

        let split = params.split(&df, &params.left)?;
        let names = params.left.schema.iter_names();
        let read = df.select(names.filter(|name| params.left.is_read(name)).cloned())?;
        self.partitions[0].insert(seq, &read, &split);
        drop(read);
        let kept = (!params.kept.is_empty())
            .then(|| df.select(params.kept.iter().cloned()))
            .transpose()?;
        let num_partitions = self.partitions[0].num_partitions();
        let morsel = SplitMorsel::new(df.height(), &split, num_partitions, kept.as_ref());
        self.morsels.lock().push((seq, morsel));
        Ok(())
    }

    fn finish(self, params: &Params) -> PolarsResult<State> {
        if self.bytes.load(Ordering::Relaxed) <= params.min_bytes {
            let [left, right] = self.whole.map(Mutex::into_inner);
            let (left, right) = (params.left.concat(left), params.right.concat(right));
            let df = params.join(&left, &right, params.args.clone())?;
            let df = df.select(params.kept.iter().chain(&params.new).cloned())?;
            return Ok(State::Source(InMemorySourceNode::new(
                Arc::new(df),
                MorselSeq::default(),
            )));
        }

        RAYON.install(|| {
            (0..2).into_par_iter().try_for_each(|side| {
                let mut whole = std::mem::take(&mut *self.whole[side].lock());
                // Morsels with the same sequence number have to be added in their order.
                whole.sort_by_key(|(seq, _)| *seq);
                whole
                    .par_chunk_by(|(seq, _), (next_seq, _)| seq == next_seq)
                    .try_for_each(|morsels| {
                        let mut morsels = morsels.iter();
                        morsels
                            .try_for_each(|(seq, df)| self.insert(side, *seq, df.clone(), params))
                    })
            })
        })?;

        let mut morsels = self.morsels.into_inner();
        // Keeps the order of morsels with the same sequence number: they come from one pipeline.
        morsels.sort_by_key(|(seq, _)| *seq);
        let morsels = morsels.into_iter().map(|(_, morsel)| morsel).collect();
        let results = ResultsInOrder::new(morsels, self.partitions[0].num_partitions());

        let [left, right] = self.partitions.map(PartitionedRows::into_partitions);
        let mut partitions: Vec<_> = (left.into_iter().zip(right).enumerate())
            .filter(|(_, (left, _))| !left.is_empty())
            .collect();
        partitions.sort_by_key(|(_, (left, _))| std::cmp::Reverse(left.bytes()));
        if polars_core::config::verbose() {
            eprintln!("asof-join: joining {} partitions", partitions.len());
        }

        let mut args = params.args.clone();
        if let JoinType::AsOf(options) = &mut args.how
            && options.check_sortedness
        {
            // The join of each partition would repeat the warning.
            let empty = |side: &Side| DataFrame::empty_with_schema(&side.schema);
            params.join(
                &empty(&params.left),
                &empty(&params.right),
                params.args.clone(),
            )?;
            options.check_sortedness = false;
        }

        let mut partitions = partitions.into_iter().peekable();
        while partitions.peek().is_some() {
            // Join as many partitions together as fit in the working memory, at least one.
            let mut batch = Vec::new();
            let mut batch_work = 0;
            while let Some(partition) = partitions.next_if(|(_, (left, right))| {
                let work = 3 * left.bytes() + 2 * right.bytes();
                batch_work += work;
                batch_work == work || batch_work <= MAX_WORK_BYTES
            }) {
                batch.push(partition);
            }
            RAYON.install(|| {
                batch.into_par_iter().try_for_each(|(p, (left, right))| {
                    let new = params.join_partition(left, right, args.clone())?;
                    results.insert(p, &new, None);
                    PolarsResult::Ok(())
                })
            })?;
        }
        Ok(State::Results {
            results,
            next: AtomicU64::new(0),
        })
    }
}

enum State {
    Sink(Sink),
    /// The result for small inputs.
    Source(InMemorySourceNode),
    Results {
        results: ResultsInOrder,
        /// The next range of rows to output.
        next: AtomicU64,
    },
    Done,
}

pub struct PartitionedAsOfJoinNode {
    params: Params,
    state: State,
}

impl PartitionedAsOfJoinNode {
    pub fn new(
        [left_schema, right_schema]: [SchemaRef; 2],
        [left_on, right_on]: [PlSmallStr; 2],
        right_names: &PlIndexSet<PlSmallStr>,
        args: JoinArgs,
        output_schema: &Schema,
        num_pipelines: usize,
    ) -> Self {
        const MIN_BYTES: &str = "POLARS_PARTITIONED_JOIN_MIN_BYTES";
        let min_bytes = match std::env::var(MIN_BYTES) {
            Ok(v) => (v.parse()).unwrap_or_else(|_| panic!("invalid value for {MIN_BYTES}: {v}")),
            Err(_) => DEFAULT_MIN_BYTES,
        };
        let JoinType::AsOf(options) = &args.how else {
            unreachable!()
        };
        let left_by = options.left_by.clone().expect("the join has `by` columns");
        let right_by = options.right_by.clone().expect("the join has `by` columns");
        let (kept, new) =
            (output_schema.iter_names_cloned()).partition(|name| !right_names.contains(name));
        let num_partitions = default_num_partitions(num_pipelines);
        Self {
            params: Params {
                left: Side::new(left_schema, left_on, left_by),
                right: Side::new(right_schema, right_on, right_by),
                args,
                kept,
                new,
                partitioner: HashPartitioner::new(num_partitions, 0),
                random_state: PlRandomState::default(),
                min_bytes,
            },
            state: State::Sink(Sink::new(num_partitions)),
        }
    }
}

impl ComputeNode for PartitionedAsOfJoinNode {
    fn name(&self) -> &str {
        "partitioned-asof-join"
    }

    fn update_state(
        &mut self,
        recv: &mut [PortState],
        send: &mut [PortState],
        state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        assert!(recv.len() == 2 && send.len() == 1);

        // State transitions.
        match &self.state {
            // If the output doesn't want any more data, transition to being done.
            _ if send[0] == PortState::Done => self.state = State::Done,
            State::Sink(_) if recv.iter().all(|port| *port == PortState::Done) => {
                let State::Sink(sink) = std::mem::replace(&mut self.state, State::Done) else {
                    unreachable!()
                };
                self.state = sink.finish(&self.params)?;
            },
            State::Results { results, next }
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
        match &self.state {
            State::Sink(_) => {
                for port in recv {
                    if *port != PortState::Done {
                        *port = PortState::Ready;
                    }
                }
                send[0] = PortState::Blocked;
            },
            State::Source(_) | State::Results { .. } => {
                recv.fill(PortState::Done);
                send[0] = PortState::Ready;
            },
            State::Done => {
                recv.fill(PortState::Done);
                send[0] = PortState::Done;
            },
        }
        Ok(())
    }

    fn memory_usage(&self) -> NodeMemoryUsage {
        match &self.state {
            State::Sink(_) => NodeMemoryUsage::Accumulating,
            State::Source(source) => source.memory_usage(),
            State::Results { .. } => NodeMemoryUsage::Draining,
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
        assert!(recv_ports.len() == 2 && send_ports.len() == 1);
        let params = &self.params;
        match &mut self.state {
            State::Sink(sink) => {
                assert!(send_ports[0].is_none());
                let sink = &*sink;
                for (side, port) in recv_ports.iter_mut().enumerate() {
                    let receivers = port.take().map(|port| port.parallel());
                    for mut recv in receivers.into_iter().flatten() {
                        join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                            let mut whole = Vec::new();
                            while let Ok(mut morsel) = recv.recv().await {
                                morsel.take_consume_token();
                                let seq = morsel.seq();
                                let df = morsel.into_df().await;
                                let size = df.estimated_size(false) as u64;
                                whole.push((seq, df));
                                let bytes = sink.bytes.fetch_add(size, Ordering::Relaxed) + size;
                                if bytes > params.min_bytes {
                                    for (seq, df) in whole.drain(..) {
                                        sink.insert(side, seq, df, params)?;
                                    }
                                }
                            }
                            sink.whole[side].lock().append(&mut whole);
                            Ok(())
                        }));
                    }
                }
            },
            State::Results { results, next } => {
                assert!(recv_ports.iter().all(|port| port.is_none()));
                let results = &*results;
                let senders = send_ports[0].take().unwrap().parallel();
                let limit = InFlightLimit::default_size(senders.len());
                spawn_in_memory_senders(
                    scope,
                    senders,
                    next,
                    MorselSeq::default(),
                    limit,
                    move |range| async move {
                        if range >= results.num_ranges() as u64 {
                            return Ok(None);
                        }
                        let frames = results.take(range as usize);
                        Ok(Some(accumulate_dataframes_vertical_unchecked(frames)))
                    },
                    join_handles,
                );
            },
            State::Source(source) => {
                source.spawn(scope, &mut [], send_ports, state, join_handles);
            },
            State::Done => unreachable!(),
        }
    }
}
