use std::borrow::Cow;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use polars_async::executor::TaskMetricAggregator;
use polars_async::primitives::wait_group::WaitGroup;
use polars_core::prelude::*;
use polars_core::runtime::RAYON;
use polars_core::schema::Schema;
use polars_core::utils::accumulate_dataframes_vertical_unchecked;
use polars_expr::groups::{Grouper, new_hash_grouper};
use polars_expr::hash_keys::{HashKeys, KeyEncoder};
use polars_expr::reduce::GroupedReduction;
use polars_ooc::{
    CompressedFrame, MostRecentSpillContext, ParameterFreeSpillContext, SpillFrame, memory_manager,
};
use polars_utils::IdxSize;
use polars_utils::aliases::PlRandomState;
use polars_utils::cardinality_sketch::CardinalitySketch;
use polars_utils::hashing::HashPartitioner;
use polars_utils::pl_str::PlSmallStr;
use rayon::prelude::*;

use super::compute_node_prelude::*;
use crate::hash_shuffle::split::SplitRows;
use crate::morsel::{MorselSeq, SourceToken};

/// The number of hash partitions per pipeline.
const PARTITIONS_PER_PIPELINE: usize = 16;
/// The number of a partition fits in one byte.
const MAX_PARTITIONS: usize = 1 << 8;

/// Up to this many estimated groups, every pipeline reduces its morsels as they arrive and the
/// results are merged.
const MAX_LOCAL_GROUPS: usize = 1 << 16;

/// The hash partitions are reduced over blocks of about this many rows per partition.
const ROWS_PER_PARTITION_PER_BLOCK: usize = 4096;

/// A window that reduces one input column to one value per partition.
pub struct ScalarWindow {
    /// The name of the window column in the output.
    pub name: PlSmallStr,
    /// The input column the reduction reads.
    pub input: PlSmallStr,
    pub reduction: Box<dyn GroupedReduction>,
}

pub struct ScalarWindowParams {
    pub windows: Vec<ScalarWindow>,
    /// The partition keys and the columns the reductions read.
    pub read_schema: Arc<Schema>,
    /// Encodes the partition keys.
    pub key_encoder: KeyEncoder,
    /// Some or all columns of the input and of the windows, in this order.
    pub output_schema: Arc<Schema>,
    /// The input columns that are output.
    pub output_columns: Vec<PlSmallStr>,
    /// The input columns that are output or that the reductions read.
    pub input_columns: Vec<PlSmallStr>,
}

/// Evaluates scalar windows that share one partitioning. Every pipeline reduces its morsels as
/// they arrive, and keeps the group of each row and the columns that are output. Then the morsels
/// are output again with the reduced value of their group appended.
///
/// Once there are too many groups for that, the pipelines also keep the partition keys and the
/// columns that the windows read. These morsels are reduced after the last one has arrived, per
/// hash partition.
///
/// The columns can be spilled until they are output. So can the partition keys if there is a memory
/// budget; else they stay in memory until the reduction is done, to hash them only once. The group
/// of every row stays in memory until its morsel is output, and the groups and their reduced values
/// until all morsels are output.
pub struct ScalarWindowNode {
    params: Arc<ScalarWindowParams>,
    /// If there is a memory budget, a block of the partitioned reduction loads at most this many
    /// bytes of input morsels, or one morsel.
    max_block_bytes: Option<usize>,
    spill_ctx: MostRecentSpillContext,
    state: ScalarWindowState,
}

enum ScalarWindowState {
    Sink {
        builders: Vec<LocalBuilder>,
        partitioner: HashPartitioner,
        random_state: PlRandomState,
        group_count: GroupCount,
    },
    Replay(Replay),
    Done,
}

/// Estimates whether the pipelines have seen too many groups to reduce on their own.
#[derive(Default)]
struct GroupCount {
    sketch: Mutex<CardinalitySketch>,
    too_many: AtomicBool,
}

impl GroupCount {
    fn add(&self, sketch: &CardinalitySketch) {
        let mut all = self.sketch.lock().unwrap();
        all.combine(sketch);
        if all.estimate() > MAX_LOCAL_GROUPS {
            self.too_many.store(true, Ordering::Relaxed);
        }
    }

    fn too_many(&self) -> bool {
        self.too_many.load(Ordering::Relaxed)
    }
}

/// The morsels that a pipeline reduced as they arrived.
struct LocalReduction {
    reducer: Reducer,
    morsels: Vec<(MorselSeq, ReplayMorsel)>,
    /// The numbers from zero up to the height of the largest morsel.
    all_rows: Vec<IdxSize>,
}

impl LocalReduction {
    fn new(params: &ScalarWindowParams) -> Self {
        Self {
            reducer: Reducer::new(params, 0),
            morsels: Vec::new(),
            all_rows: Vec::new(),
        }
    }

    async fn push<C: ParameterFreeSpillContext>(
        &mut self,
        mut morsel: Morsel,
        builder: usize,
        params: &ScalarWindowParams,
        random_state: &PlRandomState,
        group_count: &GroupCount,
        spill_ctx: &C,
    ) -> PolarsResult<()> {
        morsel.take_consume_token();
        let seq = morsel.seq();
        let mut df = morsel.into_df().await;
        rechunk_read_columns(&mut df, &params.read_schema);
        let keys = df.select(params.key_encoder.schema().iter_names())?;
        let hash_keys = (params.key_encoder).hash_keys(&keys, random_state.clone(), true);
        let mut sketch = CardinalitySketch::new();
        hash_keys.sketch_cardinality(&mut sketch);
        group_count.add(&sketch);

        let height = df.height();
        let known_rows = self.all_rows.len();
        self.all_rows
            .extend(known_rows as IdxSize..height as IdxSize);
        let inputs = window_inputs(params, &df)?;
        let mut groups = Vec::with_capacity(height);
        // SAFETY: the rows are in-bounds of this morsel and its keys.
        unsafe {
            (self.reducer).update(
                &inputs,
                &hash_keys,
                &self.all_rows[..height],
                seq,
                &mut groups,
            )?
        };
        drop((inputs, hash_keys, keys));

        let groups = if self.reducer.grouper.num_groups() as usize <= 1 << 16 {
            RowGroups::Local16(builder, groups.into_iter().map(|g| g as u16).collect())
        } else {
            RowGroups::Local(builder, groups)
        };
        let frame = if params.output_columns.is_empty() {
            None
        } else {
            let df = df.select(params.output_columns.iter().cloned())?;
            Some(SpillFrame::new(df, spill_ctx).await)
        };
        self.morsels.push((seq, ReplayMorsel { frame, groups }));
        Ok(())
    }
}

struct LocalBuilder {
    local: LocalReduction,
    /// The morsels that arrived after there were too many groups.
    input: PartitionedMorsels,
    sketch_per_p: Vec<CardinalitySketch>,
}

/// An input morsel, with its rows divided into hash partitions.
struct PartitionedMorsel {
    seq: MorselSeq,
    height: usize,
    /// The columns that are output or read. `None` once they are not needed any more.
    frame: Option<SpillFrame>,
    /// The hashed keys, unless the frame has the columns of the keys.
    hash_keys: Option<HashKeys>,
    /// The estimated size of the frame, only if there is a memory budget.
    bytes: usize,
    /// The partition of every row, and the number of rows in every partition.
    partition_of_row: Vec<u8>,
    rows_per_p: Vec<IdxSize>,
}

impl PartitionedMorsel {
    fn split(&self) -> SplitRows {
        // SAFETY: the counts are those of these partitions.
        unsafe {
            SplitRows::from_counts(&self.rows_per_p, self.height, |row| {
                self.partition_of_row[row] as IdxSize
            })
        }
    }
}

/// The input morsels of one pipeline.
struct PartitionedMorsels {
    morsels: Vec<PartitionedMorsel>,
    has_budget: bool,
    /// The rows of every partition of one morsel.
    idxs_per_p: Vec<Vec<IdxSize>>,
}

impl PartitionedMorsels {
    pub fn new(num_partitions: usize, has_budget: bool) -> Self {
        Self {
            morsels: Vec::new(),
            has_budget,
            idxs_per_p: vec![Vec::new(); num_partitions],
        }
    }

    /// Splits the rows of `morsel` into partitions on the hash of its keys and keeps it as a
    /// spillable frame.
    async fn push<C: ParameterFreeSpillContext>(
        &mut self,
        mut morsel: Morsel,
        params: &ScalarWindowParams,
        partitioner: &HashPartitioner,
        random_state: &PlRandomState,
        sketches: &mut [CardinalitySketch],
        spill_ctx: &C,
    ) -> PolarsResult<()> {
        morsel.take_consume_token();
        let seq = morsel.seq();
        let mut df = morsel.into_df().await;
        let height = df.height();
        rechunk_read_columns(&mut df, &params.read_schema);
        let keys = df.select(params.key_encoder.schema().iter_names())?;
        let hash_keys = (params.key_encoder).hash_keys(&keys, random_state.clone(), true);
        self.idxs_per_p.iter_mut().for_each(Vec::clear);
        hash_keys.gen_idxs_per_partition(partitioner, &mut self.idxs_per_p, sketches, None, true);
        drop(keys);
        let mut partition_of_row = vec![0; height];
        for (p, rows) in self.idxs_per_p.iter().enumerate() {
            for row in rows {
                partition_of_row[*row as usize] = p as u8;
            }
        }
        let rows_per_p = self.idxs_per_p.iter().map(|rows| rows.len() as IdxSize);

        // There is at least one column that a window reads, so the frame has the height.
        let mut columns: PlIndexSet<_> = params.input_columns.iter().cloned().collect();
        if self.has_budget {
            columns.extend(params.read_schema.iter_names_cloned());
        }
        let df = df.select(columns)?;
        self.morsels.push(PartitionedMorsel {
            seq,
            height,
            hash_keys: (!self.has_budget).then_some(hash_keys),
            bytes: if self.has_budget {
                df.estimated_size(false)
            } else {
                0
            },
            frame: Some(SpillFrame::new(df, spill_ctx).await),
            partition_of_row,
            rows_per_p: rows_per_p.collect(),
        });
        Ok(())
    }
}

/// Reading rows by index needs single-chunk columns.
fn rechunk_read_columns(df: &mut DataFrame, read_schema: &Schema) {
    // SAFETY: the lengths and names of the columns do not change.
    let columns = unsafe { df.columns_mut_retain_schema() };
    for c in columns
        .iter_mut()
        .filter(|c| c.n_chunks() > 1 && read_schema.contains(c.name()))
    {
        *c = c.rechunk();
    }
}

impl ScalarWindowNode {
    pub fn new(
        params: Arc<ScalarWindowParams>,
        num_pipelines: usize,
        task_metrics: Option<Arc<TaskMetricAggregator>>,
    ) -> Self {
        let num_partitions = (num_pipelines * PARTITIONS_PER_PIPELINE).min(MAX_PARTITIONS);
        let budget = polars_config::config().ooc_memory_budget_bytes();
        let max_block_bytes = (budget != u64::MAX).then_some((budget / 8) as usize);
        let builders = (0..num_pipelines)
            .map(|_| LocalBuilder {
                local: LocalReduction::new(&params),
                input: PartitionedMorsels::new(num_partitions, max_block_bytes.is_some()),
                sketch_per_p: vec![CardinalitySketch::new(); num_partitions],
            })
            .collect();
        Self {
            params,
            max_block_bytes,
            spill_ctx: MostRecentSpillContext::new("scalar-window".into(), task_metrics),
            state: ScalarWindowState::Sink {
                builders,
                partitioner: HashPartitioner::new(num_partitions, 0),
                random_state: PlRandomState::default(),
                group_count: GroupCount::default(),
            },
        }
    }
}

impl ComputeNode for ScalarWindowNode {
    fn name(&self) -> &str {
        "scalar-window"
    }

    fn update_state(
        &mut self,
        recv: &mut [PortState],
        send: &mut [PortState],
        _state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        assert!(recv.len() == 1 && send.len() == 1);

        if send[0] == PortState::Done {
            self.state = ScalarWindowState::Done;
        }

        if let ScalarWindowState::Sink {
            builders,
            partitioner,
            random_state,
            group_count,
        } = &mut self.state
            && recv[0] == PortState::Done
        {
            let builders = std::mem::take(builders);
            let replay = Replay::new(
                &self.params,
                builders,
                partitioner,
                random_state,
                group_count,
                self.max_block_bytes,
            )?;
            self.state = ScalarWindowState::Replay(replay);
        }

        match &mut self.state {
            ScalarWindowState::Sink { .. } => {
                if recv[0] != PortState::Done {
                    recv[0] = PortState::Ready;
                }
                send[0] = PortState::Blocked;
            },
            ScalarWindowState::Replay(replay) => {
                recv[0] = PortState::Done;
                if replay.is_exhausted() {
                    send[0] = PortState::Done;
                    self.state = ScalarWindowState::Done;
                } else {
                    send[0] = PortState::Ready;
                }
            },
            ScalarWindowState::Done => {
                recv[0] = PortState::Done;
                send[0] = PortState::Done;
            },
        }
        Ok(())
    }

    fn memory_usage(&self) -> NodeMemoryUsage {
        match self.state {
            ScalarWindowState::Sink { .. } => NodeMemoryUsage::Accumulating,
            ScalarWindowState::Replay(_) => NodeMemoryUsage::Draining,
            ScalarWindowState::Done => NodeMemoryUsage::Bounded,
        }
    }

    fn spawn<'env, 's>(
        &'env mut self,
        scope: &'s TaskScope<'s, 'env>,
        recv_ports: &mut [Option<RecvPort<'_>>],
        send_ports: &mut [Option<SendPort<'_>>],
        _state: &'s StreamingExecutionState,
        join_handles: &mut Vec<JoinHandle<PolarsResult<()>>>,
    ) {
        assert!(recv_ports.len() == 1 && send_ports.len() == 1);
        match &mut self.state {
            ScalarWindowState::Sink {
                builders,
                partitioner,
                random_state,
                group_count,
            } => {
                assert!(send_ports[0].is_none());
                let receivers = recv_ports[0].take().unwrap().parallel();
                let params = &*self.params;
                let partitioner = &*partitioner;
                let random_state = &*random_state;
                let group_count = &*group_count;
                let spill_ctx = &self.spill_ctx;

                for ((i, builder), mut recv) in builders.iter_mut().enumerate().zip(receivers) {
                    join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                        while let Ok(morsel) = recv.recv().await {
                            if !group_count.too_many() {
                                builder
                                    .local
                                    .push(morsel, i, params, random_state, group_count, spill_ctx)
                                    .await?;
                                continue;
                            }
                            builder
                                .input
                                .push(
                                    morsel,
                                    params,
                                    partitioner,
                                    random_state,
                                    &mut builder.sketch_per_p,
                                    spill_ctx,
                                )
                                .await?;
                        }
                        Ok(())
                    }));
                }
            },
            ScalarWindowState::Replay(replay) => {
                assert!(recv_ports[0].is_none());
                let senders = send_ports[0].take().unwrap().parallel();
                let replay = &*replay;
                let source_token = SourceToken::new();
                for mut send in senders {
                    let source_token = source_token.clone();
                    join_handles.push(scope.spawn_task(TaskPriority::Low, async move {
                        let wait_group = WaitGroup::default();
                        loop {
                            let Some((seq, df)) = replay.next_morsel().await? else {
                                break;
                            };
                            let mut morsel =
                                Morsel::new_unregistered(df, seq, source_token.clone());
                            morsel.set_consume_token(wait_group.token());
                            if send.send(morsel).await.is_err() {
                                break;
                            }
                            wait_group.wait().await;
                            memory_manager().spill().await;
                            if source_token.stop_requested() {
                                break;
                            }
                        }
                        Ok(())
                    }));
                }
            },
            ScalarWindowState::Done => unreachable!(),
        }
    }
}

/// The reduced input, from which the morsels are output again.
struct Replay {
    params: Arc<ScalarWindowParams>,
    /// The input morsels in input order. Each is taken once.
    morsels: Vec<Mutex<Option<ReplayMorsel>>>,
    groups: MergedGroups,
    /// The reduced value of each group for every window that is output.
    values: Vec<Column>,
    next: AtomicUsize,
}

struct ReplayMorsel {
    /// The columns that are output and possibly others, or `None` if no input column is output.
    frame: Option<SpillFrame>,
    groups: RowGroups,
}

/// The group of each row of a morsel.
enum RowGroups {
    /// An index into the groups that the pipeline of this builder reduced.
    Local16(usize, Vec<u16>),
    Local(usize, Vec<IdxSize>),
    /// The partition, and the number of the group among those of the partition.
    Partitioned(Vec<u8>, CompressedFrame),
}

/// Where the groups of a pipeline or a partition are among all groups.
struct MergedGroups {
    /// For every builder, the group of each group that its pipeline reduced.
    group_of_local_group: Vec<Vec<IdxSize>>,
    /// The first group of every partition.
    partition_offsets: Vec<IdxSize>,
}

impl RowGroups {
    /// The groups as indices into the values.
    fn into_merged(self, merged: &MergedGroups) -> Vec<IdxSize> {
        let group_of_local_group = &merged.group_of_local_group;
        match self {
            Self::Local16(builder, groups) => {
                let merged = &group_of_local_group[builder];
                groups.into_iter().map(|g| merged[g as usize]).collect()
            },
            Self::Local(builder, mut groups) => {
                let merged = &group_of_local_group[builder];
                groups.iter_mut().for_each(|g| *g = merged[*g as usize]);
                groups
            },
            Self::Partitioned(partitions, groups) => {
                let groups = groups.decompress_column_at(0);
                let groups = groups.idx().unwrap().downcast_as_array().values().iter();
                let offsets = &merged.partition_offsets;
                let rows = partitions.into_iter().zip(groups);
                rows.map(|(p, group)| offsets[p as usize] + group).collect()
            },
        }
    }
}

impl Replay {
    fn new(
        params: &Arc<ScalarWindowParams>,
        mut builders: Vec<LocalBuilder>,
        partitioner: &HashPartitioner,
        random_state: &PlRandomState,
        group_count: &GroupCount,
        max_block_bytes: Option<usize>,
    ) -> PolarsResult<Self> {
        let estimated_groups = group_count.sketch.lock().unwrap().estimate();
        let local = !group_count.too_many();
        if polars_config::config().verbose() {
            let how = if local {
                "per pipeline"
            } else {
                "per hash partition"
            };
            let more = if local { "" } else { " or more" };
            eprintln!("[scalar-window]: reduce {how} (estimated groups: {estimated_groups}{more})");
        }
        let Reduced {
            morsel_groups,
            groups,
            values,
        } = if local {
            merge_locals(params, &builders, estimated_groups, random_state)?
        } else {
            reduce_partitions(
                params,
                &mut builders,
                partitioner,
                random_state,
                max_block_bytes,
            )?
        };

        let mut morsels = Vec::new();
        for (builder, morsel_groups) in builders.into_iter().zip(morsel_groups) {
            morsels.extend(builder.local.morsels);
            let partitioned = builder.input.morsels.into_iter().zip(morsel_groups);
            morsels.extend(partitioned.map(|(morsel, groups)| {
                let groups = RowGroups::Partitioned(morsel.partition_of_row, groups);
                let frame = morsel.frame;
                (morsel.seq, ReplayMorsel { frame, groups })
            }));
        }
        morsels.sort_by_key(|(seq, _)| *seq);
        let morsels = morsels
            .into_iter()
            .map(|(_, morsel)| Mutex::new(Some(morsel)))
            .collect();

        let values = values.into_columns().into_iter();
        Ok(Self {
            params: params.clone(),
            morsels,
            groups,
            values: values
                .filter(|values| params.output_schema.contains(values.name()))
                .collect(),
            next: AtomicUsize::new(0),
        })
    }

    fn is_exhausted(&self) -> bool {
        self.next.load(Ordering::Relaxed) >= self.morsels.len().max(1)
    }

    /// Takes the next input morsel and appends the window columns.
    async fn next_morsel(&self) -> PolarsResult<Option<(MorselSeq, DataFrame)>> {
        let n = self.next.fetch_add(1, Ordering::Relaxed);
        let seq = MorselSeq::new(n as u64);
        if self.morsels.is_empty() {
            let df = DataFrame::empty_with_schema(&self.params.output_schema);
            return Ok((n == 0).then_some((seq, df)));
        }
        let Some(morsel) = self.morsels.get(n) else {
            return Ok(None);
        };
        let ReplayMorsel { frame, groups } = morsel.lock().unwrap().take().unwrap();

        let groups = groups.into_merged(&self.groups);
        let columns = self
            .values
            .iter()
            // SAFETY: the groups of the rows are below the number of groups.
            .map(|values| unsafe { values.take_slice_unchecked(&groups) })
            .collect::<Vec<_>>();
        let Some(frame) = frame else {
            return Ok(Some((seq, DataFrame::new(groups.len(), columns)?)));
        };
        drop(groups);
        let mut df = frame.into_df().await;
        if df.width() > self.params.output_columns.len() {
            df = df.select(self.params.output_columns.iter().cloned())?;
        }
        // SAFETY: the window columns have the height of the morsel and new names.
        unsafe { df.hstack_mut_unchecked(&columns) };
        Ok(Some((seq, df)))
    }
}

/// The number of the group of every row of `builders[b].input.morsels[i]` among the groups of its
/// partition, as `groups[b][i]`.
type MorselGroups = Vec<Vec<CompressedFrame>>;

struct Reduced {
    morsel_groups: MorselGroups,
    groups: MergedGroups,
    /// The reduced value of every group, with one column per window.
    values: DataFrame,
}

/// A grouper and the reductions of its groups.
struct Reducer {
    grouper: Box<dyn Grouper>,
    reductions: Vec<Box<dyn GroupedReduction>>,
}

impl Reducer {
    fn new(params: &ScalarWindowParams, estimated_groups: usize) -> Self {
        let mut grouper = new_hash_grouper(&params.key_encoder);
        grouper.reserve(estimated_groups);
        let reductions = params
            .windows
            .iter()
            .map(|window| {
                let mut reduction = window.reduction.new_empty();
                reduction.reserve(estimated_groups);
                reduction
            })
            .collect();
        Self {
            grouper,
            reductions,
        }
    }

    /// Adds rows `rows` of a morsel with window inputs `inputs` and pushes the group of each row
    /// to `group_ids`.
    ///
    /// # Safety
    /// The rows must be in-bounds of `inputs` and of `hash_keys`, the keys of the morsel.
    unsafe fn update(
        &mut self,
        inputs: &[Column],
        hash_keys: &HashKeys,
        rows: &[IdxSize],
        seq: MorselSeq,
        group_ids: &mut Vec<IdxSize>,
    ) -> PolarsResult<()> {
        let start = group_ids.len();
        unsafe {
            self.grouper
                .insert_keys_subset(hash_keys, rows, Some(group_ids))
        };
        let num_groups = self.grouper.num_groups();
        for (input, reduction) in inputs.iter().zip(&mut self.reductions) {
            reduction.resize(num_groups);
            // SAFETY: the group ids are below `num_groups`.
            unsafe {
                reduction.update_groups_subset(&[input], rows, &group_ids[start..], seq.to_u64())?
            };
        }
        Ok(())
    }

    /// Adds the groups `local_groups` of `local`, which have the keys `hash_keys`, and returns
    /// their groups in this reducer.
    ///
    /// # Safety
    /// The local groups must be in-bounds of `local` and of `hash_keys`.
    unsafe fn merge(
        &mut self,
        local: &Reducer,
        hash_keys: &HashKeys,
        local_groups: &[IdxSize],
    ) -> PolarsResult<Vec<IdxSize>> {
        let mut groups = Vec::with_capacity(local_groups.len());
        unsafe {
            self.grouper
                .insert_keys_subset(hash_keys, local_groups, Some(&mut groups))
        };
        for (reduction, local_reduction) in self.reductions.iter_mut().zip(&local.reductions) {
            reduction.resize(self.grouper.num_groups());
            unsafe { reduction.combine_subset(&**local_reduction, local_groups, &groups)? };
        }
        Ok(groups)
    }

    /// The keys of all groups.
    fn hash_keys(&self, params: &ScalarWindowParams, random_state: &PlRandomState) -> HashKeys {
        let keys = params.key_encoder.get_keys_in_group_order(&*self.grouper);
        (params.key_encoder).hash_keys(&keys, random_state.clone(), true)
    }

    /// The reduced value of every group, with one column per window.
    fn finalize(mut self, params: &ScalarWindowParams) -> PolarsResult<DataFrame> {
        let num_groups = self.grouper.num_groups();
        let columns = params
            .windows
            .iter()
            .zip(&mut self.reductions)
            .map(|(window, reduction)| {
                reduction.resize(num_groups);
                Ok(reduction
                    .finalize()?
                    .with_name(window.name.clone())
                    .into_column())
            })
            .collect::<PolarsResult<_>>()?;
        DataFrame::new(num_groups as usize, columns)
    }
}

/// The input column of every window in `df`, with scalar columns materialized in a copy.
fn window_inputs(params: &ScalarWindowParams, df: &DataFrame) -> PolarsResult<Vec<Column>> {
    params
        .windows
        .iter()
        .map(|window| {
            Ok(match df.column(&window.input)? {
                Column::Scalar(s) => s.clone().take_materialized_series().into_column(),
                c => c.clone(),
            })
        })
        .collect()
}

/// Reduces every hash partition on its own, starting with what the pipelines have reduced. All
/// partitions read a block of morsels while it is loaded, so every morsel is loaded once.
fn reduce_partitions(
    params: &ScalarWindowParams,
    builders: &mut [LocalBuilder],
    partitioner: &HashPartitioner,
    random_state: &PlRandomState,
    max_block_bytes: Option<usize>,
) -> PolarsResult<Reduced> {
    /// The groups that a pipeline has reduced.
    struct LocalGroups {
        hash_keys: HashKeys,
        idxs_per_p: Vec<Vec<IdxSize>>,
        sketch_per_p: Vec<CardinalitySketch>,
    }

    struct Partition {
        reducer: Reducer,
        /// The group of each row of the current block in this partition, one morsel after the other.
        group_ids: Vec<IdxSize>,
        /// The group of each group in `locals[b].idxs_per_p[p]`, as `local_group_ids[b]`.
        local_group_ids: Vec<Vec<IdxSize>>,
    }

    let num_partitions = partitioner.num_partitions();
    let locals = RAYON.install(|| {
        builders
            .par_iter()
            .map(|builder| {
                let hash_keys = builder.local.reducer.hash_keys(params, random_state);
                let mut idxs_per_p = vec![Vec::new(); num_partitions];
                let mut sketch_per_p = builder.sketch_per_p.clone();
                hash_keys.gen_idxs_per_partition(
                    partitioner,
                    &mut idxs_per_p,
                    &mut sketch_per_p,
                    None,
                    true,
                );
                LocalGroups {
                    hash_keys,
                    idxs_per_p,
                    sketch_per_p,
                }
            })
            .collect::<Vec<_>>()
    });
    // In the order of the input, as far as possible.
    let mut merge_order = (0..builders.len()).collect::<Vec<_>>();
    merge_order.sort_by_key(|b| builders[*b].local.morsels.first().map(|(seq, _)| *seq));

    let mut partitions = RAYON.install(|| {
        (0..num_partitions)
            .into_par_iter()
            .map(|p| {
                let mut sketch = CardinalitySketch::new();
                for local in &locals {
                    sketch.combine(&local.sketch_per_p[p]);
                }
                let mut reducer = Reducer::new(params, sketch.estimate() * 5 / 4);
                let mut local_group_ids = vec![Vec::new(); locals.len()];
                for b in &merge_order {
                    let local = &locals[*b];
                    // SAFETY: the indices were generated from the keys of the local groups.
                    local_group_ids[*b] = unsafe {
                        reducer.merge(
                            &builders[*b].local.reducer,
                            &local.hash_keys,
                            &local.idxs_per_p[p],
                        )?
                    };
                }
                Ok(Partition {
                    reducer,
                    group_ids: Vec::new(),
                    local_group_ids,
                })
            })
            .collect::<PolarsResult<Vec<_>>>()
    })?;

    // Visit the morsels in input order, the order in which they are also output.
    let mut morsels = builders
        .iter()
        .enumerate()
        .flat_map(|(b, builder)| (0..builder.input.morsels.len()).map(move |i| (b, i)))
        .collect::<Vec<_>>();
    morsels.sort_by_key(|(b, i)| builders[*b].input.morsels[*i].seq);
    // The groups of a builder are pushed in the order of its morsels.
    debug_assert!(
        builders
            .iter()
            .all(|builder| builder.input.morsels.is_sorted_by_key(|morsel| morsel.seq))
    );
    let mut morsel_groups = MorselGroups::new();
    morsel_groups.resize_with(builders.len(), Vec::new);
    let block_rows = num_partitions * ROWS_PER_PARTITION_PER_BLOCK;
    let mut block_start = 0;
    let mut num_blocks = 0;
    while block_start < morsels.len() {
        let mut block_end = block_start;
        let mut rows_in_block = 0;
        let mut bytes_in_block = 0;
        while block_end < morsels.len() && rows_in_block < block_rows {
            let (b, i) = morsels[block_end];
            let morsel = &builders[b].input.morsels[i];
            if let Some(max_block_bytes) = max_block_bytes {
                if block_end > block_start && bytes_in_block + morsel.bytes > max_block_bytes {
                    break;
                }
                bytes_in_block += morsel.bytes;
            }
            rows_in_block += morsel.height;
            block_end += 1;
        }
        let block = &morsels[block_start..block_end];

        let block_groups = RAYON.install(|| {
            let inputs = block
                .par_iter()
                .map(|(b, i)| {
                    let morsel = &builders[*b].input.morsels[*i];
                    let df = morsel.frame.as_ref().unwrap().get_blocking();
                    let hash_keys = match &morsel.hash_keys {
                        Some(hash_keys) => Cow::Borrowed(hash_keys),
                        None => {
                            let mut keys = df.select(params.key_encoder.schema().iter_names())?;
                            rechunk_read_columns(&mut keys, &params.read_schema);
                            let random_state = random_state.clone();
                            let encoder = &params.key_encoder;
                            Cow::Owned(encoder.hash_keys(&keys, random_state, true))
                        },
                    };
                    let rows = morsel.split();
                    Ok((morsel.seq, window_inputs(params, &df)?, hash_keys, rows))
                })
                .collect::<PolarsResult<Vec<_>>>()?;
            partitions
                .par_iter_mut()
                .enumerate()
                .try_for_each(|(p, partition)| {
                    partition.group_ids.clear();
                    for (seq, inputs, hash_keys, rows) in &inputs {
                        let rows = rows.partition(p);
                        if rows.is_empty() {
                            continue;
                        }
                        let group_ids = &mut partition.group_ids;
                        // SAFETY: the rows were generated from this morsel and its keys.
                        unsafe {
                            (partition.reducer).update(inputs, hash_keys, rows, *seq, group_ids)?
                        };
                    }
                    PolarsResult::Ok(())
                })?;

            // Where the rows of each morsel start among those of the block in each partition.
            let mut next = vec![0; num_partitions];
            let starts = inputs.iter().map(|(.., rows)| {
                let starts = next.clone();
                for (p, next) in next.iter_mut().enumerate() {
                    *next += rows.partition(p).len();
                }
                starts
            });
            let starts = starts.collect::<Vec<_>>();
            let group_ids = inputs.par_iter().zip(starts).map(|((.., rows), starts)| {
                let mut groups = vec![0 as IdxSize; rows.len()];
                for ((p, start), partition) in starts.into_iter().enumerate().zip(&partitions) {
                    let group_ids = &partition.group_ids[start..];
                    for (row, group) in rows.partition(p).iter().zip(group_ids) {
                        // SAFETY: the rows are those of this morsel, and each is in one partition.
                        unsafe { *groups.get_unchecked_mut(*row as usize) = *group };
                    }
                }
                let groups = IdxCa::from_vec(PlSmallStr::EMPTY, groups).into_column();
                CompressedFrame::new(&groups.into_frame())
            });
            PolarsResult::Ok(group_ids.collect::<Vec<_>>())
        })?;
        for ((b, i), groups) in block.iter().zip(block_groups) {
            morsel_groups[*b].push(groups);
            let morsel = &mut builders[*b].input.morsels[*i];
            morsel.hash_keys = None;
            if params.output_columns.is_empty() {
                morsel.frame = None;
            }
        }
        memory_manager().spill_blocking();
        block_start = block_end;
        num_blocks += 1;
    }
    if polars_config::config().verbose() {
        eprintln!(
            "[scalar-window]: reduced {} morsels in {num_blocks} blocks",
            morsels.len()
        );
    }

    let partitions = RAYON.install(|| {
        partitions
            .into_par_iter()
            .map(|partition| {
                let values = partition.reducer.finalize(params)?;
                Ok((values, partition.local_group_ids))
            })
            .collect::<PolarsResult<Vec<_>>>()
    })?;

    let mut partition_offsets = Vec::with_capacity(num_partitions);
    let mut num_groups = 0 as IdxSize;
    let mut values = Vec::with_capacity(num_partitions);
    let mut group_of_local_group = locals
        .iter()
        .map(|local| vec![0 as IdxSize; local.hash_keys.len()])
        .collect::<Vec<_>>();
    for (p, (partition_values, local_group_ids)) in partitions.into_iter().enumerate() {
        for (b, group_ids) in local_group_ids.into_iter().enumerate() {
            for (local_group, group) in locals[b].idxs_per_p[p].iter().zip(group_ids) {
                group_of_local_group[b][*local_group as usize] = num_groups + group;
            }
        }
        partition_offsets.push(num_groups);
        num_groups += partition_values.height() as IdxSize;
        values.push(partition_values);
    }
    let mut values = accumulate_dataframes_vertical_unchecked(values);
    values.rechunk_mut_par();

    Ok(Reduced {
        morsel_groups,
        groups: MergedGroups {
            group_of_local_group,
            partition_offsets,
        },
        values,
    })
}

/// Merges the groups that the pipelines have reduced.
fn merge_locals(
    params: &ScalarWindowParams,
    builders: &[LocalBuilder],
    estimated_groups: usize,
    random_state: &PlRandomState,
) -> PolarsResult<Reduced> {
    let mut merged = Reducer::new(params, estimated_groups);
    let group_of_local_group = builders
        .iter()
        .map(|builder| {
            debug_assert!(builder.input.morsels.is_empty());
            let local = &builder.local.reducer;
            let hash_keys = local.hash_keys(params, random_state);
            let local_groups = (0..local.grouper.num_groups()).collect::<Vec<_>>();
            // SAFETY: the local groups are the rows of `hash_keys`.
            unsafe { merged.merge(local, &hash_keys, &local_groups) }
        })
        .collect::<PolarsResult<_>>()?;
    Ok(Reduced {
        morsel_groups: builders.iter().map(|_| Vec::new()).collect(),
        groups: MergedGroups {
            group_of_local_group,
            partition_offsets: Vec::new(),
        },
        values: merged.finalize(params)?,
    })
}
