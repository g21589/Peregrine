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
use polars_ooc::{MostRecentSpillContext, ParameterFreeSpillContext, SpillFrame, memory_manager};
use polars_utils::IdxSize;
use polars_utils::aliases::PlRandomState;
use polars_utils::cardinality_sketch::CardinalitySketch;
use polars_utils::hashing::HashPartitioner;
use polars_utils::pl_str::PlSmallStr;
use rayon::prelude::*;

use super::compute_node_prelude::*;
use crate::morsel::{MorselSeq, SourceToken};

/// The number of hash partitions per pipeline.
const PARTITIONS_PER_PIPELINE: usize = 16;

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
    /// The hashed keys of `input.morsels[i]`, unless the morsels have the columns of the keys.
    hash_keys: Vec<HashKeys>,
    sketch_per_p: Vec<CardinalitySketch>,
}

/// The input morsels of one pipeline, with their rows split into hash partitions.
struct PartitionedMorsels {
    pub morsels: Vec<(MorselSeq, SpillFrame)>,
    has_budget: bool,
    /// The estimated size of each morsel, only if there is a memory budget.
    pub morsel_bytes: Vec<usize>,
    // The rows of morsels[i] in partition p are
    // idxs_per_p[p][offsets_per_p[i * num_partitions + p]..offsets_per_p[(i + 1) * num_partitions + p]].
    pub idxs_per_p: Vec<Vec<IdxSize>>,
    offsets_per_p: Vec<usize>,
}

impl PartitionedMorsels {
    pub fn new(num_partitions: usize, has_budget: bool) -> Self {
        Self {
            morsels: Vec::new(),
            has_budget,
            morsel_bytes: Vec::new(),
            idxs_per_p: vec![Vec::new(); num_partitions],
            offsets_per_p: vec![0; num_partitions],
        }
    }

    /// The range in `idxs_per_p[p]` of the rows of morsel `i` in partition `p`.
    pub fn partition_range(&self, i: usize, p: usize) -> std::ops::Range<usize> {
        let num_partitions = self.idxs_per_p.len();
        self.offsets_per_p[i * num_partitions + p]..self.offsets_per_p[(i + 1) * num_partitions + p]
    }

    /// Splits the rows of `morsel` into partitions on the hash of its keys and keeps it as a
    /// spillable frame. Returns the hashed keys if that does not have their columns.
    #[allow(clippy::too_many_arguments)]
    pub async fn push<C: ParameterFreeSpillContext>(
        &mut self,
        mut morsel: Morsel,
        params: &ScalarWindowParams,
        partitioner: &HashPartitioner,
        random_state: &PlRandomState,
        sketches: &mut [CardinalitySketch],
        spill_ctx: &C,
    ) -> PolarsResult<Option<HashKeys>> {
        morsel.take_consume_token();
        let seq = morsel.seq();
        let mut df = morsel.into_df().await;
        rechunk_read_columns(&mut df, &params.read_schema);
        let keys = df.select(params.key_encoder.schema().iter_names())?;
        let hash_keys = (params.key_encoder).hash_keys(&keys, random_state.clone(), true);
        hash_keys.gen_idxs_per_partition(partitioner, &mut self.idxs_per_p, sketches, None, true);
        self.offsets_per_p
            .extend(self.idxs_per_p.iter().map(|idxs| idxs.len()));
        drop(keys);

        // There is at least one column that a window reads, so the frame has the height.
        let mut columns: PlIndexSet<_> = params.input_columns.iter().cloned().collect();
        if self.has_budget {
            columns.extend(params.read_schema.iter_names_cloned());
        }
        let df = df.select(columns)?;
        if self.has_budget {
            self.morsel_bytes.push(df.estimated_size(false));
        }
        let hash_keys = (!self.has_budget).then_some(hash_keys);
        let sf = SpillFrame::new(df, spill_ctx).await;
        self.morsels.push((seq, sf));
        Ok(hash_keys)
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
        let num_partitions = num_pipelines * PARTITIONS_PER_PIPELINE;
        let budget = polars_config::config().ooc_memory_budget_bytes();
        let max_block_bytes = (budget != u64::MAX).then_some((budget / 8) as usize);
        let builders = (0..num_pipelines)
            .map(|_| LocalBuilder {
                local: LocalReduction::new(&params),
                input: PartitionedMorsels::new(num_partitions, max_block_bytes.is_some()),
                hash_keys: Vec::new(),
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
                            let hash_keys = builder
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
                            builder.hash_keys.extend(hash_keys);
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
    /// For every builder, the group of each group that its pipeline reduced.
    group_of_local_group: Vec<Vec<IdxSize>>,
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
    /// An index into the values.
    Merged(Vec<IdxSize>),
}

impl RowGroups {
    fn into_merged(self, group_of_local_group: &[Vec<IdxSize>]) -> Vec<IdxSize> {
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
            Self::Merged(groups) => groups,
        }
    }
}

impl Replay {
    fn new(
        params: &Arc<ScalarWindowParams>,
        builders: Vec<LocalBuilder>,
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
            group_of_local_group,
            values,
        } = if local {
            merge_locals(params, &builders, estimated_groups, random_state)?
        } else {
            reduce_partitions(
                params,
                &builders,
                partitioner,
                random_state,
                max_block_bytes,
            )?
        };

        let mut morsels = Vec::new();
        for (builder, groups) in builders.into_iter().zip(morsel_groups) {
            morsels.extend(builder.local.morsels);
            let partitioned = builder.input.morsels.into_iter().zip(groups);
            morsels.extend(partitioned.map(|((seq, frame), groups)| {
                let frame = (!params.output_columns.is_empty()).then_some(frame);
                let groups = RowGroups::Merged(groups);
                (seq, ReplayMorsel { frame, groups })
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
            group_of_local_group,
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

        let groups = groups.into_merged(&self.group_of_local_group);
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

/// The group of every row of `builders[b].input.morsels[i]`, as `groups[b][i]`.
type MorselGroups = Vec<Vec<Vec<IdxSize>>>;

struct Reduced {
    morsel_groups: MorselGroups,
    /// See `Replay`.
    group_of_local_group: Vec<Vec<IdxSize>>,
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
    builders: &[LocalBuilder],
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
        /// The group of each row in `builders[b].input.idxs_per_p[p]`, as `group_ids[b]`.
        group_ids: Vec<Vec<IdxSize>>,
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
                    group_ids: builders
                        .iter()
                        .map(|builder| Vec::with_capacity(builder.input.idxs_per_p[p].len()))
                        .collect(),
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
    morsels.sort_by_key(|(b, i)| builders[*b].input.morsels[*i].0);
    // The groups of a builder are pushed in the order of its morsels.
    debug_assert!(
        builders
            .iter()
            .all(|builder| builder.input.morsels.is_sorted_by_key(|(seq, _)| *seq))
    );
    let block_rows = num_partitions * ROWS_PER_PARTITION_PER_BLOCK;
    let mut block_start = 0;
    let mut num_blocks = 0;
    while block_start < morsels.len() {
        let mut block_end = block_start;
        let mut rows_in_block = 0;
        let mut bytes_in_block = 0;
        while block_end < morsels.len() && rows_in_block < block_rows {
            let (b, i) = morsels[block_end];
            if let Some(max_block_bytes) = max_block_bytes {
                let bytes = builders[b].input.morsel_bytes[i];
                if block_end > block_start && bytes_in_block + bytes > max_block_bytes {
                    break;
                }
                bytes_in_block += bytes;
            }
            rows_in_block += builders[b].input.morsels[i].1.height();
            block_end += 1;
        }
        let block = &morsels[block_start..block_end];

        RAYON.install(|| {
            let inputs = block
                .par_iter()
                .map(|(b, i)| {
                    let builder = &builders[*b];
                    let df = builder.input.morsels[*i].1.get_blocking();
                    let hash_keys = match builder.hash_keys.get(*i) {
                        Some(hash_keys) => Cow::Borrowed(hash_keys),
                        None => {
                            let mut keys = df.select(params.key_encoder.schema().iter_names())?;
                            rechunk_read_columns(&mut keys, &params.read_schema);
                            let random_state = random_state.clone();
                            let encoder = &params.key_encoder;
                            Cow::Owned(encoder.hash_keys(&keys, random_state, true))
                        },
                    };
                    Ok((window_inputs(params, &df)?, hash_keys))
                })
                .collect::<PolarsResult<Vec<_>>>()?;
            partitions
                .par_iter_mut()
                .enumerate()
                .try_for_each(|(p, partition)| {
                    for ((b, i), (inputs, hash_keys)) in block.iter().zip(&inputs) {
                        let builder = &builders[*b];
                        let rows =
                            &builder.input.idxs_per_p[p][builder.input.partition_range(*i, p)];
                        if rows.is_empty() {
                            continue;
                        }
                        // SAFETY: the rows were generated from this morsel and its keys.
                        unsafe {
                            partition.reducer.update(
                                inputs,
                                hash_keys,
                                rows,
                                builder.input.morsels[*i].0,
                                &mut partition.group_ids[*b],
                            )?
                        };
                    }
                    PolarsResult::Ok(())
                })
        })?;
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
                Ok((values, partition.group_ids, partition.local_group_ids))
            })
            .collect::<PolarsResult<Vec<_>>>()
    })?;

    // The groups of each partition as `partition_groups[b][p]`.
    let mut partition_groups = (0..builders.len())
        .map(|_| Vec::with_capacity(num_partitions))
        .collect::<Vec<_>>();
    let mut partition_offsets = Vec::with_capacity(num_partitions);
    let mut num_groups = 0 as IdxSize;
    let mut values = Vec::with_capacity(num_partitions);
    let mut group_of_local_group = locals
        .iter()
        .map(|local| vec![0 as IdxSize; local.hash_keys.len()])
        .collect::<Vec<_>>();
    for (p, (partition_values, group_ids, local_group_ids)) in partitions.into_iter().enumerate() {
        for (b, group_ids) in local_group_ids.into_iter().enumerate() {
            for (local_group, group) in locals[b].idxs_per_p[p].iter().zip(group_ids) {
                group_of_local_group[b][*local_group as usize] = num_groups + group;
            }
        }
        partition_offsets.push(num_groups);
        num_groups += partition_values.height() as IdxSize;
        values.push(partition_values);
        for (groups, per_builder) in partition_groups.iter_mut().zip(group_ids) {
            groups.push(per_builder);
        }
    }
    let mut values = accumulate_dataframes_vertical_unchecked(values);
    values.rechunk_mut_par();

    let morsel_groups = RAYON.install(|| {
        builders
            .par_iter()
            .zip(partition_groups)
            .map(|(builder, partition_groups)| {
                (0..builder.input.morsels.len())
                    .map(|i| {
                        let mut groups = vec![0 as IdxSize; builder.input.morsels[i].1.height()];
                        for (p, offset) in partition_offsets.iter().enumerate() {
                            let range = builder.input.partition_range(i, p);
                            let rows = &builder.input.idxs_per_p[p][range.clone()];
                            for (row, group) in rows.iter().zip(&partition_groups[p][range]) {
                                // SAFETY: the rows were generated from this morsel.
                                unsafe {
                                    *groups.get_unchecked_mut(*row as usize) = offset + group
                                };
                            }
                        }
                        groups
                    })
                    .collect()
            })
            .collect()
    });
    Ok(Reduced {
        morsel_groups,
        group_of_local_group,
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
        morsel_groups: vec![Vec::new(); builders.len()],
        group_of_local_group,
        values: merged.finalize(params)?,
    })
}
