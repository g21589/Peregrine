mod evaluate;
mod flush;
mod ordered_partitions;
mod sink_partitions;
mod tuning;

use std::sync::Arc;

use polars_async::executor::TaskMetricAggregator;
use polars_core::prelude::*;
use polars_core::schema::Schema;
use polars_expr::hash_keys::KeyEncoder;
use polars_expr::prelude::WindowExpr;
use polars_ooc::{
    LeastRecentSpillContext, MostRecentSpillContext, ParameterFreeSpillContext, SpillFrame,
    memory_manager,
};
use polars_utils::pl_str::PlSmallStr;

use self::flush::FlushState;
use self::ordered_partitions::OrderedPartitions;
use self::sink_partitions::SinkPartitions;
use self::tuning::WindowTuning;
use super::compute_node_prelude::*;

/// How the node outputs its rows.
#[derive(Clone, Copy, PartialEq, Eq)]
enum WindowOutput {
    /// The input morsels in input order, with the window columns appended.
    OrderedMorsels,
    /// The input morsels in any order, with the window columns appended.
    UnorderedMorsels,
    /// The partitions sorted by partition and order key, with the window columns appended. Only
    /// used when the windows read every input column, so a partition holds whole rows.
    Partitions,
    /// As [`WindowOutput::UnorderedMorsels`] while the input fits in memory. Once the stored
    /// morsels need more, whole rows are partitioned as they arrive and each partition is
    /// evaluated when it is output. Only used when the rows of a partition may be evaluated in
    /// any order.
    SinkPartitions,
}

pub struct WindowParams {
    partition_by: Vec<PlSmallStr>,
    order_by: Option<(Vec<PlSmallStr>, SortMultipleOptions)>,
    /// The window expressions with their output names.
    exprs: Vec<(PlSmallStr, WindowExpr)>,
    /// The input columns the window expressions read, including the keys.
    read_schema: Arc<Schema>,
    /// Encodes the partition keys.
    key_encoder: KeyEncoder,
    /// The input columns that are read or output, if there are others.
    needed_columns: Option<Vec<PlSmallStr>>,
    /// The input columns that are output.
    kept_columns: Vec<PlSmallStr>,
    /// Whether the windows read all needed columns.
    reads_all_columns: bool,
    /// Whether the windows read columns that are not output.
    drops_read_columns: bool,
    /// The kept input columns, followed by the window columns.
    output_schema: Arc<Schema>,
    /// Evaluate the rows of a partition in input order.
    ordered_eval: bool,
    output: WindowOutput,
}

impl WindowParams {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        partition_by: Vec<PlSmallStr>,
        order_by: Option<(Vec<PlSmallStr>, SortMultipleOptions)>,
        exprs: Vec<(PlSmallStr, WindowExpr)>,
        input_schema: &Schema,
        read_schema: Schema,
        output_schema: Arc<Schema>,
        ordered_eval: bool,
        maintain_order: bool,
    ) -> Self {
        let (mut needed_columns, mut kept_columns) = (Vec::new(), Vec::new());
        for name in input_schema.iter_names() {
            let is_kept = output_schema.contains(name);
            if is_kept || read_schema.contains(name) {
                needed_columns.push(name.clone());
            }
            if is_kept {
                kept_columns.push(name.clone());
            }
        }
        let reads_all_columns = read_schema.len() == needed_columns.len();
        let output = if maintain_order {
            WindowOutput::OrderedMorsels
        } else if !ordered_eval {
            WindowOutput::SinkPartitions
        } else if reads_all_columns {
            WindowOutput::Partitions
        } else {
            WindowOutput::UnorderedMorsels
        };
        let key_schema = read_schema
            .try_project(&partition_by)
            .expect("the partition keys are read");
        Self {
            key_encoder: KeyEncoder::new(Arc::new(key_schema), true, &[]),
            partition_by,
            order_by,
            exprs,
            drops_read_columns: needed_columns.len() > kept_columns.len(),
            needed_columns: (needed_columns.len() < input_schema.len()).then_some(needed_columns),
            kept_columns,
            read_schema: Arc::new(read_schema),
            reads_all_columns,
            output_schema,
            ordered_eval,
            output,
        }
    }

    /// Whether stored morsels are evaluated as whole rows of partitions, without putting the
    /// window columns back on the morsels.
    fn evaluates_whole_rows(&self) -> bool {
        match self.output {
            WindowOutput::Partitions => true,
            WindowOutput::SinkPartitions => self.reads_all_columns,
            WindowOutput::OrderedMorsels | WindowOutput::UnorderedMorsels => false,
        }
    }

    /// Whether the read columns of a morsel are stored apart from those that are output. They are
    /// then needed only until the partitions are evaluated.
    fn stores_read_columns_apart(&self) -> bool {
        match self.output {
            WindowOutput::Partitions | WindowOutput::SinkPartitions => false,
            WindowOutput::OrderedMorsels | WindowOutput::UnorderedMorsels => {
                (self.kept_columns.iter()).all(|name| !self.read_schema.contains(name))
            },
        }
    }

    fn drop_unneeded_columns(&self, df: DataFrame) -> DataFrame {
        match &self.needed_columns {
            // SAFETY: the names are unique.
            Some(names) => unsafe { df.select_unchecked(names) }.unwrap(),
            None => df,
        }
    }

    /// Drops the columns that are read but not output, once the window columns are appended.
    fn drop_read_columns(&self, df: DataFrame) -> DataFrame {
        if self.drops_read_columns && df.width() > self.output_schema.len() {
            // SAFETY: the names are unique.
            unsafe { df.select_unchecked(self.output_schema.iter_names()) }.unwrap()
        } else {
            df
        }
    }
}

/// Evaluates window expressions that share one partitioning.
///
/// The input morsels are stored as spillable frames. When the input is done, the columns the
/// windows read are hash partitioned on the partition keys, and the partitions are evaluated a
/// few at a time, as many as fit in the memory budget. The window columns are then put back on
/// the input morsels, which are output with fresh sequence numbers in input order. Without
/// `maintain_order` the rows are output in an unspecified order.
///
/// Once the stored morsels need too much memory, the rows are instead hash partitioned as they
/// arrive, see [`OrderedPartitions`]. When they may be output in any order, each partition is
/// evaluated when it is output.
pub struct WindowNode {
    params: Arc<WindowParams>,
    tuning: WindowTuning,
    num_pipelines: usize,
    state: WindowState,
}

enum WindowState {
    Sink {
        /// The received morsels of each pipeline, in arrival order.
        morsels: Vec<Vec<StoredMorsel>>,
        spill_ctx: LeastRecentSpillContext,
        /// With [`WindowOutput::SinkPartitions`].
        partitions: Option<SinkPartitions>,
        /// With [`WindowOutput::OrderedMorsels`].
        ordered_partitions: Option<OrderedPartitions>,
    },
    Flush(FlushState),
    Done,
}

struct StoredMorsel {
    seq: MorselSeq,
    height: usize,
    /// All needed columns, or the read ones if these are stored apart.
    sf: SpillFrame,
    /// The other columns if the read ones are stored apart, unless there are none.
    kept: Option<SpillFrame>,
    /// The estimated size of the read columns.
    read_bytes: usize,
    /// The estimated size of all stored columns.
    bytes: usize,
}

impl StoredMorsel {
    /// All needed columns.
    async fn into_df(self) -> DataFrame {
        let mut df = self.sf.into_df().await;
        if let Some(kept) = self.kept {
            let kept = kept.into_df().await;
            // SAFETY: both have the height of the morsel, and different columns.
            unsafe { df.hstack_mut_unchecked(kept.columns()) };
        }
        df
    }

    fn into_df_blocking(self) -> DataFrame {
        polars_async::ASYNC.block_in_place_on(self.into_df())
    }
}

impl WindowNode {
    pub fn new(
        params: Arc<WindowParams>,
        num_pipelines: usize,
        task_metrics: Option<Arc<TaskMetricAggregator>>,
    ) -> Self {
        let tuning = WindowTuning::from_env();
        let partitions =
            (params.output == WindowOutput::SinkPartitions).then(|| SinkPartitions::new(&tuning));
        let ordered_partitions = (params.output == WindowOutput::OrderedMorsels)
            .then(|| OrderedPartitions::new(num_pipelines));
        Self {
            params,
            tuning,
            num_pipelines,
            state: WindowState::Sink {
                morsels: (0..num_pipelines).map(|_| Vec::new()).collect(),
                spill_ctx: LeastRecentSpillContext::new("window".into(), task_metrics),
                partitions,
                ordered_partitions,
            },
        }
    }
}

impl ComputeNode for WindowNode {
    fn name(&self) -> &str {
        "window"
    }

    fn update_state(
        &mut self,
        recv: &mut [PortState],
        send: &mut [PortState],
        state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        assert!(recv.len() == 1 && send.len() == 1);

        if send[0] == PortState::Done && !matches!(self.state, WindowState::Done) {
            self.state = WindowState::Done;
        }

        if matches!(self.state, WindowState::Sink { .. }) && recv[0] == PortState::Done {
            let WindowState::Sink {
                morsels,
                spill_ctx,
                partitions,
                ordered_partitions,
            } = std::mem::replace(&mut self.state, WindowState::Done)
            else {
                unreachable!()
            };
            let ordered_partitions = ordered_partitions.filter(|p| p.is_partitioning());
            self.state = WindowState::Flush(match partitions {
                _ if let Some(partitions) = ordered_partitions => {
                    for m in morsels.into_iter().flatten() {
                        partitions.insert(m.seq, &m.into_df_blocking(), &self.params)?;
                    }
                    let spill_ctxs = (
                        spill_ctx,
                        MostRecentSpillContext::new("window-partitions".into(), None),
                    );
                    FlushState::new(
                        self.params.clone(),
                        partitions.evaluate(&self.params, &state.in_memory_exec_state)?,
                        self.tuning.output_ahead_bytes(),
                        spill_ctxs,
                    )
                },
                Some(partitions) if partitions.is_partitioning() => {
                    for m in morsels.into_iter().flatten() {
                        partitions.insert_blocking(m.sf.into_df_blocking(), &self.params)?;
                    }
                    evaluate::evaluate_sink_partitions(
                        &self.params,
                        &self.tuning,
                        self.num_pipelines,
                        partitions,
                        &state.in_memory_exec_state,
                    )?
                },
                _ => evaluate::evaluate(
                    &self.params,
                    &self.tuning,
                    self.num_pipelines,
                    morsels,
                    spill_ctx,
                    &state.in_memory_exec_state,
                )?,
            });
        }
        if let WindowState::Flush(flush) = &self.state
            && flush.is_finished()
        {
            self.state = WindowState::Done;
        }

        match &mut self.state {
            WindowState::Sink { .. } => {
                if recv[0] != PortState::Done {
                    recv[0] = PortState::Ready;
                }
                send[0] = PortState::Blocked;
            },
            WindowState::Flush(_) => {
                recv[0] = PortState::Done;
                send[0] = PortState::Ready;
            },
            WindowState::Done => {
                recv[0] = PortState::Done;
                send[0] = PortState::Done;
            },
        }
        Ok(())
    }

    fn memory_usage(&self) -> NodeMemoryUsage {
        match &self.state {
            WindowState::Sink { .. } => NodeMemoryUsage::Accumulating,
            WindowState::Flush(_) => NodeMemoryUsage::Draining,
            WindowState::Done => NodeMemoryUsage::Bounded,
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
            WindowState::Sink {
                morsels,
                spill_ctx,
                partitions,
                ordered_partitions,
            } => {
                assert!(send_ports[0].is_none());
                let receivers = recv_ports[0].take().unwrap().parallel();
                let params = &*self.params;
                let spill_ctx = &*spill_ctx;
                let partitions = partitions.as_ref();
                let ordered_partitions = ordered_partitions.as_ref();

                for (local, mut recv) in morsels.iter_mut().zip(receivers) {
                    join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                        while let Ok(mut morsel) = recv.recv().await {
                            if let Some(partitions) = partitions
                                && partitions.is_partitioning()
                            {
                                for m in local.drain(..) {
                                    partitions.insert(m.sf.into_df().await, params).await?;
                                }
                                morsel.take_consume_token();
                                let df = params.drop_unneeded_columns(morsel.into_df().await);
                                partitions.insert(df, params).await?;
                                continue;
                            }
                            if let Some(partitions) = ordered_partitions
                                && partitions.is_partitioning()
                            {
                                for m in local.drain(..) {
                                    let seq = m.seq;
                                    partitions.insert(seq, &m.into_df().await, params)?;
                                }
                                morsel.take_consume_token();
                                let seq = morsel.seq();
                                partitions.insert(seq, &morsel.into_df().await, params)?;
                                continue;
                            }
                            let m = store_morsel(morsel, params, spill_ctx).await;
                            if let Some(partitions) = ordered_partitions {
                                partitions.add_whole_bytes(m.bytes);
                            }
                            if let Some(partitions) = partitions {
                                partitions.add_whole_bytes(m.bytes);
                            }
                            local.push(m);
                        }
                        Ok(())
                    }));
                }
            },
            WindowState::Flush(flush) => {
                assert!(recv_ports[0].is_none());
                let senders = send_ports[0].take().unwrap().parallel();
                flush.spawn(scope, senders, join_handles);
            },
            WindowState::Done => unreachable!(),
        }
    }
}

/// Keeps the needed columns of `morsel` as spillable frames, with the read ones in one chunk each.
async fn store_morsel(
    mut morsel: Morsel,
    params: &WindowParams,
    spill_ctx: &LeastRecentSpillContext,
) -> StoredMorsel {
    morsel.take_consume_token();
    let height = morsel.height();
    if params.needed_columns.is_some() {
        morsel = morsel.map(|df| params.drop_unneeded_columns(df)).await;
    }
    let mut kept = None;
    let (read_bytes, bytes) = {
        let mut df = morsel.df_mut().await;
        // SAFETY: the lengths and names of the columns do not change.
        let columns = unsafe { df.columns_mut_retain_schema() };
        let mut read_bytes = 0;
        for c in columns
            .iter_mut()
            .filter(|c| params.read_schema.contains(c.name()))
        {
            // Reading rows by index needs single-chunk columns.
            if c.n_chunks() > 1 {
                *c = c.rechunk();
            }
            read_bytes += c.estimated_size(false);
        }
        let bytes = df.estimated_size(false);
        if params.stores_read_columns_apart() {
            // SAFETY: the names are unique.
            unsafe {
                if !params.kept_columns.is_empty() {
                    kept = Some(df.select_unchecked(&params.kept_columns).unwrap());
                }
                *df = df
                    .select_unchecked(params.read_schema.iter_names())
                    .unwrap();
            }
        }
        (read_bytes, bytes)
    };
    let seq = morsel.seq();
    let sf = morsel.into_sf();
    spill_ctx.register_no_spill_check(&sf);
    let kept = kept.map(SpillFrame::new_unregistered);
    if let Some(kept) = &kept {
        spill_ctx.register_no_spill_check(kept);
    }
    memory_manager().spill().await;
    StoredMorsel {
        seq,
        height,
        sf,
        kept,
        read_bytes,
        bytes,
    }
}
