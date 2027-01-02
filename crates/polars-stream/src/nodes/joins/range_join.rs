use std::mem;
use std::ops::BitAnd;
use std::sync::atomic::{AtomicUsize, Ordering};

use parking_lot::Mutex;
use polars_arrow::array::builder::ShareStrategy;
use polars_async::executor::{JoinHandle, TaskPriority, TaskScope};
use polars_async::primitives::wait_group::{WaitGroup, WaitToken};
use polars_core::frame::builder::DataFrameBuilder;
use polars_core::prelude::*;
use polars_core::runtime::RAYON;
use polars_core::utils::accumulate_dataframes_vertical_unchecked;
use polars_defs::join::{IEJoinOptions, InequalityOperator, JoinArgs, JoinBuildSide};
use polars_ooc::{CompressedChunks, CompressedFrame, SharedTables};
use polars_ops::frame::_finish_join;
use polars_ops::series::{SearchSortedSide, search_sorted};
use rayon::prelude::*;

use crate::execute::StreamingExecutionState;
use crate::graph::PortState;
use crate::morsel::{Morsel, MorselSeq, SourceToken, get_ideal_morsel_size};
use crate::nodes::{ComputeNode, NodeMemoryUsage};
use crate::pipe::{PortReceiver, PortSender, RecvPort, SendPort};

pub fn left_is_point<T>(left_on: &[T], right_on: &[T], args: &JoinArgs) -> bool {
    let left_can_be_point = left_on.len() == 1;
    let right_can_be_point = right_on.len() == 1;
    match args.build_side {
        None | Some(JoinBuildSide::PreferLeft) => left_can_be_point,
        Some(JoinBuildSide::PreferRight) => !right_can_be_point,
        Some(JoinBuildSide::ForceLeft | JoinBuildSide::ForceRight) => unreachable!(),
    }
}

/// The size of the point rows from which on they are compressed.
const MIN_COMPRESSED_BYTES: usize = 32 << 20;

/// Up to this many intervals, comparing every point with all of them takes less time than sorting
/// the points, and the points do not have to be kept.
pub const MAX_FEW_INTERVALS: usize = 32;

enum RangeJoinState {
    Build(BuildState),
    Probe(ProbeState),
    /// Collects the interval rows, if there are only a few.
    BuildFew(Mutex<Vec<(MorselSeq, DataFrame)>>),
    ProbeFew(Vec<Interval>),
    Done,
}

/// An interval row whose keys are not null.
struct Interval {
    /// The keys, with a single value.
    lower: Option<Series>,
    upper: Option<Series>,
    /// Without the temporary key columns.
    row: DataFrame,
}

impl Interval {
    fn finish(
        morsels: Vec<(MorselSeq, DataFrame)>,
        params: &RangeJoinParams,
    ) -> PolarsResult<Vec<Self>> {
        let mut morsels = morsels;
        morsels.sort_by_key(|(seq, _)| *seq);
        let mut intervals = Vec::new();
        for (_, df) in morsels {
            let mut df = params.without_null_intervals(df)?;
            let key = |name: Option<&PlSmallStr>| -> PolarsResult<Option<Series>> {
                name.map(|name| Ok(df.column(name)?.as_materialized_series().clone()))
                    .transpose()
            };
            let (lower, upper) = (key(params.lower_key_col())?, key(params.upper_key_col())?);
            params.drop_interval_keys(&mut df)?;
            intervals.extend((0..df.height()).map(|i| {
                let value = |key: &Series| key.slice((i, 1));
                Self {
                    lower: lower.as_ref().map(value),
                    upper: upper.as_ref().map(value),
                    row: df.slice((i, 1)),
                }
            }));
        }
        Ok(intervals)
    }

    /// The points that are in this interval.
    fn contains(&self, points: &Series, params: &RangeJoinParams) -> PolarsResult<BooleanChunked> {
        let lower = self.lower.as_ref().map(|lower| {
            if is_inclusive(params.lower_op.unwrap()) {
                points.gt_eq(lower)
            } else {
                points.gt(lower)
            }
        });
        let upper = self.upper.as_ref().map(|upper| {
            if is_inclusive(params.upper_op.unwrap()) {
                points.lt_eq(upper)
            } else {
                points.lt(upper)
            }
        });
        match (lower, upper) {
            (Some(lower), Some(upper)) => Ok(lower? & upper?),
            (Some(mask), None) | (None, Some(mask)) => mask,
            (None, None) => unreachable!(),
        }
    }
}

/// The point rows of a morsel that have a key.
struct PointMorsel {
    seq: MorselSeq,
    key: Series,
    /// Without the temporary key column.
    rows: PointRows,
}

enum PointRows {
    Plain(DataFrame),
    Compressed(CompressedFrame),
}

impl PointRows {
    fn compress(self, tables: &SharedTables) -> CompressedFrame {
        match self {
            Self::Plain(df) => CompressedFrame::new_indexable(&df, tables),
            Self::Compressed(df) => df,
        }
    }
}

#[derive(Default)]
struct BuildState {
    /// The size of the point rows so far.
    bytes: AtomicUsize,
    morsels: Mutex<Vec<PointMorsel>>,
    tables: SharedTables,
}

impl BuildState {
    fn insert(&self, seq: MorselSeq, df: DataFrame, params: &RangeJoinParams) -> PolarsResult<()> {
        let is_valid = df.column(params.point_key_col())?.is_not_null();
        let mut df = df.filter(&is_valid)?;
        if df.height() == 0 {
            return Ok(());
        }
        let key = df.column(params.point_key_col())?;
        let key = key.as_materialized_series().rechunk();
        if let Some(col) = &params.point_tmp_key_col {
            df.drop_in_place(col)?;
        }
        let size = df.estimated_size(false);
        let mut rows = PointRows::Plain(df);
        if self.bytes.fetch_add(size, Ordering::Relaxed) + size > MIN_COMPRESSED_BYTES {
            rows = PointRows::Compressed(rows.compress(&self.tables));
        }
        self.morsels.lock().push(PointMorsel { seq, key, rows });
        Ok(())
    }

    fn finish(&mut self, params: &RangeJoinParams) -> PolarsResult<ProbeState> {
        let mut morsels = mem::take(self.morsels.get_mut());
        // Keeps the order of morsels with the same sequence number: they come from one pipeline.
        morsels.sort_by_key(|morsel| morsel.seq);
        let is_compressed = |m: &PointMorsel| matches!(m.rows, PointRows::Compressed(_));
        let is_compressed = morsels.iter().any(is_compressed);

        let key_dtype = match &params.point_tmp_key_col {
            Some(_) => &params.point_tmp_key_dtype,
            None => params.point_schema.try_get(&params.point_on)?,
        };
        let mut point_key = Series::new_empty(params.point_key_col().clone(), key_dtype);
        for morsel in &morsels {
            point_key.append(&morsel.key)?;
        }
        let point_key = point_key.rechunk();
        debug_assert!(
            {
                let options = SortOptions::default().with_order_descending(params.descending);
                point_key.equals(&point_key.sort(options)?)
            },
            "point input to range-join node is not sorted correctly"
        );

        let points = if is_compressed {
            let tables = mem::take(&mut self.tables);
            let chunks = RAYON.install(|| {
                let morsels = morsels.into_par_iter();
                morsels
                    .map(|morsel| morsel.rows.compress(&tables))
                    .collect()
            });
            Points::Compressed {
                chunks: CompressedChunks::new(chunks),
                names: params.point_schema.iter_names_cloned().collect(),
            }
        } else if morsels.is_empty() {
            Points::Plain(DataFrame::empty_with_schema(&params.point_schema))
        } else {
            let frames = morsels.into_iter().map(|morsel| match morsel.rows {
                PointRows::Plain(df) => df,
                PointRows::Compressed(_) => unreachable!(),
            });
            let mut df = accumulate_dataframes_vertical_unchecked(frames);
            df.rechunk_mut_par();
            Points::Plain(df)
        };
        Ok(ProbeState { points, point_key })
    }
}

/// The point rows in the order of their keys, without the temporary key column.
enum Points {
    Plain(DataFrame),
    Compressed {
        chunks: CompressedChunks,
        names: Vec<PlSmallStr>,
    },
}

struct ProbeState {
    points: Points,
    point_key: Series,
}

/// Collects the point rows of the output.
enum PointBuilder<'a> {
    Plain(&'a DataFrame, DataFrameBuilder),
    /// The numbers of the rows.
    Compressed(&'a CompressedChunks, &'a [PlSmallStr], Vec<IdxSize>),
}

impl<'a> PointBuilder<'a> {
    fn new(points: &'a Points, schema: SchemaRef) -> Self {
        match points {
            Points::Plain(df) => Self::Plain(df, DataFrameBuilder::new(schema)),
            Points::Compressed { chunks, names } => Self::Compressed(chunks, names, Vec::new()),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Plain(_, builder) => builder.len(),
            Self::Compressed(_, _, rows) => rows.len(),
        }
    }

    fn extend(&mut self, start: IdxSize, end: IdxSize) {
        match self {
            Self::Plain(df, builder) => builder.subslice_extend(
                df,
                start as usize,
                (end - start) as usize,
                ShareStrategy::Never,
            ),
            Self::Compressed(_, _, rows) => rows.extend(start..end),
        }
    }

    fn freeze_reset(&mut self) -> DataFrame {
        match self {
            Self::Plain(_, builder) => builder.freeze_reset(),
            Self::Compressed(chunks, names, rows) => {
                let df = chunks.take(rows, names);
                rows.clear();
                df
            },
        }
    }
}

pub struct RangeJoinNode {
    state: RangeJoinState,
    params: RangeJoinParams,
}

#[derive(Debug)]
struct RangeJoinParams {
    /// The schemas of the columns that are output: without the temporary key columns, which are
    /// never gathered.
    point_schema: SchemaRef,
    interval_schema: SchemaRef,
    point_on: PlSmallStr,
    point_tmp_key_col: Option<PlSmallStr>,
    /// The type of the temporary key column. Unused if there is none.
    point_tmp_key_dtype: DataType,
    lower_on: Option<PlSmallStr>,
    lower_tmp_key_col: Option<PlSmallStr>,
    lower_op: Option<InequalityOperator>,
    upper_on: Option<PlSmallStr>,
    upper_op: Option<InequalityOperator>,
    upper_tmp_key_col: Option<PlSmallStr>,
    left_is_point: bool,
    descending: bool,
    args: JoinArgs,
}

impl RangeJoinParams {
    fn point_key_col(&self) -> &PlSmallStr {
        self.point_tmp_key_col.as_ref().unwrap_or(&self.point_on)
    }
    fn lower_key_col(&self) -> Option<&PlSmallStr> {
        self.lower_tmp_key_col.as_ref().or(self.lower_on.as_ref())
    }
    fn upper_key_col(&self) -> Option<&PlSmallStr> {
        self.upper_tmp_key_col.as_ref().or(self.upper_on.as_ref())
    }

    /// Range join is always an INNER join, so this removes the rows with nulls.
    fn without_null_intervals(&self, df: DataFrame) -> PolarsResult<DataFrame> {
        let mut acc: Option<BooleanChunked> = None;
        for c in [self.lower_key_col(), self.upper_key_col()]
            .into_iter()
            .flatten()
        {
            let mask = df.column(c)?.is_not_null();
            acc = Some(match acc {
                Some(ca) => ca.bitand(mask),
                None => mask,
            });
        }
        df.filter(&acc.unwrap())
    }

    fn drop_interval_keys(&self, df: &mut DataFrame) -> PolarsResult<()> {
        for col in [&self.lower_tmp_key_col, &self.upper_tmp_key_col]
            .into_iter()
            .flatten()
        {
            df.drop_in_place(col)?;
        }
        Ok(())
    }

    /// Puts the columns of matching rows next to each other.
    fn join(&self, points: DataFrame, intervals: DataFrame) -> PolarsResult<DataFrame> {
        let suffix = self.args.suffix.clone();
        if self.left_is_point {
            _finish_join(points, intervals, suffix)
        } else {
            _finish_join(intervals, points, suffix)
        }
    }
}

impl RangeJoinNode {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        left_schema: SchemaRef,
        right_schema: SchemaRef,
        left_on: Vec<PlSmallStr>,
        right_on: Vec<PlSmallStr>,
        tmp_left_key_cols: Vec<Option<PlSmallStr>>,
        tmp_right_key_cols: Vec<Option<PlSmallStr>>,
        descending: bool,
        args: JoinArgs,
        options: IEJoinOptions,
        has_few_intervals: bool,
    ) -> Self {
        let left_is_point = left_is_point(&left_on, &right_on, &args);
        let ops_n = if options.operator2.is_some() { 2 } else { 1 };
        let op1_is_lower_bound = match (left_is_point, options.operator1) {
            (true, InequalityOperator::Gt | InequalityOperator::GtEq) => true,
            (true, InequalityOperator::Lt | InequalityOperator::LtEq) => false,
            (false, InequalityOperator::Gt | InequalityOperator::GtEq) => false,
            (false, InequalityOperator::Lt | InequalityOperator::LtEq) => true,
        };
        let mut point_on;
        let mut point_tmp_key_cols;
        let point_schema;
        let mut interval_on_vec;
        let mut interval_tmp_key_cols;
        let interval_schema;
        if left_is_point {
            assert!(left_on.len() == 1 && right_on.len() == ops_n);
            assert!(tmp_left_key_cols.len() == 1 && tmp_right_key_cols.len() == ops_n);
            point_on = left_on;
            point_tmp_key_cols = tmp_left_key_cols;
            point_schema = left_schema;
            interval_on_vec = right_on;
            interval_tmp_key_cols = tmp_right_key_cols;
            interval_schema = right_schema;
        } else {
            assert!(right_on.len() == 1 && left_on.len() == ops_n);
            assert!(tmp_right_key_cols.len() == 1 && tmp_left_key_cols.len() == ops_n);
            point_on = right_on;
            point_tmp_key_cols = tmp_right_key_cols;
            point_schema = right_schema;
            interval_on_vec = left_on;
            interval_tmp_key_cols = tmp_left_key_cols;
            interval_schema = left_schema;
        };
        let point_on = mem::take(&mut point_on[0]);
        let point_tmp_key_col = mem::take(&mut point_tmp_key_cols[0]);
        let (lower_on, lower_tmp_key_col, lower_op, upper_on, upper_tmp_key_col, upper_op) =
            match (ops_n, op1_is_lower_bound) {
                (2, true) => (
                    interval_on_vec.get_mut(0).map(mem::take),
                    mem::take(&mut interval_tmp_key_cols[0]),
                    Some(options.operator1),
                    interval_on_vec.get_mut(1).map(mem::take),
                    mem::take(&mut interval_tmp_key_cols[1]),
                    Some(options.operator2.unwrap()),
                ),
                (1, true) => (
                    interval_on_vec.get_mut(0).map(mem::take),
                    mem::take(&mut interval_tmp_key_cols[0]),
                    Some(options.operator1),
                    None,
                    None,
                    None,
                ),
                (1, false) => (
                    None,
                    None,
                    None,
                    interval_on_vec.get_mut(0).map(mem::take),
                    mem::take(&mut interval_tmp_key_cols[0]),
                    Some(options.operator1),
                ),
                _ => {
                    unreachable!("range-join operator1 bound must be lower bound ")
                },
            };
        let without_tmp = |schema: SchemaRef, tmp_cols: &[&Option<PlSmallStr>]| {
            let mut schema = (*schema).clone();
            for col in tmp_cols.iter().copied().flatten() {
                schema.shift_remove(col);
            }
            Arc::new(schema)
        };
        let point_tmp_key_dtype = match &point_tmp_key_col {
            Some(name) => point_schema.get(name).unwrap().clone(),
            None => DataType::Null,
        };
        let point_schema = without_tmp(point_schema, &[&point_tmp_key_col]);
        let interval_schema =
            without_tmp(interval_schema, &[&lower_tmp_key_col, &upper_tmp_key_col]);
        let params = RangeJoinParams {
            point_schema,
            interval_schema,
            point_on,
            point_tmp_key_col,
            point_tmp_key_dtype,
            lower_on,
            lower_tmp_key_col,
            lower_op,
            upper_on,
            upper_tmp_key_col,
            upper_op,
            left_is_point,
            descending,
            args,
        };
        let state = if has_few_intervals {
            RangeJoinState::BuildFew(Default::default())
        } else {
            RangeJoinState::Build(BuildState::default())
        };
        RangeJoinNode { state, params }
    }
}

impl ComputeNode for RangeJoinNode {
    fn name(&self) -> &str {
        "range-join"
    }

    fn memory_usage(&self) -> NodeMemoryUsage {
        match self.state {
            RangeJoinState::Build(_) => NodeMemoryUsage::Accumulating,
            RangeJoinState::Probe(_) => NodeMemoryUsage::HoldingUntilDone,
            RangeJoinState::BuildFew(_) | RangeJoinState::ProbeFew(_) | RangeJoinState::Done => {
                NodeMemoryUsage::Bounded
            },
        }
    }

    fn update_state(
        &mut self,
        recv: &mut [PortState],
        send: &mut [PortState],
        _state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        assert!(recv.len() == 2 && send.len() == 1);

        let (recv0, recv1) = recv.split_at_mut(1);
        let (point, interval) = match self.params.left_is_point {
            true => (recv0, recv1),
            false => (recv1, recv0),
        };
        let (build, probe) = match self.state {
            RangeJoinState::BuildFew(_) | RangeJoinState::ProbeFew(_) => (interval, point),
            _ => (point, interval),
        };

        if send[0] == PortState::Done {
            self.state = RangeJoinState::Done;
        }

        if build[0] == PortState::Done {
            match &mut self.state {
                RangeJoinState::Build(points) => {
                    self.state = RangeJoinState::Probe(points.finish(&self.params)?);
                },
                RangeJoinState::BuildFew(morsels) => {
                    let intervals = Interval::finish(mem::take(morsels.get_mut()), &self.params)?;
                    self.state = RangeJoinState::ProbeFew(intervals);
                },
                _ => {},
            }
        }

        if let RangeJoinState::Probe(_) | RangeJoinState::ProbeFew(_) = &self.state
            && probe[0] == PortState::Done
        {
            self.state = RangeJoinState::Done;
        }

        match self.state {
            RangeJoinState::Build(_) | RangeJoinState::BuildFew(_) => {
                build[0] = PortState::Ready;
                probe[0] = PortState::Blocked;
                send[0] = PortState::Blocked;
            },
            RangeJoinState::Probe(_) | RangeJoinState::ProbeFew(_) => {
                build[0] = PortState::Done;
                mem::swap(&mut probe[0], &mut send[0]);
            },
            RangeJoinState::Done => {
                build[0] = PortState::Done;
                probe[0] = PortState::Done;
                send[0] = PortState::Done;
            },
        }
        Ok(())
    }

    fn spawn<'env, 's>(
        &'env mut self,
        scope: &'s TaskScope<'s, 'env>,
        recv_ports: &mut [Option<RecvPort<'_>>],
        send_ports: &mut [Option<SendPort<'_>>],
        _state: &'s StreamingExecutionState,
        join_handles: &mut Vec<JoinHandle<PolarsResult<()>>>,
    ) {
        assert!(recv_ports.len() == 2 && send_ports.len() == 1);

        let params = &self.params;
        let point_idx = if params.left_is_point { 0 } else { 1 };
        let interval_idx = 1 - point_idx;

        match &mut self.state {
            RangeJoinState::Build(build) => {
                assert!(recv_ports[interval_idx].is_none());
                let build = &*build;
                let receivers = recv_ports[point_idx].take().unwrap().parallel();
                join_handles.extend(receivers.into_iter().map(|mut recv| {
                    scope.spawn_task(TaskPriority::High, async move {
                        while let Ok(mut morsel) = recv.recv().await {
                            morsel.take_consume_token();
                            let seq = morsel.seq();
                            build.insert(seq, morsel.into_df().await, params)?;
                        }
                        Ok(())
                    })
                }));
            },
            RangeJoinState::Probe(probe_state) => {
                assert!(recv_ports[point_idx].is_none());
                let probe_state = &*probe_state;
                let recv = recv_ports[interval_idx].take().unwrap().parallel();
                let send = send_ports[0].take().unwrap().parallel();
                join_handles.extend(Iterator::zip(recv.into_iter(), send).map(|(recv, send)| {
                    scope.spawn_task(TaskPriority::High, async move {
                        compute_and_emit_task(recv, send, probe_state, params).await
                    })
                }));
            },
            RangeJoinState::BuildFew(morsels) => {
                assert!(recv_ports[point_idx].is_none());
                let morsels = &*morsels;
                let receivers = recv_ports[interval_idx].take().unwrap().parallel();
                join_handles.extend(receivers.into_iter().map(|mut recv| {
                    scope.spawn_task(TaskPriority::High, async move {
                        while let Ok(morsel) = recv.recv().await {
                            let seq = morsel.seq();
                            let df = morsel.into_df().await;
                            morsels.lock().push((seq, df));
                        }
                        Ok(())
                    })
                }));
            },
            RangeJoinState::ProbeFew(intervals) => {
                assert!(recv_ports[interval_idx].is_none());
                let intervals = intervals.as_slice();
                let recv = recv_ports[point_idx].take().unwrap().parallel();
                let send = send_ports[0].take().unwrap().parallel();
                join_handles.extend(Iterator::zip(recv.into_iter(), send).map(|(recv, send)| {
                    scope.spawn_task(TaskPriority::High, async move {
                        compare_with_few_task(recv, send, intervals, params).await
                    })
                }));
            },
            RangeJoinState::Done => unreachable!(),
        }
    }
}

/// Compares the points of every morsel with all intervals.
async fn compare_with_few_task(
    mut recv: PortReceiver,
    mut send: PortSender,
    intervals: &[Interval],
    params: &RangeJoinParams,
) -> PolarsResult<()> {
    let ideal_morsel_size = get_ideal_morsel_size();
    let wait_group = WaitGroup::default();
    while let Ok(morsel) = recv.recv().await {
        let (points, seq, st, _) = morsel.into_inner();
        let mut points = points.into_df().await;
        let key = points.column(params.point_key_col())?;
        let key = key.as_materialized_series().clone();
        if let Some(col) = &params.point_tmp_key_col {
            points.drop_in_place(col)?;
        }
        let mut output: Option<DataFrame> = None;
        for (i, interval) in intervals.iter().enumerate() {
            let points = points.filter_seq(&interval.contains(&key, params)?)?;
            if points.height() > 0 {
                let rows = interval.row.new_from_index(0, points.height());
                let joined = params.join(points, rows)?;
                match &mut output {
                    Some(output) => {
                        output.vstack_mut_owned(joined)?;
                    },
                    None => output = Some(joined),
                }
            }
            let is_last = i + 1 == intervals.len();
            if let Some(mut df) = output.take_if(|df| is_last || df.height() >= ideal_morsel_size) {
                df.rechunk_mut();
                let mut morsel = Morsel::new_unregistered(df, seq, st.clone());
                morsel.set_consume_token(wait_group.token());
                if send.send(morsel).await.is_err() {
                    return Ok(());
                }
                wait_group.wait().await;
            }
        }
    }
    Ok(())
}

fn is_inclusive(op: InequalityOperator) -> bool {
    matches!(op, InequalityOperator::GtEq | InequalityOperator::LtEq)
}

fn op_to_sss<const IS_LOWER: bool>(op: InequalityOperator) -> SearchSortedSide {
    if IS_LOWER == is_inclusive(op) {
        SearchSortedSide::Left
    } else {
        SearchSortedSide::Right
    }
}

async fn compute_and_emit_task(
    mut recv: PortReceiver,
    mut send: PortSender,
    probe_state: &ProbeState,
    params: &RangeJoinParams,
) -> PolarsResult<()> {
    let ideal_morsel_size = get_ideal_morsel_size();
    let ProbeState { points, point_key } = probe_state;

    let sss_lower = params.lower_op.map(op_to_sss::<true>);
    let sss_upper = params.upper_op.map(op_to_sss::<false>);
    let (start_key_col, end_key_col);
    let (sss_start, sss_end);
    if params.descending {
        start_key_col = params.upper_key_col();
        end_key_col = params.lower_key_col();
        sss_start = sss_upper.map(|s| s.flip());
        sss_end = sss_lower.map(|s| s.flip());
    } else {
        start_key_col = params.lower_key_col();
        end_key_col = params.upper_key_col();
        sss_start = sss_lower;
        sss_end = sss_upper;
    }

    let wait_group = WaitGroup::default();
    let mut builder_point = PointBuilder::new(points, params.point_schema.clone());
    let mut builder_interval = DataFrameBuilder::new(params.interval_schema.clone());
    while let Ok(morsel) = recv.recv().await {
        let (interval_sf, seq, st, _) = morsel.into_inner();
        let interval_df = interval_sf.into_df().await;

        let mut interval_df = params.without_null_intervals(interval_df)?;

        let find_bounds = |bound_key_col: Option<&PlSmallStr>, sss: Option<SearchSortedSide>| {
            bound_key_col
                .map(|c| {
                    let search_values = interval_df.column(c)?.as_materialized_series();
                    search_sorted(point_key, search_values, sss.unwrap(), params.descending)
                })
                .transpose()
        };
        let starts_opt = find_bounds(start_key_col, sss_start)?;
        let ends_opt = find_bounds(end_key_col, sss_end)?;
        let starts = match starts_opt {
            Some(v) => v,
            None => IdxCa::new_vec(
                PlSmallStr::EMPTY,
                vec![0 as IdxSize; ends_opt.as_ref().unwrap().len()],
            ),
        };
        let ends = match ends_opt {
            Some(v) => v,
            None => IdxCa::new_vec(
                PlSmallStr::EMPTY,
                vec![point_key.len() as IdxSize; starts.len()],
            ),
        };

        // The temporary key columns are only read for the bounds above.
        params.drop_interval_keys(&mut interval_df)?;

        for (row_idx, (start, end)) in
            Iterator::zip(starts.into_no_null_iter(), ends.into_no_null_iter()).enumerate()
        {
            if start >= end {
                continue;
            }

            let match_len = (end - start) as usize;
            builder_point.extend(start, end);
            builder_interval.subslice_extend_repeated(
                &interval_df,
                row_idx,
                1,
                match_len,
                ShareStrategy::Never,
            );
            debug_assert!(builder_point.len() == builder_interval.len());

            if builder_point.len() >= ideal_morsel_size {
                freeze_builders_and_emit(
                    &mut send,
                    &mut builder_point,
                    &mut builder_interval,
                    params,
                    seq,
                    st.clone(),
                    Some(wait_group.token()),
                )
                .await?;
                wait_group.wait().await;
            }
        }
        if builder_point.len() > 0 {
            freeze_builders_and_emit(
                &mut send,
                &mut builder_point,
                &mut builder_interval,
                params,
                seq,
                st.clone(),
                Some(wait_group.token()),
            )
            .await?;
            wait_group.wait().await;
        }
    }
    Ok(())
}

async fn freeze_builders_and_emit(
    send: &mut PortSender,
    builder_point: &mut PointBuilder<'_>,
    builder_interval: &mut DataFrameBuilder,
    params: &RangeJoinParams,
    seq: MorselSeq,
    st: SourceToken,
    wt: Option<WaitToken>,
) -> PolarsResult<()> {
    let results_point = builder_point.freeze_reset();
    let results_interval = builder_interval.freeze_reset();

    let output = params.join(results_point, results_interval)?;

    let mut morsel = Morsel::new_unregistered(output, seq, st);
    if let Some(wt) = wt {
        morsel.set_consume_token(wt);
    }
    if send.send(morsel).await.is_err() {
        return Ok(());
    }
    Ok(())
}
