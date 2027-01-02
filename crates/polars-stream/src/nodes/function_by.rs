//! Functions that read, for every row, other rows by the values of a second column `by`, such as
//! `rolling_sum_by`, `ewm_mean_by` and `interpolate_by`.
//!
//! 1. The rows are kept compressed as they arrive.
//! 2. If `by` turns out to be sorted, the function gets one batch of rows after the other, each
//!    with the other rows that it needs. If not, or if there are few rows, it gets all rows at
//!    once.

use std::fmt;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use parking_lot::Mutex;
use polars_async::executor::{JoinHandle, TaskPriority, TaskScope};
use polars_async::primitives::wait_group::WaitGroup;
use polars_core::prelude::*;
use polars_core::series::IsSorted;
use polars_core::utils::accumulate_dataframes_vertical_unchecked;
use polars_defs::time::duration::Duration;
use polars_ooc::{CompressedFrame, SharedTables};
use polars_ops::series::SeriesMethods;
use polars_plan::dsl::ColumnsUdf;

use super::in_memory_source::{InMemorySourceNode, spawn_in_memory_senders};
use super::{ComputeNode, NodeMemoryUsage};
use crate::execute::StreamingExecutionState;
use crate::graph::PortState;
use crate::morsel::{InFlightLimit, Morsel, MorselSeq, SourceToken};
use crate::pipe::{RecvPort, SendPort};

/// The rows of a batch, if it needs few others. These do not depend on how the input is split:
/// functions that update their result from one window to the next round differently if they start
/// at another row.
const BATCH_ROWS: usize = 1 << 17;

/// A batch grows until the function gets at most this many times the rows of the input in total.
const MAX_OVERHEAD: f64 = 1.25;

const VALUES: usize = 0;
const BY: usize = 1;

/// The rows that the function needs to know the result of a row, if `by` is sorted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NeededRows {
    /// The rows from this much before the row on, up to the last one with the same `by`.
    Window(Duration),
    /// The closest rows with a value before and after it.
    Neighbors,
    /// The closest row with a value before it. The result of that row takes the place of its value.
    PreviousResult,
}

impl fmt::Display for NeededRows {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Window(duration) => write!(f, "window of {duration}"),
            Self::Neighbors => f.write_str("neighbors"),
            Self::PreviousResult => f.write_str("previous result"),
        }
    }
}

/// The rows of one morsel.
struct Rows {
    height: usize,
    /// `None` after the last batch that needs the rows.
    df: Mutex<Option<Arc<CompressedFrame>>>,
    /// The number of batches that still need the rows.
    num_uses: AtomicUsize,
    /// The first and the last `by`, or `None` if `by` is not sorted or has nulls.
    ends: Option<Series>,
    /// The first and the last row with a value, if [`NeededRows::Neighbors`] asks for them.
    valued: Option<[DataFrame; 2]>,
}

impl Rows {
    fn new(df: &DataFrame, needed: NeededRows, tables: &SharedTables) -> PolarsResult<Self> {
        let by = &df.columns()[BY];
        let is_sorted = !by.has_nulls()
            && by
                .as_materialized_series()
                .is_sorted(SortOptions::default())?;
        let last = by.len() - 1;
        // Copies, as slices would keep the whole morsel in memory. The rows exist.
        let ends = is_sorted.then(|| unsafe {
            by.take_slice_unchecked(&[0, last as IdxSize])
                .take_materialized_series()
        });
        let values = &df.columns()[VALUES];
        let valued = match needed {
            NeededRows::Neighbors => {
                first_and_last_value(values).map(|ends| ends.map(|row| copy_of_row(df, row)))
            },
            _ => None,
        };
        Ok(Self {
            height: df.height(),
            df: Mutex::new(Some(Arc::new(CompressedFrame::new_similar(df, tables)))),
            num_uses: AtomicUsize::new(0),
            ends,
            valued,
        })
    }

    fn df(&self) -> Arc<CompressedFrame> {
        self.df.lock().clone().expect("a batch needs the rows")
    }

    /// Counts a batch that is done, and frees the rows after the last one.
    fn finish_use(&self) {
        if self.num_uses.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.df.lock().take();
        }
    }
}

/// One row that does not keep the others in memory.
fn copy_of_row(df: &DataFrame, row: usize) -> DataFrame {
    assert!(row < df.height());
    // SAFETY: the row is in bounds.
    unsafe { df.take_slice_unchecked(&[row as IdxSize]) }
}

/// The first and the last row that is not null.
fn first_and_last_value(values: &Column) -> Option<[usize; 2]> {
    if values.null_count() == values.len() {
        return None;
    }
    let last = values.len() - 1;
    Some(match values.as_materialized_series().rechunk_validity() {
        Some(validity) => [validity.leading_zeros(), last - validity.trailing_zeros()],
        None => [0, last],
    })
}

/// Rows that the function gets together, and the ones of them whose result is returned.
struct Batch {
    input: Range<usize>,
    output: Range<usize>,
}

/// All rows, sorted by `by`.
struct SortedRows {
    morsels: Vec<Rows>,
    /// The first row of every morsel, and the number of rows.
    starts: Vec<usize>,
}

impl SortedRows {
    /// The rows, if they are sorted.
    fn new(morsels: Vec<Rows>) -> Result<Self, Vec<Rows>> {
        let mut ends: Option<Series> = None;
        for rows in &morsels {
            match (&rows.ends, &mut ends) {
                (None, _) => return Err(morsels),
                (Some(rows), None) => ends = Some(rows.clone()),
                (Some(rows), Some(ends)) => {
                    ends.append(rows).expect("all have the type of `by`");
                },
            }
        }
        let is_sorted = ends.is_some_and(|mut ends| {
            ends.set_sorted_flag(IsSorted::Not);
            matches!(ends.is_sorted(SortOptions::default()), Ok(true))
        });
        if !is_sorted {
            return Err(morsels);
        }
        let mut starts = vec![0];
        for rows in &morsels {
            starts.push(starts.last().unwrap() + rows.height);
        }
        Ok(Self { morsels, starts })
    }

    fn height(&self) -> usize {
        *self.starts.last().unwrap()
    }

    /// The morsel that has this row.
    fn morsel_of(&self, row: usize) -> usize {
        self.starts.partition_point(|start| *start <= row) - 1
    }

    /// The morsels that have these rows.
    fn morsels_of(&self, rows: &Range<usize>) -> Range<usize> {
        self.morsel_of(rows.start)..self.morsel_of(rows.end - 1) + 1
    }

    fn read(&self, rows: &Range<usize>) -> DataFrame {
        let frames = self.morsels_of(rows).map(|i| {
            let start = rows.start.max(self.starts[i]) - self.starts[i];
            let end = rows.end.min(self.starts[i + 1]) - self.starts[i];
            let df = self.morsels[i].df().decompress();
            df.slice(start..end)
        });
        accumulate_dataframes_vertical_unchecked(frames)
    }

    /// `by` as numbers, or `None` if there is a value that is none.
    fn by_as_numbers(by: &Column) -> Option<Int64Chunked> {
        let by = by.to_physical_repr().cast(&DataType::Int64).ok()?;
        (!by.has_nulls()).then(|| by.i64().unwrap().rechunk().into_owned())
    }

    /// The batches for windows of this length. `None` if they would need too many other rows.
    fn batches(&self, window: Duration) -> Option<Vec<Batch>> {
        let by_dtype = self.morsels[0].ends.as_ref()?.dtype().clone();
        let window = window_length(window, &by_dtype);
        let ends = self
            .morsels
            .iter()
            .map(|rows| {
                let ends = Self::by_as_numbers(&rows.ends.clone()?.into_column())?;
                Some([ends.get(0)?, ends.get(1)?])
            })
            .collect::<Option<Vec<_>>>()?;
        // The batches ask for the same few morsels again and again.
        let mut last_read: Vec<(usize, Int64Chunked)> = Vec::new();
        let mut by_of_morsel = |morsel: usize| {
            if let Some((_, by)) = last_read.iter().find(|(i, _)| *i == morsel) {
                return Some(by.clone());
            }
            let by = Self::by_as_numbers(&self.morsels[morsel].df().decompress_column_at(BY))?;
            if last_read.len() == 4 {
                last_read.remove(0);
            }
            last_read.push((morsel, by.clone()));
            Some(by)
        };
        // The first row whose `by` is not less than `value`, or is greater than it.
        let mut find = |value: i64, greater: bool| {
            let is_before = |by: i64| by < value || (greater && by == value);
            let morsel = ends.partition_point(|[_, last]| is_before(*last));
            if morsel == ends.len() {
                return Some(self.height());
            }
            let by = by_of_morsel(morsel)?;
            let by = by.cont_slice().unwrap();
            Some(self.starts[morsel] + by.partition_point(|by| is_before(*by)))
        };

        let height = self.height();
        let mut batch_rows = BATCH_ROWS;
        while batch_rows < height {
            let mut num_read = 0;
            let batches = (0..height)
                .step_by(batch_rows)
                .map(|start| {
                    let output = start..height.min(start + batch_rows);
                    let first = self.by_at(output.start, &ends)?;
                    let last = self.by_at(output.end - 1, &ends)?;
                    let input = find(first.saturating_sub(window), false)?..find(last, true)?;
                    num_read += input.len();
                    Some(Batch { input, output })
                })
                .collect::<Option<Vec<_>>>()?;
            if num_read as f64 <= MAX_OVERHEAD * height as f64 {
                return Some(batches);
            }
            batch_rows *= 4;
        }
        None
    }

    fn by_at(&self, row: usize, ends: &[[i64; 2]]) -> Option<i64> {
        let morsel = self.morsel_of(row);
        let [first, last] = ends[morsel];
        if first == last {
            return Some(first);
        }
        let by = self.morsels[morsel].df().decompress_column_at(BY);
        let row = row - self.starts[morsel];
        Self::by_as_numbers(&by.slice(row..row + 1))?.get(0)
    }
}

/// An upper bound of the length of a window, in the unit of the numbers of a `by` column of this
/// type.
fn window_length(window: Duration, by_dtype: &DataType) -> i64 {
    const DAY_NS: i64 = 24 * 60 * 60 * 1_000_000_000;
    // Months can have 31 days, and days with a change of the time zone more than 24 hours.
    let days = window.months() * 31 + window.weeks() * 7 + window.days();
    let changes = if days > 0 { 2 } else { 0 };
    let ns = window
        .nanoseconds()
        .saturating_add(days.saturating_add(changes).saturating_mul(DAY_NS));
    let ns_per_unit = match by_dtype {
        DataType::Date => DAY_NS,
        DataType::Datetime(TimeUnit::Microseconds, _) => 1_000,
        DataType::Datetime(TimeUnit::Milliseconds, _) => 1_000_000,
        _ => 1,
    };
    (ns / ns_per_unit).saturating_add(1)
}

struct Params {
    func: Arc<dyn ColumnsUdf>,
    needed: NeededRows,
    output_name: PlSmallStr,
    output_dtype: DataType,
    input_schema: SchemaRef,
    tables: SharedTables,
}

impl Params {
    /// The results of the rows from `skip` on, up to `len` of them.
    fn evaluate(&self, df: DataFrame, skip: usize, len: usize) -> PolarsResult<Column> {
        let mut columns = df.into_columns();
        let out = self.func.call_udf(&mut columns)?;
        Ok(out.slice(skip..skip + len))
    }

    fn output(&self, out: Column) -> DataFrame {
        out.with_name(self.output_name.clone()).into_frame()
    }

    fn evaluate_batch(&self, rows: &SortedRows, batch: &Batch) -> PolarsResult<DataFrame> {
        let skip = batch.output.start - batch.input.start;
        let df = rows.read(&batch.input);
        for morsel in rows.morsels_of(&batch.input) {
            rows.morsels[morsel].finish_use();
        }
        Ok(self.output(self.evaluate(df, skip, batch.output.len())?))
    }

    /// Evaluates the rows of one morsel, between the closest rows with a value.
    fn evaluate_between_neighbors(
        &self,
        rows: &SortedRows,
        morsel: usize,
    ) -> PolarsResult<DataFrame> {
        let df = rows.morsels[morsel].df().decompress();
        rows.morsels[morsel].finish_use();
        let height = df.height();
        let (before, after) = (&rows.morsels[..morsel], &rows.morsels[morsel + 1..]);
        let before = before.iter().rev().find_map(|rows| rows.valued.as_ref());
        let after = after.iter().find_map(|rows| rows.valued.as_ref());
        let skip = before.is_some() as usize;
        let frames = [
            before.map(|[_, last]| last.clone()),
            Some(df),
            after.map(|[first, _]| first.clone()),
        ];
        let df = accumulate_dataframes_vertical_unchecked(frames.into_iter().flatten());
        Ok(self.output(self.evaluate(df, skip, height)?))
    }

    /// Evaluates the next morsel after `previous`, the last row with a value before it with its
    /// result as the value.
    fn evaluate_after(
        &self,
        previous: &mut Option<DataFrame>,
        df: DataFrame,
    ) -> PolarsResult<DataFrame> {
        let height = df.height();
        let by = df.columns()[BY].clone();
        let (df, skip) = match &*previous {
            None => (df, 0),
            Some(row) => {
                let mut row = row.clone();
                let values = df.columns()[VALUES].cast(&self.output_dtype)?;
                let mut df = df;
                df.with_column(values)?;
                row.vstack_mut_owned(df)?;
                (row, 1)
            },
        };
        let out = self.evaluate(df, skip, height)?;
        if let Some([_, last]) = first_and_last_value(&out) {
            let mut row = self.input_schema.iter_names().cloned();
            let (values, by_name) = (row.next().unwrap(), row.next().unwrap());
            let columns = vec![out.clone().with_name(values), by.with_name(by_name)];
            let row = copy_of_row(&DataFrame::new(height, columns)?, last);
            *previous = Some(row);
        }
        Ok(self.output(out))
    }

    /// Chooses how the rows are evaluated.
    fn finish_sink(&self, sink: Sink) -> PolarsResult<State> {
        let mut morsels = sink.morsels.into_inner();
        // Keeps the order of morsels with the same sequence number: they come from one pipeline.
        morsels.sort_by_key(|(seq, _)| *seq);
        let morsels: Vec<Rows> = morsels.into_iter().map(|(_, rows)| rows).collect();
        let height: usize = morsels.iter().map(|rows| rows.height).sum();

        let morsels = if height <= BATCH_ROWS {
            morsels
        } else {
            match SortedRows::new(morsels) {
                Err(morsels) => morsels,
                Ok(rows) => {
                    let batches = match self.needed {
                        NeededRows::PreviousResult => {
                            return Ok(State::OneByOne {
                                morsels: rows.morsels.into_iter(),
                                previous: None,
                                seq: MorselSeq::default(),
                            });
                        },
                        NeededRows::Neighbors => Some(Batches::Morsels),
                        NeededRows::Window(window) => rows.batches(window).map(Batches::Windows),
                    };
                    match batches {
                        Some(batches) => {
                            batches.count_uses(&rows);
                            return Ok(State::Batches {
                                rows,
                                batches,
                                next: AtomicU64::new(0),
                            });
                        },
                        None => rows.morsels,
                    }
                },
            }
        };
        let df = if morsels.is_empty() {
            DataFrame::empty_with_schema(&self.input_schema)
        } else {
            // Every morsel is freed once it is decompressed.
            let mut df = accumulate_dataframes_vertical_unchecked(
                morsels.into_iter().map(|rows| rows.df().decompress()),
            );
            df.rechunk_mut();
            df
        };
        let out = self.output(self.evaluate(df, 0, height)?);
        let source = InMemorySourceNode::new(Arc::new(out), MorselSeq::default());
        Ok(State::Source(source))
    }
}

#[derive(Default)]
struct Sink {
    morsels: Mutex<Vec<(MorselSeq, Rows)>>,
}

enum Batches {
    /// Every morsel is one.
    Morsels,
    Windows(Vec<Batch>),
}

impl Batches {
    fn count_uses(&self, rows: &SortedRows) {
        let count = |morsel: usize| {
            rows.morsels[morsel]
                .num_uses
                .fetch_add(1, Ordering::Relaxed);
        };
        match self {
            Self::Morsels => (0..rows.morsels.len()).for_each(count),
            Self::Windows(batches) => (batches.iter())
                .flat_map(|batch| rows.morsels_of(&batch.input))
                .for_each(count),
        }
    }

    fn len(&self, rows: &SortedRows) -> usize {
        match self {
            Self::Morsels => rows.morsels.len(),
            Self::Windows(batches) => batches.len(),
        }
    }
}

enum State {
    Sink(Sink),
    /// Several pipelines evaluate the batches.
    Batches {
        rows: SortedRows,
        batches: Batches,
        /// The next batch to evaluate.
        next: AtomicU64,
    },
    /// Every morsel needs the result of the one before it.
    OneByOne {
        morsels: std::vec::IntoIter<Rows>,
        previous: Option<DataFrame>,
        seq: MorselSeq,
    },
    /// The result of all rows.
    Source(InMemorySourceNode),
    Done,
}

pub struct FunctionByNode {
    params: Params,
    state: State,
}

impl FunctionByNode {
    /// `input_schema` has the column of the values and `by`.
    pub fn new(
        func: Arc<dyn ColumnsUdf>,
        needed: NeededRows,
        output_name: PlSmallStr,
        output_dtype: DataType,
        input_schema: SchemaRef,
    ) -> Self {
        assert_eq!(input_schema.len(), 2);
        Self {
            params: Params {
                func,
                needed,
                output_name,
                output_dtype,
                input_schema,
                tables: SharedTables::default(),
            },
            state: State::Sink(Sink::default()),
        }
    }
}

impl ComputeNode for FunctionByNode {
    fn name(&self) -> &str {
        "function-by"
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
                self.state = self.params.finish_sink(sink)?;
            },
            State::Batches {
                rows,
                batches,
                next,
            } if next.load(Ordering::Relaxed) >= batches.len(rows) as u64 => {
                self.state = State::Done;
            },
            State::OneByOne { morsels, .. } if morsels.len() == 0 => self.state = State::Done,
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
            State::Batches { .. } | State::OneByOne { .. } | State::Source(_) => {
                (PortState::Done, PortState::Ready)
            },
            State::Done => (PortState::Done, PortState::Done),
        };
        Ok(())
    }

    fn memory_usage(&self) -> NodeMemoryUsage {
        match &self.state {
            State::Sink(_) => NodeMemoryUsage::Accumulating,
            State::Batches { .. } | State::OneByOne { .. } => NodeMemoryUsage::Draining,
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
                        let mut morsels = Vec::new();
                        while let Ok(mut morsel) = recv.recv().await {
                            morsel.take_consume_token();
                            let seq = morsel.seq();
                            let df = morsel.into_df().await;
                            if df.height() > 0 {
                                morsels.push((seq, Rows::new(&df, params.needed, &params.tables)?));
                            }
                        }
                        sink.morsels.lock().append(&mut morsels);
                        Ok(())
                    }));
                }
            },
            State::Batches {
                rows,
                batches,
                next,
            } => {
                assert!(recv_ports[0].is_none());
                let (rows, batches) = (&*rows, &*batches);
                let senders = send_ports[0].take().unwrap().parallel();
                let limit = InFlightLimit::default_size(senders.len());
                let evaluate = move |i: u64| {
                    let i = i as usize;
                    if i >= batches.len(rows) {
                        return Ok(None);
                    }
                    match batches {
                        Batches::Morsels => params.evaluate_between_neighbors(rows, i),
                        Batches::Windows(batches) => params.evaluate_batch(rows, &batches[i]),
                    }
                    .map(Some)
                };
                spawn_in_memory_senders(
                    scope,
                    senders,
                    next,
                    MorselSeq::default(),
                    limit,
                    move |i| async move { evaluate(i) },
                    join_handles,
                );
            },
            State::OneByOne {
                morsels,
                previous,
                seq,
            } => {
                assert!(recv_ports[0].is_none());
                let mut send = send_ports[0].take().unwrap().serial();
                join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                    let source_token = SourceToken::new();
                    let wait_group = WaitGroup::default();
                    while !source_token.stop_requested()
                        && let Some(rows) = morsels.next()
                    {
                        let df = params.evaluate_after(previous, rows.df().decompress())?;
                        drop(rows);
                        *seq = seq.successor();
                        let mut morsel = Morsel::new_unregistered(df, *seq, source_token.clone());
                        morsel.set_consume_token(wait_group.token());
                        if send.send(morsel).await.is_err() {
                            break;
                        }
                        wait_group.wait().await;
                    }
                    Ok(())
                }));
            },
            State::Source(source) => {
                assert!(recv_ports[0].is_none());
                source.spawn(scope, &mut [], send_ports, state, join_handles);
            },
            State::Done => unreachable!(),
        }
    }
}
