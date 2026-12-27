//! Makes the values of a range, such as that of `int_range`, one morsel after another.

use std::sync::atomic::{AtomicU64, Ordering};

use polars_core::prelude::*;
use polars_core::schema::Schema;
use polars_core::series::IsSorted;
use polars_core::with_match_physical_integer_polars_type;
use polars_defs::expr::ClosedInterval;
use polars_defs::time::duration::Duration;
use polars_defs::time::group_by::ClosedWindow;
use polars_plan::plans::IRRangeFunction;
use polars_plan::prelude::DateRangeArgs;
use polars_utils::pl_str::PlSmallStr;

use super::compute_node_prelude::*;
use super::in_memory_sink::InMemorySinkNode;
use super::in_memory_source::{InMemorySourceNode, spawn_in_memory_senders};
use crate::expression::StreamExpr;
use crate::morsel::{InFlightLimit, MorselSeq, get_ideal_morsel_size};

/// Whether a [`RangeNode`] can make the values of this function.
pub fn is_range(function: &IRRangeFunction) -> bool {
    use IRRangeFunction::*;
    match function {
        IntRange { .. } | LinearSpace { .. } => true,
        DateRange { arg_type, .. } | DatetimeRange { arg_type, .. } => {
            matches!(arg_type, DateRangeArgs::StartEndInterval)
        },
        TimeRange { .. } => true,
        _ => false,
    }
}

/// How to compute the value in any row.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Values {
    /// `start + i * step`
    Int {
        start: i64,
        step: i64,
    },
    /// `i * step + start`, and `last` in the last row.
    Float32 {
        start: f32,
        step: f32,
        last: f32,
    },
    Float64 {
        start: f64,
        step: f64,
        last: f64,
    },
}

#[derive(Debug)]
struct Range {
    values: Values,
    len: usize,
    /// The type in which the values are computed, and that of the result.
    computed_dtype: DataType,
    dtype: DataType,
    sorted: IsSorted,
}

impl Range {
    /// Returns the range with these arguments, which are those of the function in its only row.
    /// Returns `None` if the function has to compute it.
    fn new(function: &IRRangeFunction, args: &DataFrame) -> Option<Self> {
        if args.height() != 1 {
            return None;
        }
        let value = |i: usize| args.columns()[i].get(0).ok().filter(|v| !v.is_null());
        match function {
            IRRangeFunction::IntRange { step, dtype } => {
                let start = value(0)?.extract::<i64>()?;
                let end = value(1)?.extract::<i64>()?;
                if *step == 0 || *step == i64::MIN {
                    return None;
                }
                let span = if *step > 0 {
                    end as i128 - start as i128
                } else {
                    start as i128 - end as i128
                };
                let len = span.max(0) as u128;
                let len = len.div_ceil(step.unsigned_abs() as u128);
                Some(Self {
                    values: Values::Int { start, step: *step },
                    len: usize::try_from(len).ok()?,
                    computed_dtype: dtype.clone(),
                    dtype: dtype.clone(),
                    sorted: if end < start {
                        IsSorted::Descending
                    } else {
                        IsSorted::Ascending
                    },
                })
            },
            IRRangeFunction::LinearSpace { closed } => {
                let (start, end) = (value(0)?, value(1)?);
                let len = value(2)?.extract::<u64>().filter(|len| *len >= 2)?;
                match (start.dtype(), end.dtype()) {
                    (DataType::Float32, DataType::Float32) => {
                        let (start, end) = (start.extract::<f32>()?, end.extract::<f32>()?);
                        Self::linear_space_f32(start, end, len, *closed)
                    },
                    (a, b) if a.is_primitive_numeric() && b.is_primitive_numeric() => {
                        let (start, end) = (start.extract::<f64>()?, end.extract::<f64>()?);
                        Self::linear_space_f64(start, end, len, *closed)
                    },
                    _ => None,
                }
            },
            IRRangeFunction::DateRange {
                interval, closed, ..
            } => {
                let dtype = DataType::Datetime(TimeUnit::Microseconds, None);
                let arg = |i: usize| {
                    let arg = args.columns()[i].cast(&dtype).ok()?;
                    arg.to_physical_repr().get(0).ok()?.extract::<i64>()
                };
                Self::time_range(
                    arg(0)?,
                    arg(1)?,
                    (*interval)?,
                    *closed,
                    dtype.clone(),
                    DataType::Date,
                )
            },
            IRRangeFunction::DatetimeRange {
                interval, closed, ..
            } => {
                let arg = |i: usize| {
                    let arg = args.columns()[i].to_physical_repr();
                    arg.get(0).ok()?.extract::<i64>()
                };
                let dtype = args.columns()[0].dtype();
                if !dtype.is_datetime() || args.columns()[1].dtype() != dtype {
                    return None;
                }
                let (start, end) = (arg(0)?, arg(1)?);
                Self::time_range(
                    start,
                    end,
                    (*interval)?,
                    *closed,
                    dtype.clone(),
                    dtype.clone(),
                )
            },
            IRRangeFunction::TimeRange { interval, closed } => {
                let dtype = DataType::Time;
                let arg = |i: usize| {
                    let arg = args.columns()[i].cast(&dtype).ok()?;
                    arg.to_physical_repr().get(0).ok()?.extract::<i64>()
                };
                Self::time_range(
                    arg(0)?,
                    arg(1)?,
                    *interval,
                    *closed,
                    dtype.clone(),
                    dtype.clone(),
                )
            },
            _ => None,
        }
    }

    /// As `datetime_range_impl` for intervals that always take the same time.
    fn time_range(
        start: i64,
        end: i64,
        interval: Duration,
        closed: ClosedWindow,
        computed_dtype: DataType,
        dtype: DataType,
    ) -> Option<Self> {
        let (time_unit, time_zone) = match &computed_dtype {
            DataType::Datetime(time_unit, time_zone) => (*time_unit, time_zone.as_ref()),
            _ => (TimeUnit::Nanoseconds, None),
        };
        if start > end
            || interval.negative
            || interval.is_zero()
            || !interval.is_constant_duration(time_zone)
        {
            return None;
        }
        let step = interval.duration(time_unit);
        if step <= 0 {
            return None;
        }
        let first = match closed {
            ClosedWindow::Both | ClosedWindow::Left => start,
            ClosedWindow::Right | ClosedWindow::None => start.checked_add(step)?,
        };
        let span = end as i128 - first as i128;
        let len = match closed {
            ClosedWindow::Both | ClosedWindow::Right if span >= 0 => span / step as i128 + 1,
            ClosedWindow::Left | ClosedWindow::None if span > 0 => {
                (span + step as i128 - 1) / step as i128
            },
            _ => 0,
        };
        Some(Self {
            values: Values::Int { start: first, step },
            len: usize::try_from(len).ok()?,
            computed_dtype,
            dtype,
            sorted: IsSorted::Ascending,
        })
    }

    fn get(&self, offset: usize, len: usize) -> PolarsResult<Column> {
        let len = len.min(self.len - offset);
        let name = PlSmallStr::EMPTY;
        let rows = offset as u64..(offset + len) as u64;
        let last_row = self.len as u64 - 1;
        let mut values = match self.values {
            Values::Int { start, step } => {
                // The values are in the range of the type, even if a product is not.
                let values = rows.map(|i| start.wrapping_add(step.wrapping_mul(i as i64)));
                let physical = self.computed_dtype.to_physical();
                with_match_physical_integer_polars_type!(physical, |$T| {
                    let values = values.map(|v| v as <$T as PolarsNumericType>::Native);
                    ChunkedArray::<$T>::from_iter_values(name, values).into_series()
                })
            },
            Values::Float32 { start, step, last } => {
                let value = |i| {
                    if i == last_row {
                        last
                    } else {
                        i as f32 * step + start
                    }
                };
                Float32Chunked::from_iter_values(name, rows.map(value)).into_series()
            },
            Values::Float64 { start, step, last } => {
                let value = |i| {
                    if i == last_row {
                        last
                    } else {
                        i as f64 * step + start
                    }
                };
                Float64Chunked::from_iter_values(name, rows.map(value)).into_series()
            },
        };
        values.set_sorted_flag(self.sorted);
        // SAFETY: the values were computed in the physical type.
        let values = unsafe { values.from_physical_unchecked(&self.computed_dtype)? };
        Ok(if self.dtype == self.computed_dtype {
            values.into_column()
        } else {
            values.cast(&self.dtype)?.into_column()
        })
    }
}

macro_rules! linear_space {
    ($name:ident, $float:ty, $values:ident, $dtype:ident) => {
        impl Range {
            #[doc = concat!("As `new_", stringify!($name), "` for at least two values.")]
            fn $name(start: $float, end: $float, len: u64, closed: ClosedInterval) -> Option<Self> {
                let sorted = if end < start {
                    IsSorted::Descending
                } else {
                    IsSorted::Ascending
                };
                let span = end - start;
                let (start, step, last) = match closed {
                    ClosedInterval::None => {
                        let step = span / (len + 1) as $float;
                        (start + step, step, end - step)
                    },
                    ClosedInterval::Left => {
                        (start, span / len as $float, end - span / len as $float)
                    },
                    ClosedInterval::Right => {
                        (start + span / len as $float, span / len as $float, end)
                    },
                    ClosedInterval::Both => (start, span / (len - 1) as $float, end),
                };
                Some(Self {
                    values: Values::$values { start, step, last },
                    len: usize::try_from(len).ok()?,
                    computed_dtype: DataType::$dtype,
                    dtype: DataType::$dtype,
                    sorted,
                })
            }
        }
    };
}
linear_space!(linear_space_f32, f32, Float32, Float32);
linear_space!(linear_space_f64, f64, Float64, Float64);

enum State {
    /// Waits for the arguments.
    Sink(InMemorySinkNode),
    Range {
        range: Range,
        seq: AtomicU64,
    },
    /// A result that the function computed.
    Source(InMemorySourceNode),
    Done,
}

pub struct RangeNode {
    function: IRRangeFunction,
    /// Computes the whole range from the arguments.
    whole: StreamExpr,
    output_schema: Arc<Schema>,
    state: State,
}

impl RangeNode {
    /// The input has the arguments of `function` in this order.
    pub fn new(
        function: IRRangeFunction,
        whole: StreamExpr,
        input_schema: Arc<Schema>,
        output_schema: Arc<Schema>,
    ) -> Self {
        assert_eq!(output_schema.len(), 1);
        Self {
            function,
            whole,
            output_schema,
            state: State::Sink(InMemorySinkNode::new(input_schema, None)),
        }
    }
}

impl ComputeNode for RangeNode {
    fn name(&self) -> &str {
        "range"
    }

    fn update_state(
        &mut self,
        recv: &mut [PortState],
        send: &mut [PortState],
        state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        assert!(recv.len() == 1 && send.len() == 1);
        if send[0] == PortState::Done {
            self.state = State::Done;
        }
        if let State::Sink(sink) = &mut self.state
            && recv[0] == PortState::Done
        {
            let args = sink.get_output()?.unwrap();
            self.state = match Range::new(&self.function, &args) {
                Some(range) => State::Range {
                    range,
                    seq: AtomicU64::new(0),
                },
                None => {
                    let values = (self.whole)
                        .evaluate_blocking(&args, &state.in_memory_exec_state)?
                        .into_column();
                    let df = DataFrame::new(values.len(), vec![values])?;
                    let source = InMemorySourceNode::new(Arc::new(df), MorselSeq::default());
                    State::Source(source)
                },
            };
        }
        if let State::Range { range, seq } = &self.state {
            // At least one morsel, as from other sources.
            let seq = seq.load(Ordering::Relaxed);
            if seq > 0 && seq as usize * get_ideal_morsel_size() >= range.len {
                self.state = State::Done;
            }
        }
        match &mut self.state {
            State::Sink(sink) => {
                sink.update_state(recv, &mut [], state)?;
                send[0] = PortState::Blocked;
            },
            State::Range { .. } => {
                recv[0] = PortState::Done;
                send[0] = PortState::Ready;
            },
            State::Source(source) => {
                recv[0] = PortState::Done;
                source.update_state(&mut [], send, state)?;
            },
            State::Done => {
                recv[0] = PortState::Done;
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
        state: &'s StreamingExecutionState,
        join_handles: &mut Vec<JoinHandle<PolarsResult<()>>>,
    ) {
        match &mut self.state {
            State::Sink(sink) => sink.spawn(scope, recv_ports, &mut [], state, join_handles),
            State::Range { range, seq } => {
                let (range, seq) = (&*range, &*seq);
                let (name, _) = self.output_schema.get_at_index(0).unwrap();
                let senders = send_ports[0].take().unwrap().parallel();
                let limit = InFlightLimit::default_size(senders.len());
                let morsel_size = get_ideal_morsel_size();
                spawn_in_memory_senders(
                    scope,
                    senders,
                    seq,
                    MorselSeq::default(),
                    limit,
                    move |seq| {
                        let offset = seq as usize * morsel_size;
                        let get = || {
                            if offset >= range.len && seq > 0 {
                                return Ok(None);
                            }
                            let values = range.get(offset, morsel_size)?;
                            let values = values.with_name(name.clone());
                            DataFrame::new(values.len(), vec![values]).map(Some)
                        };
                        std::future::ready(get())
                    },
                    join_handles,
                );
            },
            State::Source(source) => source.spawn(scope, &mut [], send_ports, state, join_handles),
            State::Done => unreachable!(),
        }
    }
}
