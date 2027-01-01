use std::fmt;
use std::sync::Arc;

use polars_async::executor::{JoinHandle, TaskPriority, TaskScope};
use polars_async::primitives::wait_group::WaitGroup;
use polars_core::frame::DataFrame;
#[cfg(feature = "rolling_window")]
use polars_core::prelude::{RollingOptionsFixedWindow, Series};
use polars_core::schema::SchemaRef;
use polars_error::{PolarsError, PolarsResult};
#[cfg(feature = "rolling_window")]
use polars_plan::callback::PlanCallback;
use polars_plan::dsl::ColumnsUdf;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::relaxed_cell::RelaxedCell;

use super::ComputeNode;
use crate::DEFAULT_DISTRIBUTOR_BUFFER_SIZE;
use crate::execute::StreamingExecutionState;
use crate::graph::PortState;
use crate::morsel::{Morsel, MorselSeq, SourceToken};
use crate::pipe::{RecvPort, SendPort};
use crate::utils::morsel_distributor::morsel_distributor;

const MIN_BATCH_LEN: u64 = 1 << 16;

/// The rows `[i + offset, i + offset + length)` form the window of row `i`, clipped to the input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RollingFixedWindow {
    pub offset: i64,
    pub length: usize,
}

impl RollingFixedWindow {
    /// The number of rows after row `i` that the window of row `i` needs.
    fn ahead(&self) -> u64 {
        (self.offset + self.length as i64 - 1).max(0) as u64
    }

    /// The number of rows before row `i` that the window of row `i` needs.
    fn behind(&self) -> u64 {
        (-self.offset).max(0) as u64
    }
}

impl fmt::Display for RollingFixedWindow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let end = self.offset + self.length as i64;
        write!(f, "{}..{end}", self.offset)
    }
}

/// What computes the values of the rows of a batch.
#[derive(Clone, Debug)]
pub enum RollingFunction {
    /// Computes those of all rows, also of the rows around those that are sent.
    Batch(Arc<dyn ColumnsUdf>),
    /// A function of the user that is called for the window of each row.
    #[cfg(feature = "rolling_window")]
    EachWindow(PlanCallback<Series, Series>, RollingOptionsFixedWindow),
}

impl RollingFunction {
    /// Whether the calls must not run at the same time: they would wait for the lock of Python at
    /// every call, which takes longer than the calls.
    fn is_serial(&self) -> bool {
        match self {
            #[cfg(all(feature = "python", feature = "rolling_window"))]
            Self::EachWindow(PlanCallback::Python(_), _) => true,
            _ => false,
        }
    }
}

/// Applies a function to consecutive rows, where the output of each row only depends on the rows
/// in its window.
///
/// The function is applied to contiguous batches of rows and must return one value per row, with
/// the windows truncated at the edges of the batch. A batch has the same rows however the input is
/// split: functions that update their result from one window to the next round differently if they
/// start at another row.
pub struct RollingFixedWindowNode {
    func: RollingFunction,
    window: RollingFixedWindow,
    output_name: PlSmallStr,

    /// The input rows `[buf_start, buf_start + buf.height())`.
    buf: DataFrame,
    buf_start: u64,
    /// The first row that has not been sent yet.
    next_row: u64,
    is_finished: bool,

    seq: MorselSeq,
    seq_offset: Arc<RelaxedCell<u64>>,
}

impl RollingFixedWindowNode {
    pub fn new(
        func: RollingFunction,
        window: RollingFixedWindow,
        output_name: PlSmallStr,
        schema: SchemaRef,
    ) -> Self {
        Self {
            func,
            window,
            output_name,
            buf: DataFrame::empty_with_arc_schema(schema),
            buf_start: 0,
            next_row: 0,
            is_finished: false,
            seq: MorselSeq::default(),
            seq_offset: Arc::default(),
        }
    }

    /// The number of rows that a batch sends, except for the last one.
    fn batch_len(&self) -> u64 {
        // Every batch also computes up to `behind + ahead + 1` rows around the rows that it sends.
        // This keeps the overhead at most 25%.
        MIN_BATCH_LEN.max(4 * (self.window.behind() + self.window.ahead() + 1))
    }

    /// Returns the rows to apply the function to, together with the first row of its output to
    /// send, if enough rows are there.
    fn next_batch(&mut self) -> Option<(DataFrame, usize)> {
        let end = self.next_row + self.batch_len();
        let batch_end = end + self.window.ahead();
        if self.buf_start + (self.buf.height() as u64) < batch_end {
            return None;
        }
        let batch = self.buf.slice(0..(batch_end - self.buf_start) as usize);
        let out_offset = (self.next_row - self.buf_start) as usize;
        self.next_row = end;

        // Some functions limit the window size to the batch size, so the next batch starts at
        // least a full window earlier. This also holds the rows behind.
        let keep_start = end
            .saturating_sub(self.window.length as u64)
            .max(self.buf_start);
        self.buf = self
            .buf
            .slice((keep_start - self.buf_start) as usize..self.buf.height());
        self.buf_start = keep_start;

        Some((batch, out_offset))
    }

    fn evaluate(
        func: &RollingFunction,
        output_name: &PlSmallStr,
        batch: DataFrame,
        out_offset: usize,
        out_len: usize,
    ) -> PolarsResult<DataFrame> {
        let mut columns = batch.into_columns();
        let out = match func {
            RollingFunction::Batch(func) => {
                let out = func.call_udf(&mut columns)?;
                out.slice((out_offset, out_len))
            },
            #[cfg(feature = "rolling_window")]
            RollingFunction::EachWindow(func, options) => {
                let column = &columns[0];
                let rows = out_offset..out_offset.saturating_add(out_len).min(column.len());
                polars_expr::dispatch::rolling_map(column, options.clone(), func, rows)?
            },
        };
        Ok(out.with_name(output_name.clone()).into_frame())
    }
}

impl ComputeNode for RollingFixedWindowNode {
    fn name(&self) -> &str {
        "rolling-fixed-window-function"
    }

    fn update_state(
        &mut self,
        recv: &mut [PortState],
        send: &mut [PortState],
        _state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        assert!(recv.len() == 1 && send.len() == 1);

        if send[0] == PortState::Done {
            recv[0] = PortState::Done;
            self.is_finished = true;
            self.buf = self.buf.clear();
        } else if recv[0] == PortState::Done {
            send[0] = if self.is_finished {
                PortState::Done
            } else {
                PortState::Ready
            };
        } else {
            recv.swap_with_slice(send);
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
        assert!(recv_ports.len() == 1 && send_ports.len() == 1);

        let Some(recv) = recv_ports[0].take() else {
            // The input is finished, send all remaining rows.
            let mut send = send_ports[0].take().unwrap().serial();
            join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                self.is_finished = true;
                let buf_end = self.buf_start + self.buf.height() as u64;
                if self.next_row < buf_end {
                    let out_offset = (self.next_row - self.buf_start) as usize;
                    let batch = std::mem::take(&mut self.buf);
                    let df = Self::evaluate(
                        &self.func,
                        &self.output_name,
                        batch,
                        out_offset,
                        usize::MAX,
                    )?;
                    let seq = self.seq.successor().offset_by_u64(self.seq_offset.load());
                    _ = send
                        .send(Morsel::new_unregistered(df, seq, SourceToken::new()))
                        .await;
                }

                Ok(())
            }));
            return;
        };

        let mut recv = recv.serial();
        if self.func.is_serial() {
            let mut send = send_ports[0].take().unwrap().serial();
            join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                let wg = WaitGroup::default();
                while let Ok(morsel) = recv.recv().await {
                    let (sf, seq, source_token, wait_token) = morsel.into_inner();
                    let df = sf.into_df().await;
                    self.seq = seq;
                    drop(wait_token);
                    self.buf.vstack_mut_owned(df)?;

                    let batch_len = self.batch_len() as usize;
                    let mut is_first = true;
                    while let Some((batch, out_offset)) = self.next_batch() {
                        let df = Self::evaluate(
                            &self.func,
                            &self.output_name,
                            batch,
                            out_offset,
                            batch_len,
                        )?;
                        if !std::mem::take(&mut is_first) {
                            self.seq_offset.store(self.seq_offset.load() + 1);
                        }
                        let seq = seq.offset_by_u64(self.seq_offset.load());
                        let mut morsel = Morsel::new_unregistered(df, seq, source_token.clone());
                        morsel.set_consume_token(wg.token());
                        if send.send(morsel).await.is_err() {
                            return Ok(());
                        }
                        wg.wait().await;
                    }
                }
                Ok(())
            }));
            return;
        }
        let send = send_ports[0].take().unwrap().parallel();

        let (mut distributor, rxs) = morsel_distributor(
            send.len(),
            *DEFAULT_DISTRIBUTOR_BUFFER_SIZE,
            self.seq_offset.clone(),
        );

        // Worker tasks.
        //
        // These apply the function to the batches.
        join_handles.extend(rxs.into_iter().zip(send).map(|(mut rx, mut tx)| {
            let wg = WaitGroup::default();
            let func = self.func.clone();
            let output_name = self.output_name.clone();
            scope.spawn_task(TaskPriority::High, async move {
                while let Ok((mut morsel, (out_offset, out_len))) = rx.recv().await {
                    morsel = morsel
                        .try_map::<PolarsError, _>(|df| {
                            Self::evaluate(&func, &output_name, df, out_offset, out_len)
                        })
                        .await?;
                    morsel.set_consume_token(wg.token());

                    if tx.send(morsel).await.is_err() {
                        break;
                    }
                    wg.wait().await;
                }

                Ok(())
            })
        }));

        // Distributor task.
        //
        // This buffers the input and cuts it into batches.
        join_handles.push(scope.spawn_task(TaskPriority::High, async move {
            while let Ok(morsel) = recv.recv().await {
                let (sf, seq, source_token, wait_token) = morsel.into_inner();
                let df = sf.into_df().await;
                self.seq = seq;
                drop(wait_token);

                if df.height() == 0 {
                    continue;
                }

                self.buf.vstack_mut_owned(df)?;

                let batch_len = self.batch_len() as usize;
                while let Some((batch, out_offset)) = self.next_batch() {
                    let morsel = Morsel::new_unregistered(batch, seq, source_token.clone());
                    if distributor
                        .send((morsel, (out_offset, batch_len)))
                        .await
                        .is_err()
                    {
                        return Ok(());
                    }
                }
            }

            Ok(())
        }));
    }
}
