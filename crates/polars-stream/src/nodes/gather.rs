//! Reading rows of a stored input in another order. The rows are kept compressed.

use parking_lot::Mutex;
use polars_core::prelude::*;
use polars_ooc::{CompressedChunks, CompressedFrame, SharedTables};
use polars_ops::series::convert_and_bound_index;

use super::compute_node_prelude::*;

/// The rows of the input, while they arrive.
#[derive(Default)]
struct RowSink {
    morsels: Mutex<Vec<(MorselSeq, CompressedFrame)>>,
    tables: SharedTables,
}

impl RowSink {
    fn spawn<'s>(
        &'s self,
        scope: &'s TaskScope<'s, '_>,
        recv_port: RecvPort<'_>,
        join_handles: &mut Vec<JoinHandle<PolarsResult<()>>>,
    ) {
        for mut recv in recv_port.parallel() {
            join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                while let Ok(morsel) = recv.recv().await {
                    let seq = morsel.seq();
                    let df = morsel.into_df().await;
                    if df.height() > 0 {
                        let df = CompressedFrame::new_indexable(&df, &self.tables);
                        self.morsels.lock().push((seq, df));
                    }
                }
                Ok(())
            }));
        }
    }

    fn finish(&mut self, schema: &SchemaRef) -> StoredRows {
        let mut morsels = std::mem::take(self.morsels.get_mut());
        // Keeps the order of morsels with the same sequence number: they come from one pipeline.
        morsels.sort_by_key(|(seq, _)| *seq);
        let chunks: Vec<_> = morsels.into_iter().map(|(_, df)| df).collect();
        StoredRows {
            chunks: (!chunks.is_empty()).then(|| CompressedChunks::new(chunks)),
            schema: schema.clone(),
            names: schema.iter_names_cloned().collect(),
        }
    }
}

struct StoredRows {
    /// `None` if there are no rows.
    chunks: Option<CompressedChunks>,
    schema: SchemaRef,
    names: Vec<PlSmallStr>,
}

impl StoredRows {
    fn height(&self) -> usize {
        self.chunks.as_ref().map_or(0, |chunks| chunks.height())
    }

    /// Reads the rows with these numbers, and rows of nulls for nulls. Panics if there are not as
    /// many rows.
    fn take(&self, rows: &IdxCa) -> DataFrame {
        let Some(chunks) = &self.chunks else {
            assert_eq!(rows.null_count(), rows.len());
            return DataFrame::full_null(&self.schema, rows.len());
        };
        if !rows.has_nulls() {
            let rows = rows.rechunk();
            return chunks.take(rows.cont_slice().unwrap(), &self.names);
        }
        let valid: Vec<IdxSize> = rows.iter().flatten().collect();
        let df = chunks.take(&valid, &self.names);
        let mut position = 0..valid.len() as IdxSize;
        let positions: IdxCa = rows
            .iter()
            .map(|row| row.and_then(|_| position.next()))
            .collect_ca(PlSmallStr::EMPTY);
        // SAFETY: these are positions in `valid`.
        unsafe { df.take_unchecked_impl(&positions, false) }
    }
}

/// Reads the rows of the first input with the numbers from the second input.
pub struct GatherNode {
    state: GatherState,
    input_schema: SchemaRef,
    null_on_oob: bool,
}

enum GatherState {
    Sink(RowSink),
    Gather(StoredRows),
    Done,
}

impl GatherNode {
    pub fn new(input_schema: SchemaRef, null_on_oob: bool) -> Self {
        Self {
            state: GatherState::Sink(RowSink::default()),
            input_schema,
            null_on_oob,
        }
    }
}

impl ComputeNode for GatherNode {
    fn name(&self) -> &str {
        "gather"
    }

    fn update_state(
        &mut self,
        recv: &mut [PortState],
        send: &mut [PortState],
        _state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        assert!(recv.len() == 2 && send.len() == 1);

        // If the output doesn't want any more data, or there are no more indices,
        // transition to being done.
        if send[0] == PortState::Done || recv[1] == PortState::Done {
            self.state = GatherState::Done;
        }

        // If the payload input is done, transition to gathering.
        if recv[0] == PortState::Done
            && let GatherState::Sink(sink) = &mut self.state
        {
            self.state = GatherState::Gather(sink.finish(&self.input_schema));
        }

        match &mut self.state {
            GatherState::Sink(_) => {
                recv[0] = PortState::Ready;
                recv[1] = PortState::Blocked;
                send[0] = PortState::Blocked;
            },
            GatherState::Gather(_) => {
                recv[0] = PortState::Done;
                recv[1..2].swap_with_slice(send);
            },
            GatherState::Done => {
                recv.fill(PortState::Done);
                send[0] = PortState::Done;
            },
        }
        Ok(())
    }

    fn memory_usage(&self) -> NodeMemoryUsage {
        match self.state {
            GatherState::Sink(_) => NodeMemoryUsage::Accumulating,
            GatherState::Gather(_) => NodeMemoryUsage::HoldingUntilDone,
            GatherState::Done => NodeMemoryUsage::Bounded,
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
        assert!(recv_ports.len() == 2 && send_ports.len() == 1);

        match &self.state {
            GatherState::Sink(sink) => {
                assert!(recv_ports[1].is_none());
                sink.spawn(scope, recv_ports[0].take().unwrap(), join_handles)
            },
            GatherState::Gather(input) => {
                assert!(recv_ports[0].is_none());
                let receivers = recv_ports[1].take().unwrap().parallel();
                let senders = send_ports[0].take().unwrap().parallel();
                let null_on_oob = self.null_on_oob;

                for (mut recv, mut send) in receivers.into_iter().zip(senders) {
                    join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                        while let Ok(morsel) = recv.recv().await {
                            let morsel = morsel
                                .try_map(|idx_df| {
                                    assert!(idx_df.width() == 1);
                                    let idxs = idx_df.columns()[0].as_materialized_series();
                                    let height = input.height();
                                    let rows = convert_and_bound_index(idxs, height, null_on_oob)?;
                                    PolarsResult::Ok(input.take(&rows))
                                })
                                .await?;

                            if send.send(morsel).await.is_err() {
                                break;
                            }
                        }

                        Ok(())
                    }));
                }
            },
            GatherState::Done => unreachable!(),
        }
    }
}

#[cfg(feature = "random")]
pub mod sample {
    use std::sync::atomic::{AtomicU64, Ordering};

    use polars_core::chunked_array::random::sample_rows;

    use super::super::in_memory_source::spawn_in_memory_senders;
    use super::*;
    use crate::morsel::{InFlightLimit, get_ideal_morsel_size};

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum SampleSize {
        Rows(usize),
        Fraction(f64),
    }

    #[derive(Clone, Copy, Debug)]
    pub struct SampleOptions {
        pub size: SampleSize,
        pub with_replacement: bool,
        pub shuffle: Option<bool>,
        pub seed: Option<u64>,
    }

    /// Returns random rows of its input. These are the same ones that `Series::sample_n` takes.
    pub struct SampleNode {
        state: SampleState,
        input_schema: SchemaRef,
        options: SampleOptions,
    }

    enum SampleState {
        Sink(RowSink),
        Source {
            input: StoredRows,
            rows: IdxCa,
            num_sent: AtomicU64,
        },
        Done,
    }

    impl SampleNode {
        pub fn new(input_schema: SchemaRef, options: SampleOptions) -> Self {
            Self {
                state: SampleState::Sink(RowSink::default()),
                input_schema,
                options,
            }
        }
    }

    impl ComputeNode for SampleNode {
        fn name(&self) -> &str {
            "sample"
        }

        fn update_state(
            &mut self,
            recv: &mut [PortState],
            send: &mut [PortState],
            _state: &StreamingExecutionState,
        ) -> PolarsResult<()> {
            if send[0] == PortState::Done {
                self.state = SampleState::Done;
            }

            if recv[0] == PortState::Done
                && let SampleState::Sink(sink) = &mut self.state
            {
                let input = sink.finish(&self.input_schema);
                let options = &self.options;
                let height = input.height();
                let n = match options.size {
                    SampleSize::Rows(n) => n,
                    SampleSize::Fraction(fraction) => (height as f64 * fraction) as usize,
                };
                let (with_replacement, shuffle) = (options.with_replacement, options.shuffle);
                let rows = sample_rows(n, height, with_replacement, shuffle, options.seed)?;
                self.state = SampleState::Source {
                    input,
                    rows,
                    num_sent: AtomicU64::new(0),
                };
            }

            if let SampleState::Source { rows, num_sent, .. } = &self.state
                && num_sent.load(Ordering::Relaxed) as usize * get_ideal_morsel_size() >= rows.len()
            {
                self.state = SampleState::Done;
            }

            match &self.state {
                SampleState::Sink(_) => {
                    recv[0] = PortState::Ready;
                    send[0] = PortState::Blocked;
                },
                SampleState::Source { .. } => {
                    recv[0] = PortState::Done;
                    send[0] = PortState::Ready;
                },
                SampleState::Done => {
                    recv[0] = PortState::Done;
                    send[0] = PortState::Done;
                },
            }
            Ok(())
        }

        fn memory_usage(&self) -> NodeMemoryUsage {
            match self.state {
                SampleState::Sink(_) => NodeMemoryUsage::Accumulating,
                SampleState::Source { .. } => NodeMemoryUsage::HoldingUntilDone,
                SampleState::Done => NodeMemoryUsage::Bounded,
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
            match &self.state {
                SampleState::Sink(sink) => {
                    sink.spawn(scope, recv_ports[0].take().unwrap(), join_handles)
                },
                SampleState::Source {
                    input,
                    rows,
                    num_sent,
                } => {
                    let senders = send_ports[0].take().unwrap().parallel();
                    let limit = InFlightLimit::default_size(senders.len());
                    spawn_in_memory_senders(
                        scope,
                        senders,
                        num_sent,
                        MorselSeq::default(),
                        limit,
                        move |i| async move {
                            let offset = i as usize * get_ideal_morsel_size();
                            if offset >= rows.len() {
                                return Ok(None);
                            }
                            let rows = rows.slice((offset as i64, get_ideal_morsel_size()));
                            Ok(Some(input.take(&rows)))
                        },
                        join_handles,
                    );
                },
                SampleState::Done => unreachable!(),
            }
        }
    }
}
