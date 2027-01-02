use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;
use polars_ooc::{CompressedFrame, SharedTables};

use super::compute_node_prelude::*;
use super::in_memory_source::spawn_in_memory_senders;
use crate::morsel::InFlightLimit;

enum ReverseState {
    Buffering(Mutex<Vec<(MorselSeq, CompressedFrame)>>, SharedTables),
    /// Every frame is taken once, the last one first.
    Emitting {
        frames: Vec<Mutex<Option<CompressedFrame>>>,
        num_sent: AtomicU64,
    },
    Done,
}

/// Keeps all rows compressed, and then sends them from the last to the first.
pub struct ReverseNode {
    state: ReverseState,
}

impl ReverseNode {
    pub fn new() -> Self {
        Self {
            state: ReverseState::Buffering(Mutex::default(), SharedTables::default()),
        }
    }
}

impl ComputeNode for ReverseNode {
    fn name(&self) -> &str {
        "reverse"
    }

    fn memory_usage(&self) -> NodeMemoryUsage {
        match &self.state {
            ReverseState::Buffering(..) => NodeMemoryUsage::Accumulating,
            ReverseState::Emitting { .. } => NodeMemoryUsage::Draining,
            ReverseState::Done => NodeMemoryUsage::Bounded,
        }
    }

    fn update_state(
        &mut self,
        recv: &mut [PortState],
        send: &mut [PortState],
        _state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        // Stop streaming if downstream says it is done.
        if send[0] == PortState::Done {
            self.state = ReverseState::Done;
        }

        if recv[0] == PortState::Done
            && let ReverseState::Buffering(frames, _) = &mut self.state
        {
            // Stop buffering and become a source.
            let mut frames = std::mem::take(frames.get_mut());
            // Keeps the order of morsels with the same sequence number: they come from one
            // pipeline.
            frames.sort_by_key(|(seq, _)| *seq);
            let frames = frames.into_iter().map(|(_, df)| Mutex::new(Some(df)));
            self.state = ReverseState::Emitting {
                frames: frames.collect(),
                num_sent: AtomicU64::new(0),
            };
        }

        if let ReverseState::Emitting { frames, num_sent } = &self.state
            && num_sent.load(Ordering::Relaxed) >= frames.len() as u64
        {
            self.state = ReverseState::Done
        }

        match &self.state {
            ReverseState::Buffering(..) => {
                recv[0] = PortState::Ready;
                send[0] = PortState::Blocked;
            },

            ReverseState::Emitting { .. } => {
                recv[0] = PortState::Done;
                send[0] = PortState::Ready
            },

            ReverseState::Done => {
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
        _state: &'s StreamingExecutionState,
        join_handles: &mut Vec<JoinHandle<PolarsResult<()>>>,
    ) {
        assert!(recv_ports.len() == 1 && send_ports.len() == 1);
        match &self.state {
            ReverseState::Buffering(frames, tables) => {
                assert!(send_ports[0].is_none());
                for mut recv in recv_ports[0].take().unwrap().parallel() {
                    join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                        while let Ok(morsel) = recv.recv().await {
                            let seq = morsel.seq();
                            let df = morsel.into_df().await;
                            if df.height() > 0 {
                                let df = CompressedFrame::new_similar(&df, tables);
                                frames.lock().push((seq, df));
                            }
                        }
                        Ok(())
                    }));
                }
            },

            ReverseState::Emitting { frames, num_sent } => {
                assert!(recv_ports[0].is_none());
                let senders = send_ports[0].take().unwrap().parallel();
                let limit = InFlightLimit::default_size(senders.len());
                spawn_in_memory_senders(
                    scope,
                    senders,
                    num_sent,
                    MorselSeq::default(),
                    limit,
                    move |i| async move {
                        let Some(i) = frames.len().checked_sub(i as usize + 1) else {
                            return Ok(None);
                        };
                        let df = frames[i].lock().take().expect("sent once");
                        Ok(Some(df.decompress().reverse()))
                    },
                    join_handles,
                );
            },

            ReverseState::Done => unreachable!(),
        }
    }
}
