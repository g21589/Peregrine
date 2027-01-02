//! Sends the rows of several inputs one after another, those of each from the last to the first.
//!
//! If the inputs are blocks of rows from the last to the first, this reverses all rows, but holds
//! only the rows of two blocks at a time.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use parking_lot::Mutex;
use polars_core::schema::SchemaRef;
use polars_ooc::{CompressedFrame, SharedTables};

use super::compute_node_prelude::*;
use super::in_memory_source::spawn_in_memory_senders;
use crate::morsel::InFlightLimit;
use crate::utils::frame_size::size_in_memory;

/// From this size on, the rows of a block are kept compressed.
const MAX_PLAIN_BYTES: usize = 128 << 20;

enum Frame {
    Plain(DataFrame),
    Compressed(CompressedFrame),
}

/// The rows of an input that arrived so far.
#[derive(Default)]
struct Block {
    frames: Mutex<Vec<(MorselSeq, Frame)>>,
    bytes: AtomicUsize,
    tables: SharedTables,
}

impl Block {
    fn insert(&self, seq: MorselSeq, df: DataFrame) {
        let size = size_in_memory(&df);
        let frame = if self.bytes.fetch_add(size, Ordering::Relaxed) + size <= MAX_PLAIN_BYTES {
            Frame::Plain(df)
        } else {
            Frame::Compressed(CompressedFrame::new_similar(&df, &self.tables))
        };
        self.frames.lock().push((seq, frame));
    }
}

/// The rows of an input that are sent. Every frame is taken once.
struct Reversed {
    frames: Vec<Mutex<Option<Frame>>>,
    num_sent: AtomicU64,
}

impl Reversed {
    fn new(block: Block) -> Self {
        let mut frames = block.frames.into_inner();
        // Keeps the order of morsels with the same sequence number: they come from one pipeline.
        frames.sort_by_key(|(seq, _)| *seq);
        let frames = frames.into_iter().rev();
        Self {
            frames: frames.map(|(_, df)| Mutex::new(Some(df))).collect(),
            num_sent: AtomicU64::new(0),
        }
    }

    fn is_sent(&self) -> bool {
        self.num_sent.load(Ordering::Relaxed) >= self.frames.len() as u64
    }
}

pub struct ReversedBlocksNode {
    output_schema: SchemaRef,
    /// The number of the first input that can have more rows.
    next: usize,
    /// The rows of that input.
    block: Block,
    sending: Option<Reversed>,
    seq_offset: MorselSeq,
}

impl ReversedBlocksNode {
    pub fn new(output_schema: SchemaRef) -> Self {
        Self {
            output_schema,
            next: 0,
            block: Block::default(),
            sending: None,
            seq_offset: MorselSeq::default(),
        }
    }
}

impl ComputeNode for ReversedBlocksNode {
    fn name(&self) -> &str {
        "reversed-blocks"
    }

    fn memory_usage(&self) -> NodeMemoryUsage {
        match &self.sending {
            Some(_) => NodeMemoryUsage::Bounded,
            None => NodeMemoryUsage::Accumulating,
        }
    }

    fn update_state(
        &mut self,
        recv: &mut [PortState],
        send: &mut [PortState],
        _state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        assert!(send.len() == 1);
        if send[0] == PortState::Done {
            self.sending = None;
            self.block = Block::default();
            self.next = recv.len();
            recv.fill(PortState::Done);
            return Ok(());
        }

        if let Some(rows) = self.sending.take_if(|rows| rows.is_sent()) {
            self.seq_offset = self.seq_offset.offset_by_u64(rows.frames.len() as u64);
        }
        while self.sending.is_none() && self.next < recv.len() && recv[self.next] == PortState::Done
        {
            let rows = Reversed::new(std::mem::take(&mut self.block));
            self.sending = (!rows.frames.is_empty()).then_some(rows);
            self.next += 1;
        }

        for (i, recv) in recv.iter_mut().enumerate() {
            *recv = match i.cmp(&self.next) {
                std::cmp::Ordering::Less => PortState::Done,
                std::cmp::Ordering::Equal if *recv == PortState::Done => PortState::Done,
                std::cmp::Ordering::Equal => PortState::Ready,
                std::cmp::Ordering::Greater => PortState::Blocked,
            };
        }
        send[0] = if self.sending.is_some() {
            PortState::Ready
        } else if self.next < recv.len() {
            PortState::Blocked
        } else {
            PortState::Done
        };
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
        assert!(send_ports.len() == 1);
        if let Some(recv) = recv_ports.get_mut(self.next).and_then(Option::take) {
            let block = &self.block;
            for mut recv in recv.parallel() {
                join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                    while let Ok(morsel) = recv.recv().await {
                        let seq = morsel.seq();
                        let df = morsel.into_df().await;
                        if df.height() > 0 {
                            block.insert(seq, df);
                        }
                    }
                    Ok(())
                }));
            }
        }
        if let Some(send) = send_ports[0].take() {
            let Reversed { frames, num_sent } = self.sending.as_ref().unwrap();
            let schema = &self.output_schema;
            let senders = send.parallel();
            let limit = InFlightLimit::default_size(senders.len());
            spawn_in_memory_senders(
                scope,
                senders,
                num_sent,
                self.seq_offset,
                limit,
                move |i| async move {
                    let Some(df) = frames.get(i as usize) else {
                        return Ok(None);
                    };
                    let df = match df.lock().take().expect("sent once") {
                        Frame::Plain(df) => df,
                        Frame::Compressed(df) => df.decompress(),
                    };
                    let mut df = df.reverse();
                    df.ensure_matches_schema(schema)?;
                    Ok(Some(df))
                },
                join_handles,
            );
        }
    }
}
