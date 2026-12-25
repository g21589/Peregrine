use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

use super::compute_node_prelude::*;
use super::in_memory_source::spawn_in_memory_senders;
use crate::compressed_table::CompressedTable;
use crate::morsel::MorselSeq;

/// Decompresses rows of a [`CompressedTable`] when they are needed. Every block is a morsel.
pub struct CompressedSourceNode {
    table: CompressedTable,
    rows: Range<usize>,
    next_morsel: AtomicU64,
}

impl CompressedSourceNode {
    pub fn new(table: CompressedTable, rows: Range<usize>) -> Self {
        Self {
            table,
            rows,
            next_morsel: AtomicU64::new(0),
        }
    }
}

impl ComputeNode for CompressedSourceNode {
    fn name(&self) -> &str {
        "compressed-source"
    }

    fn update_state(
        &mut self,
        recv: &mut [PortState],
        send: &mut [PortState],
        _state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        assert!(recv.is_empty());
        assert!(send.len() == 1);
        let num_blocks = self.table.blocks_of(&self.rows).len() as u64;
        if send[0] == PortState::Done || self.next_morsel.load(Ordering::Relaxed) >= num_blocks {
            send[0] = PortState::Done;
            self.table = CompressedTable::default();
            self.rows = 0..0;
        } else {
            send[0] = PortState::Ready;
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
        assert!(recv_ports.is_empty() && send_ports.len() == 1);
        let senders = send_ports[0].take().unwrap().parallel();
        let (table, rows) = (&self.table, &self.rows);
        let blocks = table.blocks_of(rows);
        spawn_in_memory_senders(
            scope,
            senders,
            &self.next_morsel,
            MorselSeq::default(),
            move |seq| {
                let block = blocks.start + seq as usize;
                std::future::ready(Ok(
                    (block < blocks.end).then(|| table.read_block(block, rows))
                ))
            },
            join_handles,
        );
    }
}
