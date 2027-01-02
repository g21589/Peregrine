mod codec;
mod compressed_frame;
mod dirty_limit;
mod global_alloc;
mod memory_grant;
mod memory_manager;
mod spill_context;
mod spill_frame;
mod spill_token;

pub use codec::CompressedNumbers;
pub use compressed_frame::{
    AscendingRows, CompressedChunks, CompressedFrame, RowRange, RowRef, RowRun, Rows, SharedTables,
    Split,
};
pub use dirty_limit::{PeakGuard, release_unused_memory};
pub use global_alloc::{Allocator, estimate_memory_usage};
pub use memory_grant::MemoryGrant;
pub use memory_manager::{MemoryReservation, QueryGuard, ResultMemory, memory_manager};
pub use spill_context::{
    LeastRecentSpillContext, MostRecentSpillContext, ParameterFreeSpillContext, RandomSpillContext,
    SpillContextParam, WeakSpillContext,
};
pub use spill_frame::{PinnedFrameMut, SpillFrame};
pub use spill_token::{PinnedMut, PinnedRef, SpillToken};

pub trait Spillable: Send + Sync + 'static {
    type Spilled;

    /// Estimates how many bytes this object takes up in memory.
    fn estimate_byte_size(&self) -> usize;

    /// Estimates how much memory spilling this object frees. This is less than its size if
    /// others hold the same data, as that stays in memory until all of them spill it.
    fn estimate_freed_bytes(&self) -> usize {
        self.estimate_byte_size()
    }

    /// Spills this value, returning a spilled representation.
    fn spill(&self, context_id: &str) -> impl Future<Output = Self::Spilled> + Send;

    /// Given a previously spilled representation
    fn unspill(location: &Self::Spilled) -> impl Future<Output = Self> + Send;

    /// The number of bytes a spilled representation takes up.
    fn spilled_bytes(_location: &Self::Spilled) -> u64 {
        0
    }
}

// Tests that change global spill or allocator state run one at a time.
#[cfg(test)]
fn test_lock() -> std::sync::MutexGuard<'static, ()> {
    static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}
