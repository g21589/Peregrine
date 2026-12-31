//! Keeps jemalloc's unused (dirty) pages under [`polars_config::get_ooc_max_dirty_bytes`],
//! and the tracked memory plus those pages under
//! [`polars_config::get_ooc_dirty_limit_bytes`]. jemalloc calls the hook before
//! an allocation takes pages that are not resident, and purges the returned
//! number of bytes of dirty pages first. The tracked memory counts a reallocation
//! at its new size, so the old allocations that moving reallocations still hold
//! are added separately.
//!
//! While there is a [`PeakGuard`], more dirty pages are allowed.
//!
//! mimalloc, the allocator on Windows, has no such hook. It returns unused pages after
//! some milliseconds instead of a second.

use std::sync::atomic::{AtomicUsize, Ordering};

static NUM_PEAK_GUARDS: AtomicUsize = AtomicUsize::new(0);

/// Marks that an operation runs until this is dropped. The allocator then keeps more unused memory,
/// but not so much that the process takes more than it already did during the operation.
pub struct PeakGuard(());

impl PeakGuard {
    #[expect(clippy::new_without_default)]
    pub fn new() -> Self {
        if NUM_PEAK_GUARDS.fetch_add(1, Ordering::Relaxed) == 0 {
            start_peak();
        }
        Self(())
    }
}

impl Drop for PeakGuard {
    fn drop(&mut self) {
        if NUM_PEAK_GUARDS.fetch_sub(1, Ordering::Relaxed) == 1 {
            end_peak();
        }
    }
}

#[cfg(all(
    feature = "fast_alloc",
    target_family = "unix",
    not(target_os = "emscripten"),
))]
mod jemalloc {
    use std::ffi::{c_char, c_void};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    use tikv_jemalloc_sys as jemalloc_sys;

    use crate::estimate_memory_usage;

    /// Purged on top of the excess, so that the next allocations don't purge again.
    const SLACK_BYTES: u64 = 8 << 20;

    /// Fewer dirty pages than this are not worth visiting every arena for.
    const MIN_PURGE_BYTES: u64 = 4 << 20;

    /// By default, jemalloc makes four arenas per core. Memory that was freed in one of them does
    /// not serve allocations in another, so with the large, short-lived buffers of the engine most
    /// of it lies idle. With an arena for four cores, queries take the same time.
    ///
    /// But threads would wait for each other to allocate a few bytes, for the rows of each of many
    /// groups. So each arena has the slabs for small allocations four times.
    ///
    /// jemalloc also adds a page to every allocation of 16 KB or more, to give them different
    /// positions in the cache. Columns of compressed blocks are often not much larger than that.
    ///
    /// jemalloc reads this when it starts. The environment variable `_RJEM_MALLOC_CONF` goes first.
    #[used]
    #[unsafe(export_name = "_rjem_malloc_conf")]
    static MALLOC_CONF: Option<&'static c_char> =
        Some(unsafe { &*c"narenas_ratio:0.25,bin_shards:1-4096:4,cache_oblivious:false".as_ptr() });

    static INSTALLED: AtomicBool = AtomicBool::new(false);

    /// The most memory in use, with the dirty pages, since the first of the [`PeakGuard`]s was made.
    /// Zero if there are none.
    static PEAK: AtomicU64 = AtomicU64::new(0);
    /// Whether there were more dirty pages than allowed, as the memory in use was below the peak.
    static KEPT_PAGES: AtomicBool = AtomicBool::new(false);

    pub(super) fn start_peak() {
        PEAK.store(estimate_memory_usage().max(1), Ordering::Relaxed);
    }

    pub(super) fn end_peak() {
        PEAK.store(0, Ordering::Relaxed);
        if KEPT_PAGES.swap(false, Ordering::Relaxed) {
            release_unused_memory();
        }
    }

    type PurgeBeforeGrowHook = extern "C" fn(usize, usize, usize) -> usize;

    /// Runs inside malloc, so it must not allocate. The allocator counts an allocation
    /// before calling jemalloc, so the usage already includes it.
    extern "C" fn purge_before_grow(
        _size: usize,
        dirty_bytes: usize,
        ralloc_move_bytes: usize,
    ) -> usize {
        let dirty_bytes = dirty_bytes as u64;
        let usage = estimate_memory_usage() + dirty_bytes + ralloc_move_bytes as u64;
        let mut too_many = dirty_bytes.saturating_sub(polars_config::get_ooc_max_dirty_bytes());
        // An operation does not take less memory if pages are returned after it needed the most.
        // But this interrupts all threads, and most of the pages are soon needed again.
        let peak = PEAK.load(Ordering::Relaxed);
        if peak > 0 && too_many > usage.saturating_sub(peak) {
            KEPT_PAGES.store(true, Ordering::Relaxed);
            too_many = usage.saturating_sub(peak);
        }
        let excess = usage
            .saturating_sub(polars_config::get_ooc_dirty_limit_bytes())
            .max(too_many);
        let mut purge = (excess + SLACK_BYTES).min(dirty_bytes);
        if excess == 0 || purge < MIN_PURGE_BYTES {
            purge = 0;
        }
        // Unless the last guard was dropped in the meantime.
        let new_peak = |peak: u64| (peak > 0).then(|| peak.max(usage - purge));
        let _ = PEAK.try_update(Ordering::Relaxed, Ordering::Relaxed, new_peak);
        purge.try_into().unwrap_or(usize::MAX)
    }

    /// Returns all unused memory to the system, rather than after some seconds.
    pub fn release_unused_memory() {
        // The name of all arenas is `MALLCTL_ARENAS_ALL`. If this fails, pages are returned later.
        unsafe {
            jemalloc_sys::mallctl(
                c"arena.4096.purge".as_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            );
        }
    }

    /// Called from the allocator, so it must not allocate or read the config.
    pub(crate) fn install() {
        if INSTALLED.swap(true, Ordering::Relaxed) {
            return;
        }
        let mut hook: PurgeBeforeGrowHook = purge_before_grow;
        // Without the hook, dirty pages are only returned by decay.
        unsafe {
            jemalloc_sys::mallctl(
                c"experimental.hooks.purge_before_grow_v2".as_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                (&raw mut hook).cast::<c_void>(),
                size_of::<PurgeBeforeGrowHook>(),
            );
        }
    }
}

#[cfg(all(
    feature = "fast_alloc",
    target_family = "unix",
    not(target_os = "emscripten"),
))]
pub(crate) use jemalloc::install;
#[cfg(all(
    feature = "fast_alloc",
    target_family = "unix",
    not(target_os = "emscripten"),
))]
pub use jemalloc::release_unused_memory;
#[cfg(all(
    feature = "fast_alloc",
    target_family = "unix",
    not(target_os = "emscripten"),
))]
use jemalloc::{end_peak, start_peak};

#[cfg(all(
    feature = "fast_alloc",
    any(not(target_family = "unix"), target_os = "emscripten"),
))]
mod mimalloc {
    use std::sync::atomic::{AtomicBool, Ordering};

    /// `mi_option_purge_delay` in `mimalloc.h`: milliseconds until unused pages are returned.
    const PURGE_DELAY: libmimalloc_sys::mi_option_t = 15;

    /// Without any delay, queries take 10% longer, as most pages are soon needed again.
    const PURGE_DELAY_MS: i32 = 10;

    static INSTALLED: AtomicBool = AtomicBool::new(false);

    /// Returns the unused memory of this thread, also from pages that it keeps for later.
    pub fn release_unused_memory() {
        unsafe { libmimalloc_sys::mi_collect(true) }
    }

    /// Called from the allocator, so it must not allocate or read the config.
    pub(crate) fn install() {
        if !INSTALLED.swap(true, Ordering::Relaxed) {
            // Does nothing if the user has set `MIMALLOC_PURGE_DELAY`.
            unsafe { libmimalloc_sys::mi_option_set_default(PURGE_DELAY, PURGE_DELAY_MS) };
        }
    }
}

#[cfg(all(
    feature = "fast_alloc",
    any(not(target_family = "unix"), target_os = "emscripten"),
))]
pub(crate) use mimalloc::install;
#[cfg(all(
    feature = "fast_alloc",
    any(not(target_family = "unix"), target_os = "emscripten"),
))]
pub use mimalloc::release_unused_memory;

#[cfg(not(all(
    feature = "fast_alloc",
    target_family = "unix",
    not(target_os = "emscripten"),
)))]
fn start_peak() {}

#[cfg(not(all(
    feature = "fast_alloc",
    target_family = "unix",
    not(target_os = "emscripten"),
)))]
fn end_peak() {}

/// The allocator of the system decides when to return unused memory.
#[cfg(not(feature = "fast_alloc"))]
pub fn release_unused_memory() {}

#[cfg(not(feature = "fast_alloc"))]
pub(crate) fn install() {}
