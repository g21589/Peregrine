//! While an operation runs, unused memory is only returned if the process would take more than it
//! already did.
#![cfg(all(
    feature = "fast_alloc",
    target_family = "unix",
    not(target_os = "emscripten"),
))]

use polars_ooc::{Allocator, PeakGuard};

#[global_allocator]
static ALLOC: Allocator = Allocator;

const MIB: usize = 1 << 20;

type Hook = extern "C" fn(usize, usize, usize) -> usize;

fn polars_hook() -> Hook {
    let mut hook: Option<Hook> = None;
    let mut len = size_of::<Option<Hook>>();
    let result = unsafe {
        tikv_jemalloc_sys::mallctl(
            c"experimental.hooks.purge_before_grow_v2".as_ptr(),
            (&raw mut hook).cast(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    assert_eq!(result, 0);
    hook.expect("Polars did not install its hook")
}

#[test]
fn unused_memory_is_kept_below_the_peak() {
    // The first flush of a thread installs the hook.
    drop(Vec::<u8>::with_capacity(16 * MIB));
    let hook = polars_hook();
    let purged = |dirty: usize| hook(MIB, dirty * MIB, 0) / MIB;

    assert_eq!(purged(16), 0);
    assert!(purged(100) >= 60);

    let guard = PeakGuard::new();
    let rows = Vec::<u8>::with_capacity(200 * MIB);
    // More than before, so the limit holds.
    assert!(purged(100) >= 60);
    drop(rows);
    assert_eq!(purged(100), 0);
    {
        // The first one decides.
        let _guard = PeakGuard::new();
        assert_eq!(purged(100), 0);
    }
    assert_eq!(purged(100), 0);
    // Only what is above the peak, and some more for the next allocations.
    let excess = purged(400);
    assert!((160..=220).contains(&excess), "{excess}");

    drop(guard);
    assert!(purged(100) >= 60);
}
