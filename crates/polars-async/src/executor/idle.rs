use std::cell::Cell;
use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering, fence};
use std::task::{Context, Poll, Waker};

use parking_lot::Mutex;
use polars_utils::with_drop::WithDrop;

use super::{Executor, TLS_THREAD_ID};

/// Tasks that go on once the workers have nothing else to do.
#[derive(Default)]
pub(super) struct IdleWaiters {
    queue: Mutex<VecDeque<Arc<Waiter>>>,
    /// The length of `queue`.
    len: AtomicUsize,
}

struct Waiter {
    waker: Mutex<Waker>,
    is_woken: AtomicBool,
}

impl IdleWaiters {
    pub(super) fn is_empty(&self) -> bool {
        // Before this, the caller has made known that it is idle.
        fence(Ordering::SeqCst);
        self.len.load(Ordering::SeqCst) == 0
    }

    fn push(&self, waiter: Arc<Waiter>) {
        let mut queue = self.queue.lock();
        queue.push_back(waiter);
        self.len.store(queue.len(), Ordering::SeqCst);
    }

    fn remove(&self, waiter: &Arc<Waiter>) {
        let mut queue = self.queue.lock();
        queue.retain(|other| !Arc::ptr_eq(waiter, other));
        self.len.store(queue.len(), Ordering::SeqCst);
    }

    /// Wakes the task that has waited longest.
    pub(super) fn wake_one(&self) {
        let waiter = {
            let mut queue = self.queue.lock();
            let waiter = queue.pop_front();
            self.len.store(queue.len(), Ordering::SeqCst);
            waiter
        };
        if let Some(waiter) = waiter {
            waiter.is_woken.store(true, Ordering::Release);
            waiter.waker.lock().wake_by_ref();
        }
    }
}

/// See [`when_idle`].
pub struct WhenIdle {
    waiter: Option<Arc<Waiter>>,
}

/// Waits until no worker has anything to do, so that nothing would ever happen if all tasks went on
/// waiting.
///
/// Only the task that has waited longest goes on then, as it can have work for the workers.
pub fn when_idle() -> WhenIdle {
    WhenIdle { waiter: None }
}

impl Future for WhenIdle {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        if let Some(waiter) = &self.waiter {
            waiter.waker.lock().clone_from(cx.waker());
            // Checked last, so that no wake is lost.
            if waiter.is_woken.load(Ordering::Acquire) {
                return Poll::Ready(());
            }
            return Poll::Pending;
        }

        let waiter = Arc::new(Waiter {
            waker: Mutex::new(cx.waker().clone()),
            is_woken: AtomicBool::new(false),
        });
        self.waiter = Some(waiter.clone());
        let executor = Executor::global();
        executor.idle_waiters.push(waiter);
        // A worker looks for waiting tasks when it runs out of work, other threads do not.
        if TLS_THREAD_ID.get() == usize::MAX {
            executor.wake_waiter_if_idle();
        }
        Poll::Pending
    }
}

impl Drop for WhenIdle {
    fn drop(&mut self) {
        if let Some(waiter) = self.waiter.take()
            && !waiter.is_woken.load(Ordering::Acquire)
        {
            Executor::global().idle_waiters.remove(&waiter);
        }
    }
}

thread_local! {
    /// Whether this thread is one of `num_busy_elsewhere`.
    static IS_BUSY_ELSEWHERE: Cell<bool> = const { Cell::new(false) };
}

/// Whether at least half of the workers have nothing to do right now.
pub fn is_half_idle() -> bool {
    let executor = Executor::global();
    let num_idle = executor.park_groups.iter().map(|group| group.num_idle());
    2 * num_idle.sum::<usize>() >= executor.thread_task_lists.len()
}

/// Runs `f`, for which tasks of the executor wait, on a thread that is not one of its workers. The
/// workers do not count as idle until then.
pub fn busy_elsewhere<R>(f: impl FnOnce() -> R) -> R {
    with_busy_elsewhere(true, f)
}

/// Runs `f`, which mostly waits. This is for functions in [`busy_elsewhere`] or [`block_in_place`]
/// that wait for tasks of the executor.
///
/// [`block_in_place`]: super::block_in_place
pub fn waiting_elsewhere<R>(f: impl FnOnce() -> R) -> R {
    with_busy_elsewhere(false, f)
}

fn with_busy_elsewhere<R>(is_busy: bool, f: impl FnOnce() -> R) -> R {
    let was_busy = set_busy_elsewhere(is_busy);
    let _restore = WithDrop::new(was_busy, |was_busy| {
        set_busy_elsewhere(was_busy);
    });
    f()
}

/// Returns what this was before.
pub(super) fn set_busy_elsewhere(is_busy: bool) -> bool {
    let was_busy = IS_BUSY_ELSEWHERE.replace(is_busy);
    if was_busy != is_busy {
        let executor = Executor::global();
        if is_busy {
            executor.num_busy_elsewhere.fetch_add(1, Ordering::SeqCst);
        } else {
            executor.num_busy_elsewhere.fetch_sub(1, Ordering::SeqCst);
            executor.wake_waiter_if_idle();
        }
    }
    was_busy
}

/// For a new thread that the thread that started it has counted already.
pub(super) fn start_busy_elsewhere() {
    IS_BUSY_ELSEWHERE.set(true);
}
