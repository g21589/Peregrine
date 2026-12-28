use std::cmp::Reverse;
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use polars_async::executor::{is_half_idle, when_idle};
use polars_async::primitives::linearizer::{Inserter, Linearizer};
use polars_async::primitives::wait_group::WaitToken;
use polars_core::frame::DataFrame;
use polars_core::runtime::ASYNC;
use polars_ooc::{PinnedFrameMut, PinnedRef, SpillFrame};
use polars_utils::priority::Priority;
use polars_utils::relaxed_cell::RelaxedCell;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::utils::tokio_handle_ext::AbortOnDropHandle;

pub fn get_ideal_morsel_size() -> usize {
    polars_config::config().ideal_morsel_size() as usize
}

/// A token indicating the order of morsels in a stream.
///
/// The sequence tokens going through a pipe are monotonely non-decreasing and are allowed to be
/// discontinuous. Consequently, `1 -> 1 -> 2` and `1 -> 3 -> 5` are valid streams of sequence
/// tokens.
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Debug, Default)]
pub struct MorselSeq(u64);

impl MorselSeq {
    // TODO: use least significant bit to indicate 'last morsel with this
    // sequence number'.
    pub fn new(seq: u64) -> Self {
        Self(seq.checked_mul(2).unwrap())
    }

    // The morsel sequence id which comes after this morsel.
    pub fn successor(self) -> Self {
        // We increment by two because in the future we want to use the least
        // significant bit to indicate the final morsel with that sequence id.
        Self(self.0.checked_add(2).unwrap())
    }

    // Ensures this morsel sequence comes after the offset.
    pub fn offset_by(self, offset: Self) -> Self {
        Self(self.0 + offset.0)
    }

    pub fn offset_by_u64(self, offset: u64) -> Self {
        Self(self.0 + 2 * offset)
    }

    pub fn to_u64(self) -> u64 {
        self.0
    }
}

/// A token indicating which source this morsel originated from, and a way to
/// pass information/signals to it. Currently it's only used to request a source
/// to stop with passing new morsels this execution phase.
#[derive(Clone, Debug)]
pub struct SourceToken {
    inner: Arc<SourceTokenInner>,
}

#[derive(Debug, Default)]
struct SourceTokenInner {
    stop: RelaxedCell<bool>,
    stop_notify: tokio::sync::Notify,
}

impl Default for SourceToken {
    fn default() -> Self {
        Self::new()
    }
}

impl SourceToken {
    pub fn new() -> Self {
        Self {
            inner: Arc::default(),
        }
    }

    pub fn stop(&self) {
        if !self.inner.stop.load() {
            self.inner.stop.store(true);
            self.inner.stop_notify.notify_waiters();
        }
    }

    pub fn stop_requested(&self) -> bool {
        self.inner.stop.load()
    }

    /// Resolves once a stop is requested, for a source that waits for its input.
    pub async fn stop_requested_wait(&self) {
        // Created before the check, the future sees any later `notify_waiters`.
        let notified = self.inner.stop_notify.notified();
        if !self.stop_requested() {
            notified.await;
        }
    }
}

/// Limits how many morsels of one origin are on their way through the pipes, whatever queues there
/// are. Each of these morsels takes memory, and most only wait for the slowest node.
///
/// A node could wait for a morsel that has to wait for others. So once nothing else happens, one
/// more is let through.
pub struct InFlightLimit {
    /// Only for this sender.
    own_permits: Arc<Semaphore>,
    /// For all senders.
    shared_permits: Arc<Semaphore>,
    /// How many more permits there can be, see [`growing_by`](Self::growing_by).
    max_more: usize,
    /// How often half of the workers had nothing to do while there was no permit, minus how often
    /// they had.
    num_starved: usize,
}

/// Held by a morsel until it is consumed. Morsels that are slices of the same rows share one.
pub type InFlightPermit = Arc<OwnedSemaphorePermit>;

impl InFlightLimit {
    /// There is one more permit after the workers had nothing to do this many times.
    const MAX_STARVED: usize = 4;

    /// The number of morsels that is enough for `num_pipelines` tasks that process them at the same
    /// time. More than the tasks: others go on while one takes longer than usual, or waits for its
    /// turn to be written.
    pub fn default_size(num_pipelines: usize) -> usize {
        2 * num_pipelines
    }

    /// The same for batches of lines, which are small. One of them can take much longer than the
    /// others, and all have to be written in order.
    pub fn size_for_lines(num_pipelines: usize) -> usize {
        4 * num_pipelines
    }

    /// For one sender.
    pub fn new(limit: usize) -> Self {
        Self {
            own_permits: Arc::new(Semaphore::new(limit)),
            shared_permits: Arc::new(Semaphore::new(0)),
            max_more: 0,
            num_starved: 0,
        }
    }

    /// Allows up to `max_more` more if they are needed to keep the workers busy. This is so if the
    /// rows are quickly made, but wait for a node that takes them one after another.
    pub fn growing_by(mut self, max_more: usize) -> Self {
        self.max_more = max_more;
        self
    }

    /// One for each of several senders, for `limit` morsels altogether. Every sender can always have
    /// one on its way, as a pipe that puts the morsels in order waits for all senders.
    pub fn for_senders(num_senders: usize, limit: usize) -> impl Iterator<Item = Self> {
        let shared_permits = Arc::new(Semaphore::new(limit.saturating_sub(num_senders)));
        (0..num_senders).map(move |_| Self {
            own_permits: Arc::new(Semaphore::new(1)),
            shared_permits: shared_permits.clone(),
            max_more: 0,
            num_starved: 0,
        })
    }

    /// Waits until there is room for another morsel. To be called in the order of the morsels, as
    /// later ones can wait for earlier ones.
    ///
    /// Returns `None` if the morsel is let through all the same.
    pub async fn acquire(&mut self) -> Option<InFlightPermit> {
        self.acquire_many(1).await
    }

    /// For something that counts as `n` morsels, at most the limit.
    pub async fn acquire_many(&mut self, n: usize) -> Option<InFlightPermit> {
        let n = n as u32;
        let (own, shared) = (&self.own_permits, &self.shared_permits);
        for permits in [own, shared] {
            if let Ok(permit) = permits.clone().try_acquire_many_owned(n) {
                return Some(Arc::new(permit));
            }
        }
        if self.max_more >= n as usize {
            self.num_starved = if is_half_idle() {
                self.num_starved + 1
            } else {
                self.num_starved.saturating_sub(1)
            };
            if self.num_starved == Self::MAX_STARVED {
                self.num_starved = 0;
                self.max_more -= n as usize;
                own.add_permits(n as usize);
            }
        }
        // Workers can be busy with what waits for this morsel, such as a function of the user that
        // runs another query.
        let timer = async { tokio::time::sleep(Duration::from_secs(1)).await };
        let timer = AbortOnDropHandle(ASYNC.spawn(timer));
        tokio::select! {
            biased;
            permit = own.clone().acquire_many_owned(n) => permit.ok().map(Arc::new),
            permit = shared.clone().acquire_many_owned(n) => permit.ok().map(Arc::new),
            _ = when_idle() => None,
            _ = timer => None,
        }
    }
}

/// Dropped when a morsel is consumed, to provide backpressure.
#[derive(Debug, Default)]
pub struct ConsumeToken {
    /// Notifies the task that sent the morsel.
    wait_token: Option<WaitToken>,
    /// Of the pipe that the morsel is in. See [`InFlightLimit`].
    permit: Option<InFlightPermit>,
    /// Of the source that made the rows, for sources that wait for a permit before they do.
    source_permit: Option<InFlightPermit>,
}

impl ConsumeToken {
    /// For what keeps the rows after the pipe, such as a queue of a file that is written.
    pub fn without_wait_token(mut self) -> Self {
        self.wait_token = None;
        self
    }
}

impl From<WaitToken> for ConsumeToken {
    fn from(token: WaitToken) -> Self {
        Self {
            wait_token: Some(token),
            permit: None,
            source_permit: None,
        }
    }
}

#[derive(Debug)]
pub struct Morsel {
    /// The data contained in this morsel.
    sf: SpillFrame,

    /// The sequence number of this morsel. May only stay equal or increase
    /// within a pipeline.
    seq: MorselSeq,

    /// A token that indicates which source this morsel originates from.
    source_token: SourceToken,

    /// Used to notify someone when this morsel is consumed, to provide backpressure.
    consume_token: ConsumeToken,
}

impl Morsel {
    pub fn new(sf: SpillFrame, seq: MorselSeq, source_token: SourceToken) -> Self {
        Self {
            sf,
            seq,
            source_token,
            consume_token: ConsumeToken::default(),
        }
    }

    pub fn new_unregistered(df: DataFrame, seq: MorselSeq, source_token: SourceToken) -> Self {
        Self {
            sf: SpillFrame::new_unregistered(df),
            seq,
            source_token,
            consume_token: ConsumeToken::default(),
        }
    }

    pub fn into_inner(self) -> (SpillFrame, MorselSeq, SourceToken, ConsumeToken) {
        (self.sf, self.seq, self.source_token, self.consume_token)
    }

    #[inline(always)]
    pub fn height(&self) -> usize {
        self.sf.height()
    }

    #[inline(always)]
    pub fn sf(&self) -> &SpillFrame {
        &self.sf
    }

    #[inline(always)]
    pub fn into_sf(self) -> SpillFrame {
        self.sf
    }

    #[inline(always)]
    pub async fn into_df(self) -> DataFrame {
        self.sf.into_df().await
    }

    #[inline(always)]
    pub fn into_df_blocking(self) -> DataFrame {
        self.sf.into_df_blocking()
    }

    #[inline(always)]
    pub async fn df(&self) -> PinnedRef<'_, DataFrame> {
        self.sf.get().await
    }

    #[inline(always)]
    pub fn df_blocking(&self) -> PinnedRef<'_, DataFrame> {
        self.sf.get_blocking()
    }

    #[inline(always)]
    pub async fn df_mut(&mut self) -> PinnedFrameMut<'_> {
        self.sf.get_mut().await
    }

    #[inline(always)]
    pub fn df_mut_blocking(&mut self) -> PinnedFrameMut<'_> {
        self.sf.get_mut_blocking()
    }

    #[inline]
    pub fn seq(&self) -> MorselSeq {
        self.seq
    }

    pub fn set_seq(&mut self, seq: MorselSeq) {
        self.seq = seq;
    }

    pub fn set_df(&mut self, df: DataFrame) {
        let old_registry = self.sf.unregister();
        let sf = SpillFrame::new_unregistered(df);
        self.sf = sf;
        if let Some((ctx, param)) = old_registry {
            ctx.register_no_spill_check(&self.sf, param);
        }
    }

    pub async fn map<F: FnOnce(DataFrame) -> DataFrame>(self, f: F) -> Self {
        let Self {
            sf,
            seq,
            source_token,
            consume_token,
        } = self;
        let old_registry = sf.current_ctx();
        let df = f(sf.into_df().await);
        let sf = SpillFrame::new_unregistered(df);
        if let Some((ctx, param)) = old_registry {
            ctx.register_no_spill_check(&sf, param);
        }
        Self {
            sf,
            seq,
            source_token,
            consume_token,
        }
    }

    pub async fn try_map<E, F: FnOnce(DataFrame) -> Result<DataFrame, E>>(
        self,
        f: F,
    ) -> Result<Self, E> {
        let Self {
            sf,
            seq,
            source_token,
            consume_token,
        } = self;
        let old_registry = sf.current_ctx();
        let df = f(sf.into_df().await)?;
        let sf = SpillFrame::new_unregistered(df);
        if let Some((ctx, param)) = old_registry {
            ctx.register_no_spill_check(&sf, param);
        }
        Ok(Self {
            sf,
            seq,
            source_token,
            consume_token,
        })
    }

    pub async fn async_try_map<E, M, F>(self, f: M) -> Result<Self, E>
    where
        M: FnOnce(DataFrame) -> F,
        F: Future<Output = Result<DataFrame, E>>,
    {
        let Self {
            sf,
            seq,
            source_token,
            consume_token,
        } = self;
        let old_registry = sf.current_ctx();
        let df = f(sf.into_df().await).await?;
        let sf = SpillFrame::new_unregistered(df);
        if let Some((ctx, param)) = old_registry {
            ctx.register_no_spill_check(&sf, param);
        }
        Ok(Self {
            sf,
            seq,
            source_token,
            consume_token,
        })
    }

    /// Keeps the permits that the morsel has, unless there are new ones.
    pub fn set_consume_token(&mut self, token: impl Into<ConsumeToken>) {
        let mut token = token.into();
        let old = &mut self.consume_token;
        token.permit = token.permit.or(old.permit.take());
        token.source_permit = token.source_permit.or(old.source_permit.take());
        self.consume_token = token;
    }

    pub fn set_permit(&mut self, permit: Option<InFlightPermit>) {
        self.consume_token.permit = permit;
    }

    /// For sources that wait for a permit before they make the rows. In contrast to other permits,
    /// this one stays with the morsel in every pipe.
    pub fn set_source_permit(&mut self, permit: Option<InFlightPermit>) {
        self.consume_token.source_permit = permit;
    }

    /// Before the morsel goes to another pipe.
    pub fn leave_pipe(&mut self) {
        self.consume_token.wait_token = None;
        self.consume_token.permit = None;
    }

    /// Nodes that keep a morsel until they have got others have to drop this.
    pub fn take_consume_token(&mut self) -> ConsumeToken {
        std::mem::take(&mut self.consume_token)
    }

    /// For the queues between nodes. The morsel stays on its way.
    pub fn take_wait_token(&mut self) -> Option<WaitToken> {
        self.consume_token.wait_token.take()
    }

    pub fn source_token(&self) -> &SourceToken {
        &self.source_token
    }

    pub fn replace_source_token(&mut self, new_token: SourceToken) -> SourceToken {
        core::mem::replace(&mut self.source_token, new_token)
    }
}

pub struct MorselLinearizer(Linearizer<Priority<Reverse<MorselSeq>, Morsel>>);
pub struct MorselInserter(Inserter<Priority<Reverse<MorselSeq>, Morsel>>);

impl MorselLinearizer {
    pub fn new(num_inserters: usize, buffer_size: usize) -> (Self, Vec<MorselInserter>) {
        let (lin, inserters) = Linearizer::new(num_inserters, buffer_size);

        (
            MorselLinearizer(lin),
            inserters.into_iter().map(MorselInserter).collect(),
        )
    }

    pub async fn get(&mut self) -> Option<Morsel> {
        self.0.get().await.map(|x| x.1)
    }
}

impl MorselInserter {
    pub async fn insert(&mut self, morsel: Morsel) -> Result<(), Morsel> {
        self.0
            .insert(Priority(Reverse(morsel.seq()), morsel))
            .await
            .map_err(|Priority(_, v)| v)
    }
}
