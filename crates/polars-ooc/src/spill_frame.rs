use std::fmt::Debug;
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use polars_core::frame::DataFrame;
use polars_core::frame::column::Column;

use crate::compressed_frame::CompressedFrame;
use crate::spill_context::ParameterFreeSpillContext;
use crate::{
    PinnedMut, PinnedRef, SpillContextParam, SpillToken, Spillable, WeakSpillContext,
    memory_manager,
};

/// Compressed data takes about a third of the memory, so this many copies of it take as much as
/// what they were made from.
const MAX_HOLDERS: usize = 3;

impl Spillable for DataFrame {
    type Spilled = Arc<CompressedFrame>;

    fn estimate_byte_size(&self) -> usize {
        self.estimated_size(false)
    }

    /// Each holder of a column counts for an equal part of it, and columns with many holders
    /// don't count. A plan with hundreds of branches keeps each morsel hundreds of times. Every
    /// one of them would be compressed on its own, which takes long, and more memory in the end.
    fn estimate_freed_bytes(&self) -> usize {
        let holders = |c: &Column| c.as_series().map(|s| Arc::strong_count(&s.0).max(1));
        let freed = |size: usize, holders: usize| match holders {
            1..=MAX_HOLDERS => size / holders,
            _ => 0,
        };
        // Other kinds of columns don't tell how many hold them. The columns of a morsel are
        // usually held by the same branches.
        let default = self.columns().iter().filter_map(holders).min().unwrap_or(1);
        (self.columns().iter())
            .map(|c| freed(c.estimated_size(false), holders(c).unwrap_or(default)))
            .sum()
    }

    async fn spill(&self, _context_id: &str) -> Self::Spilled {
        Arc::new(CompressedFrame::new(self))
    }

    fn spilled_bytes(spilled: &Self::Spilled) -> u64 {
        spilled.size() as u64
    }

    async fn unspill(spilled: &Self::Spilled) -> Self {
        spilled.decompress()
    }
}

#[derive(Clone)]
pub struct SpillFrame {
    token: SpillToken<DataFrame>,
    height: usize,
}

impl AsRef<SpillToken<DataFrame>> for SpillFrame {
    fn as_ref(&self) -> &SpillToken<DataFrame> {
        &self.token
    }
}

impl SpillFrame {
    pub fn new_unregistered(df: DataFrame) -> Self {
        let height = df.height();
        let token = SpillToken::new(df);
        Self { token, height }
    }

    pub async fn new<C: ParameterFreeSpillContext>(df: DataFrame, ctx: &C) -> Self {
        let slf = Self::new_unregistered(df);
        ctx.register(&slf).await;
        slf
    }

    pub fn new_blocking<C: ParameterFreeSpillContext>(df: DataFrame, ctx: &C) -> Self {
        let slf = Self::new_unregistered(df);
        ctx.register_no_spill_check(&slf);
        memory_manager().spill_blocking();
        slf
    }

    pub fn current_ctx(&self) -> Option<(WeakSpillContext, SpillContextParam)> {
        self.token.current_ctx()
    }

    pub fn unregister(&mut self) -> Option<(WeakSpillContext, SpillContextParam)> {
        self.token.unregister()
    }

    /// The height of the contained DataFrame. Does not need to unspill DataFrame.
    #[inline]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Get a reference to the underlying DataFrame, returning None if it was spilled.
    pub fn try_get(&self) -> Option<PinnedRef<'_, DataFrame>> {
        self.token.try_get()
    }

    /// Get a reference to the underlying DataFrame, unspilling it if it
    /// was spilled.
    pub async fn get(&self) -> PinnedRef<'_, DataFrame> {
        self.token.get().await
    }

    /// Blocking version of get.
    pub fn get_blocking(&self) -> PinnedRef<'_, DataFrame> {
        self.token.get_blocking()
    }

    /// Get a mutable reference to the underlying DataFrame, unspilling it if it
    /// was spilled.
    pub async fn get_mut(&mut self) -> PinnedFrameMut<'_> {
        PinnedFrameMut {
            inner: self.token.get_mut().await,
            height: &mut self.height,
        }
    }

    /// Blocking version of get_mut.
    pub fn get_mut_blocking(&mut self) -> PinnedFrameMut<'_> {
        PinnedFrameMut {
            inner: self.token.get_mut_blocking(),
            height: &mut self.height,
        }
    }

    /// Consumes this SpillFrame, unspilling it if it were spilled.
    pub async fn into_df(self) -> DataFrame {
        self.token.into_inner().await
    }

    /// Blocking version of into_df.
    pub fn into_df_blocking(self) -> DataFrame {
        self.token.into_inner_blocking()
    }
}

impl Debug for SpillFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("SpillFrame");
        match self.token.try_get() {
            Some(df) => s.field("df", &*df),
            None => s.field("df", &"spilled"),
        };
        s.finish()
    }
}

pub struct PinnedFrameMut<'a> {
    height: &'a mut usize,
    inner: PinnedMut<'a, DataFrame>,
}

impl<'a> Deref for PinnedFrameMut<'a> {
    type Target = DataFrame;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<'a> DerefMut for PinnedFrameMut<'a> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

impl<'a> Drop for PinnedFrameMut<'a> {
    fn drop(&mut self) {
        *self.height = self.inner.height();
    }
}

#[cfg(test)]
mod tests {
    use polars_core::prelude::{IntoColumn, NamedFrom, Series};

    use super::*;

    #[test]
    fn shared_columns_free_only_a_part() {
        let column = |name: &str| Series::new(name.into(), vec![1i64; 1000]).into_column();
        let df = DataFrame::new_infer_height(vec![column("a"), column("b")]).unwrap();
        assert_eq!(df.estimate_freed_bytes(), 16_000);

        // A column of its own counts in full.
        let mut wider = df.clone();
        wider.with_column(column("c")).unwrap();
        assert_eq!(df.estimate_freed_bytes(), 8_000);
        assert_eq!(wider.estimate_freed_bytes(), 16_000);
        assert_eq!(wider.estimate_byte_size(), 24_000);

        let holders = vec![df.clone(); 9];
        assert_eq!(df.estimate_freed_bytes(), 0);
        assert_eq!(wider.estimate_freed_bytes(), 8_000);

        drop((holders, wider));
        assert_eq!(df.estimate_freed_bytes(), 16_000);
    }
}
