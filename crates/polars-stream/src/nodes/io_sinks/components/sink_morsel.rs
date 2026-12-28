use polars_core::frame::DataFrame;

use crate::morsel::ConsumeToken;

/// Restricts the number of morsels in memory.
pub struct SinkMorselPermit {
    _permit: tokio::sync::OwnedSemaphorePermit,
    /// Of the morsel that the rows come from, if that is only one: until it is written, its rows
    /// are as much in the way as in the pipes before.
    _consume_token: ConsumeToken,
}

impl SinkMorselPermit {
    pub fn new(permit: tokio::sync::OwnedSemaphorePermit, consume_token: ConsumeToken) -> Self {
        Self {
            _permit: permit,
            _consume_token: consume_token.without_wait_token(),
        }
    }
}

impl From<tokio::sync::OwnedSemaphorePermit> for SinkMorselPermit {
    fn from(permit: tokio::sync::OwnedSemaphorePermit) -> Self {
        Self::new(permit, ConsumeToken::default())
    }
}

/// In-flight morsel in the IO sink. Holds a permit against a semaphore that restricts
/// the total number of sink morsels in memory.
pub struct SinkMorsel {
    df: DataFrame,
    /// Should only be dropped once the data associated with this morsel has been dropped from memory.
    permit: SinkMorselPermit,
}

impl SinkMorsel {
    pub fn new(df: DataFrame, permit: impl Into<SinkMorselPermit>) -> Self {
        let permit = permit.into();
        Self { df, permit }
    }

    pub fn into_inner(self) -> (DataFrame, SinkMorselPermit) {
        (self.df, self.permit)
    }

    pub fn height(&self) -> usize {
        self.df.height()
    }

    pub fn df(&self) -> &DataFrame {
        &self.df
    }

    pub fn df_mut(&mut self) -> &mut DataFrame {
        &mut self.df
    }
}
