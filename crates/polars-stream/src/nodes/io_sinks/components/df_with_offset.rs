use polars_core::frame::DataFrame;

use crate::morsel::ConsumeToken;

/// Wrapper that exposes `split_off_front()` that avoids allocating for the remainder.
pub struct DfWithOffset {
    df: DataFrame,
    offset: usize,
    /// Of the morsel that `df` was.
    pub consume_token: ConsumeToken,
}

impl DfWithOffset {
    pub fn new(df: DataFrame, consume_token: ConsumeToken) -> Self {
        Self {
            df,
            offset: 0,
            consume_token,
        }
    }

    /// Note: This performs a linear scan across chunks on each call.
    pub fn split_off_front(&mut self, n_rows: usize) -> DataFrame {
        let ret = self.df.slice((self.offset, n_rows));
        self.offset += n_rows;
        assert!(self.offset <= self.df.height());
        ret
    }

    pub fn into_df(self) -> DataFrame {
        self.df.slice((self.offset, self.df.height() - self.offset))
    }

    pub fn height(&self) -> usize {
        self.df.height() - self.offset
    }
}
