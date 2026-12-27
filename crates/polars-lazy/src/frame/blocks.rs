//! Reading the contents of a deferred DataFrame one block of rows after another, for operations that
//! need them all but only once, as writing them to a file does.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::Receiver;

use polars_core::frame::chunk_df_for_writing;
use polars_core::runtime::waiting_elsewhere;
use polars_core::utils::accumulate_dataframes_vertical_unchecked;

use super::*;

/// How the rows of a DataFrame are divided into blocks.
#[derive(Clone, Copy, Debug)]
pub enum BlockRows {
    /// Like the chunks that all columns have once they are aligned.
    AsChunks,
    /// As [`chunk_df_for_writing`] divides them.
    ForWriting(usize),
    /// In any way, but no block has more rows.
    AtMost(usize),
}

/// The contents of a DataFrame, see [`LazyFrame::into_blocks`].
pub struct Blocks {
    schema: SchemaRef,
    frames: Receiver<PolarsResult<DataFrame>>,
    lengths: Lengths,
    /// What is left of the last frame.
    rest: Option<DataFrame>,
    /// Whether the engine sent all frames.
    is_done: bool,
}

enum Lengths {
    Known(std::vec::IntoIter<usize>),
    /// All have this many rows, except for the last one.
    Equal(usize),
    AtMost(usize),
}

impl LazyFrame {
    /// Runs this plan, and returns its result one block of rows after another. The engine waits once
    /// it is a few blocks ahead. With `rechunk`, the DataFrame is a single chunk in Polars.
    pub fn into_blocks(mut self, rows: BlockRows, rechunk: bool) -> PolarsResult<Blocks> {
        let schema = self.collect_schema()?;
        let lengths = match rows {
            BlockRows::AtMost(n) => Lengths::AtMost(n),
            BlockRows::AsChunks | BlockRows::ForWriting(_) => {
                let mut lengths = self.aligned_chunks(&schema)?;
                if rechunk {
                    lengths = lengths.map(|lengths| vec![lengths.iter().sum()]);
                }
                match (lengths, rows) {
                    (Some(lengths), BlockRows::ForWriting(n)) => {
                        Lengths::Known(chunks_for_writing(&lengths, n)?.into_iter())
                    },
                    (Some(lengths), _) => Lengths::Known(lengths.into_iter()),
                    (None, BlockRows::ForWriting(n)) => Lengths::Equal(n),
                    (None, _) => Lengths::Equal(DEFAULT_BLOCK_ROWS),
                }
            },
        };
        let can_stream = self.set_flags_for_engine()?;

        let (sender, frames) = sync_channel(1);
        polars_core::runtime::ASYNC.spawn_blocking(move || {
            let result = catch_unwind(AssertUnwindSafe(|| {
                if !can_stream {
                    sender.send(self.collect()).ok();
                    return PolarsResult::Ok(());
                }
                let callback = {
                    let sender = sender.clone();
                    // Stops if nothing reads the blocks any more.
                    PlanCallback::new(move |df| {
                        Ok(waiting_elsewhere(|| sender.send(Ok(df))).is_err())
                    })
                };
                self.sink_batches(callback, true, None)?
                    .collect_with_engine(Engine::Streaming)?;
                Ok(())
            }));
            let end = match result {
                // Without this, the reader could take an engine that stopped for the end.
                Ok(Ok(())) => Ok(DataFrame::empty()),
                Ok(Err(error)) => Err(error),
                Err(_) => Err(polars_err!(ComputeError: "the engine panicked")),
            };
            sender.send(end).ok();
        });
        Ok(Blocks {
            schema,
            frames,
            lengths,
            rest: None,
            is_done: false,
        })
    }

    /// Whether each column of the result is a single chunk in Polars, as far as this is known.
    pub fn is_single_chunk(&self) -> PolarsResult<bool> {
        let schema = self.clone().collect_schema()?;
        let chunks = self.chunks()?;
        let mut columns = schema.iter_names().map(|name| chunks.get(name));
        Ok(columns.all(|lengths| lengths.is_some_and(|lengths| lengths.len() == 1)))
    }

    /// Whether the columns of the result have the same chunks in Polars, as far as this is known.
    pub fn has_aligned_chunks(&self) -> PolarsResult<bool> {
        let schema = self.clone().collect_schema()?;
        let Some(aligned) = self.aligned_chunks(&schema)? else {
            return Ok(true);
        };
        let chunks = self.chunks()?;
        let mut columns = schema.iter_names().map(|name| chunks.get(name));
        Ok(columns.all(|lengths| lengths.is_some_and(|lengths| lengths[..] == aligned[..])))
    }

    /// The lengths that the chunks of all columns have in Polars once they are aligned.
    fn aligned_chunks(&self, schema: &Schema) -> PolarsResult<Option<Vec<usize>>> {
        let chunks = self.chunks()?;
        let mut columns = schema.iter_names().map(|name| chunks.get(name));
        let Some(Some(first)) = columns.next() else {
            return Ok(None);
        };
        let height = first.iter().sum();
        let mut are_aligned = first.len() <= height;
        for lengths in columns {
            let Some(lengths) = lengths else {
                return Ok(None);
            };
            are_aligned &= lengths == first;
        }
        Ok(Some(match are_aligned {
            true => first.to_vec(),
            false => vec![height],
        }))
    }
}

/// The rows of a block if the chunks are not known.
const DEFAULT_BLOCK_ROWS: usize = 1 << 18;

fn chunks_for_writing(lengths: &[usize], n: usize) -> PolarsResult<Vec<usize>> {
    // A column without values shows it.
    let mut chunks = lengths
        .iter()
        .map(|length| Series::new_null(PlSmallStr::EMPTY, *length));
    let Some(mut column) = chunks.next() else {
        return Ok(vec![]);
    };
    for chunk in chunks {
        column.append(&chunk)?;
    }
    // `Column::from` would turn one row into a scalar.
    let mut df = DataFrame::new(column.len(), vec![Column::Series(column.into())])?;
    let df = chunk_df_for_writing(&mut df, n)?;
    Ok(df.columns()[0]
        .as_materialized_series()
        .chunk_lengths()
        .collect())
}

impl Blocks {
    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// Returns the next frame that the engine sent, or `None` after the last one.
    fn next_frame(&mut self) -> PolarsResult<Option<DataFrame>> {
        if let Some(rest) = self.rest.take() {
            return Ok(Some(rest));
        }
        while !self.is_done {
            let Ok(df) = waiting_elsewhere(|| self.frames.recv()) else {
                polars_bail!(ComputeError: "the engine stopped before the end");
            };
            let df = df?;
            self.is_done = df.width() == 0;
            if df.height() > 0 {
                return Ok(Some(df));
            }
        }
        Ok(None)
    }

    /// Returns the next rows as a single chunk, fewer only at the end.
    fn next_rows(&mut self, n: usize) -> PolarsResult<Option<DataFrame>> {
        let mut parts = Vec::new();
        let mut missing = n;
        while missing > 0 {
            let Some(mut df) = self.next_frame()? else {
                break;
            };
            if df.height() > missing {
                let (head, rest) = df.split_at(missing as i64);
                df = head;
                self.rest = Some(rest);
            }
            missing -= df.height();
            parts.push(df);
        }
        if parts.is_empty() {
            return Ok(None);
        }
        let mut df = accumulate_dataframes_vertical_unchecked(parts);
        df.rechunk_mut_par();
        Ok(Some(df))
    }

    fn try_next(&mut self) -> PolarsResult<Option<DataFrame>> {
        match &mut self.lengths {
            Lengths::Known(lengths) => {
                let Some(n) = lengths.next() else {
                    return Ok(None);
                };
                if n == 0 {
                    return Ok(Some(DataFrame::empty_with_schema(&self.schema)));
                }
                let df = self.next_rows(n)?;
                polars_ensure!(
                    df.as_ref().is_some_and(|df| df.height() == n),
                    ComputeError: "the plan has fewer rows than expected"
                );
                Ok(df)
            },
            Lengths::Equal(n) => {
                let n = *n;
                self.next_rows(n)
            },
            Lengths::AtMost(n) => {
                let n = *n;
                let Some(df) = self.next_frame()? else {
                    return Ok(None);
                };
                if df.height() <= n {
                    return Ok(Some(df));
                }
                let (head, rest) = df.split_at(n as i64);
                self.rest = Some(rest);
                Ok(Some(head))
            },
        }
    }
}

impl Iterator for Blocks {
    type Item = PolarsResult<DataFrame>;

    fn next(&mut self) -> Option<Self::Item> {
        let df = self.try_next().transpose()?;
        Some(df.map(|mut df| {
            df.materialize_dictionary_columns();
            df
        }))
    }
}
