use parking_lot::Mutex;
use polars_arrow::array::builder::ShareStrategy;
use polars_arrow::array::{Utf8Array, ValueSize};
use polars_compute::cast::utf8_to_utf8view;
use polars_core::prelude::*;
use polars_core::series::builder::SeriesBuilder;
use polars_ooc::{CompressedFrame, SharedTables};

use super::compute_node_prelude::*;
use crate::morsel::{SourceToken, get_ideal_morsel_size};

/// What becomes of all values of a column.
#[derive(Clone, Debug)]
pub enum OneRowKind {
    /// A list with all of them.
    List,
    /// The text of all of them. It is null if one of them is, unless these are left out.
    Text {
        delimiter: PlSmallStr,
        ignore_nulls: bool,
    },
}

impl OneRowKind {
    pub fn name(&self) -> &'static str {
        match self {
            Self::List => "implode",
            Self::Text { .. } => "str-join",
        }
    }
}

/// The values of a morsel, in as little memory as they need until all are here.
enum Part {
    Rows(CompressedFrame),
    /// The text of the values, if there are any, and whether one was null.
    Text(Option<Vec<u8>>, bool),
}

enum OneRowState {
    Buffering(Mutex<Vec<(MorselSeq, Part)>>),
    Emitting(Option<DataFrame>),
    Done,
}

/// Puts all values of a column into one. As they are kept in a small form until it is known how
/// long the result is, there is never more than one copy of them.
pub struct IntoOneRowNode {
    name: PlSmallStr,
    dtype: DataType,
    kind: OneRowKind,
    state: OneRowState,
    tables: SharedTables,
}

impl IntoOneRowNode {
    /// The name and type of the only column of the input.
    pub fn new(name: PlSmallStr, dtype: DataType, kind: OneRowKind) -> Self {
        Self {
            name,
            dtype,
            kind,
            state: OneRowState::Buffering(Mutex::default()),
            tables: SharedTables::default(),
        }
    }

    fn finish(&self, mut parts: Vec<(MorselSeq, Part)>) -> PolarsResult<DataFrame> {
        parts.sort_by_key(|(seq, _)| *seq);
        let parts = parts.into_iter().map(|(_, part)| part).collect();
        let row = match &self.kind {
            OneRowKind::List => self.list(parts)?,
            OneRowKind::Text {
                delimiter,
                ignore_nulls,
            } => self.text(parts, delimiter, *ignore_nulls),
        };
        DataFrame::new(1, vec![Column::Series(row.into())])
    }

    fn list(&self, parts: Vec<Part>) -> PolarsResult<Series> {
        let len = |part: &Part| match part {
            Part::Rows(rows) => rows.height(),
            Part::Text(..) => unreachable!(),
        };
        let mut values = SeriesBuilder::new(self.dtype.clone());
        values.reserve(parts.iter().map(len).sum());
        for part in parts {
            let Part::Rows(rows) = part else {
                unreachable!()
            };
            for start in (0..rows.height()).step_by(get_ideal_morsel_size()) {
                let end = (start + get_ideal_morsel_size()).min(rows.height());
                let column = rows.decompress_rows_of_column(0, start..end);
                values.extend(column.as_materialized_series(), ShareStrategy::Always);
            }
        }
        Ok(values.freeze(self.name.clone()).implode()?.into_series())
    }

    fn text(&self, parts: Vec<Part>, delimiter: &str, ignore_nulls: bool) -> Series {
        let mut texts = Vec::with_capacity(parts.len());
        for part in parts {
            let Part::Text(text, has_nulls) = part else {
                unreachable!()
            };
            if has_nulls && !ignore_nulls {
                return StringChunked::full_null(self.name.clone(), 1).into_series();
            }
            texts.extend(text);
        }
        let len = texts.iter().map(|text| text.len()).sum::<usize>();
        let mut bytes = Vec::with_capacity(len + delimiter.len() * texts.len().saturating_sub(1));
        for (i, text) in texts.into_iter().enumerate() {
            if i > 0 {
                bytes.extend_from_slice(delimiter.as_bytes());
            }
            bytes.extend_from_slice(&text);
        }
        let offsets = vec![0, bytes.len() as i64];
        // SAFETY: the bytes are those of strings.
        let row =
            unsafe { Utf8Array::from_data_unchecked_default(offsets.into(), bytes.into(), None) };
        // This does not copy the text.
        let row = utf8_to_utf8view(&row);
        StringChunked::with_chunk(self.name.clone(), row).into_series()
    }

    fn part(kind: &OneRowKind, df: DataFrame, tables: &SharedTables) -> Part {
        match kind {
            OneRowKind::List => Part::Rows(CompressedFrame::new_similar(&df, tables)),
            OneRowKind::Text { delimiter, .. } => {
                let values = df.columns()[0].str().unwrap();
                let num_values = values.len() - values.null_count();
                let len = values.get_values_size() + delimiter.len() * num_values;
                let mut text = Vec::with_capacity(len);
                for (i, value) in values.iter().flatten().enumerate() {
                    if i > 0 {
                        text.extend_from_slice(delimiter.as_bytes());
                    }
                    text.extend_from_slice(value.as_bytes());
                }
                Part::Text((num_values > 0).then_some(text), values.null_count() > 0)
            },
        }
    }
}

impl ComputeNode for IntoOneRowNode {
    fn name(&self) -> &str {
        self.kind.name()
    }

    fn memory_usage(&self) -> NodeMemoryUsage {
        match &self.state {
            OneRowState::Buffering(..) => NodeMemoryUsage::Accumulating,
            OneRowState::Emitting(_) => NodeMemoryUsage::Draining,
            OneRowState::Done => NodeMemoryUsage::Bounded,
        }
    }

    fn update_state(
        &mut self,
        recv: &mut [PortState],
        send: &mut [PortState],
        _state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        if send[0] == PortState::Done {
            self.state = OneRowState::Done;
        }

        if recv[0] == PortState::Done
            && let OneRowState::Buffering(parts) = &mut self.state
        {
            let parts = std::mem::take(parts.get_mut());
            self.state = OneRowState::Emitting(Some(self.finish(parts)?));
        }

        if let OneRowState::Emitting(None) = &self.state {
            self.state = OneRowState::Done;
        }

        (recv[0], send[0]) = match &self.state {
            OneRowState::Buffering(_) => (PortState::Ready, PortState::Blocked),
            OneRowState::Emitting(_) => (PortState::Done, PortState::Ready),
            OneRowState::Done => (PortState::Done, PortState::Done),
        };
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
        assert!(recv_ports.len() == 1 && send_ports.len() == 1);
        match &mut self.state {
            OneRowState::Buffering(parts) => {
                assert!(send_ports[0].is_none());
                let (parts, kind, tables) = (&*parts, &self.kind, &self.tables);
                for mut recv in recv_ports[0].take().unwrap().parallel() {
                    join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                        while let Ok(morsel) = recv.recv().await {
                            let seq = morsel.seq();
                            let df = morsel.into_df().await;
                            if df.height() > 0 {
                                let part = Self::part(kind, df, tables);
                                parts.lock().push((seq, part));
                            }
                        }
                        Ok(())
                    }));
                }
            },

            OneRowState::Emitting(df) => {
                assert!(recv_ports[0].is_none());
                let mut send = send_ports[0].take().unwrap().serial();
                join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                    if let Some(df) = df.take() {
                        let morsel =
                            Morsel::new_unregistered(df, MorselSeq::new(0), SourceToken::new());
                        _ = send.send(morsel).await;
                    }
                    Ok(())
                }));
            },

            OneRowState::Done => unreachable!(),
        }
    }
}
