//! Ranks the values of a column.
//!
//! The rows are divided into buckets as for a sort. The rows of a bucket are sorted by themselves,
//! which gives their ranks, as the numbers of rows in the buckets before it are known.

use polars_core::prelude::*;
use polars_defs::expr::{RankMethod, RankOptions};
use polars_ops::series::SeriesRank;

use super::*;
use crate::morsel::InFlightLimit;

/// The ranks are kept in parts of so many rows, which are freed when they have been sent.
const ROWS_PER_PART: usize = 1 << 17;

/// The ranks of the rows. Those of null values are zero.
struct Ranks {
    /// Twice the rank if this is the average rank.
    parts: Vec<Mutex<Vec<IdxSize>>>,
    has_nulls: bool,
    seq: AtomicU64,
}

enum RankState {
    Buffer(Buffer),
    /// The ranks of a small input, from the in-memory engine.
    Source(InMemorySourceNode),
    Ranked(Ranks),
    Done,
}

/// Replaces the only column by its ranks. [`is_sortable`] has to hold for it.
pub struct RankNode {
    state: RankState,
    keys: [SortKey; 1],
    method: RankMethod,
    input_schema: Arc<Schema>,
    tuning: SortTuning,
}

/// Whether the node supports this method.
pub fn can_rank(method: RankMethod) -> bool {
    use RankMethod::*;
    match method {
        Average | Min | Max | Dense | Ordinal => true,
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

impl RankNode {
    pub fn new(input_schema: Arc<Schema>, options: RankOptions) -> Self {
        assert!(input_schema.len() == 1 && can_rank(options.method));
        let (name, _) = input_schema.get_at_index(0).unwrap();
        let key = SortKey {
            name: name.clone(),
            descending: options.descending,
            nulls_last: true,
        };
        Self {
            state: RankState::Buffer(Buffer::default()),
            keys: [key],
            method: options.method,
            input_schema,
            tuning: SortTuning::from_env(),
        }
    }

    fn rank_in_memory(&self, df: &DataFrame) -> DataFrame {
        let options = RankOptions {
            method: self.method,
            descending: self.keys[0].descending,
        };
        let ranks = df.columns()[0].as_materialized_series().rank(options, None);
        ranks.into_frame()
    }

    fn finish_buffer(&self, buffer: Buffer, num_pipelines: usize) -> RankState {
        let df = match buffer.finish(&self.tuning, &self.input_schema, &self.keys) {
            Buffered::Blocks(blocks) => {
                let height: usize = blocks.iter().map(|block| block.data.height()).sum();
                // Room for twice the rank.
                if height < IdxSize::MAX as usize / 2 {
                    let ranks = RAYON.install(|| self.rank_blocks(blocks, height, num_pipelines));
                    return RankState::Ranked(ranks);
                }
                let blocks = blocks.into_iter().map(|block| match block.data {
                    BlockData::Raw(df) => df,
                    BlockData::Compressed(df) => df.decompress(),
                });
                accumulate_dataframes_vertical_unchecked(blocks)
            },
            Buffered::Whole(df) => df,
            Buffered::Values(_) => unreachable!("the buffer has no counter"),
        };
        let ranks = Arc::new(self.rank_in_memory(&df));
        RankState::Source(InMemorySourceNode::new(ranks, MorselSeq::new(0)))
    }

    fn rank_blocks(&self, blocks: Vec<Block>, height: usize, num_pipelines: usize) -> Ranks {
        let null_count: usize = blocks.iter().map(|block| block.key_nulls).sum();
        // The nulls come last.
        let num_values = height - null_count;
        let (mut chunks, keys) = compress_blocks(blocks, &self.keys);
        let morsel_size = in_memory_morsel_size(height, num_pipelines);
        let mut sort = BucketSort::new(keys, &chunks, height.div_ceil(morsel_size));
        sort.divide(&mut chunks, &[], true);

        let mut parts: Vec<_> = (0..height)
            .step_by(ROWS_PER_PART)
            .map(|start| vec![0 as IdxSize; ROWS_PER_PART.min(height - start)])
            .collect();
        let targets: Vec<_> = parts
            .iter_mut()
            // SAFETY: the parts are not moved or freed while this is in use.
            .map(|part| unsafe { SyncPtr::new(part.as_mut_ptr()) })
            .collect();
        let target = |row: IdxSize| {
            let (part, i) = (row as usize / ROWS_PER_PART, row as usize % ROWS_PER_PART);
            // SAFETY: the row is in this part.
            unsafe { targets[part].get().add(i) }
        };
        // SAFETY: every row is in one bucket.
        let write = |row: IdxSize, rank: usize| unsafe { target(row).write(rank as IdxSize) };

        let heights = sort.heights();
        let mut start = 0;
        let starts: Vec<_> = heights
            .iter()
            .map(|height| {
                start += height;
                start - height
            })
            .collect();
        // Writes the ranks of some of the `num_ties` rows with a value, from the row `offset` of
        // these on. They come after `before` other rows, or for dense ranks, after this many other
        // values of the bucket.
        let write_ties = |rows: &[IdxSize], offset: usize, num_ties: usize, before: usize| {
            let rank = match self.method {
                RankMethod::Average => 2 * before + 1 + num_ties,
                RankMethod::Max => before + num_ties,
                RankMethod::Min | RankMethod::Dense => before + 1,
                RankMethod::Ordinal => {
                    let ranks = before + 1 + offset..;
                    rows.iter()
                        .zip(ranks)
                        .for_each(|(row, rank)| write(*row, rank));
                    return;
                },
                #[allow(unreachable_patterns)]
                _ => unreachable!(),
            };
            rows.iter().for_each(|row| write(*row, rank));
        };
        let is_dense = matches!(self.method, RankMethod::Dense);
        // Ranks the values of a bucket, and returns how many different ones there are.
        let rank_bucket = |bucket: usize, start: usize| {
            let num_values = heights[bucket].min(num_values.saturating_sub(start));
            if num_values == 0 {
                return 0;
            }
            if sort.buckets.is_constant(bucket) {
                let before = if is_dense { 0 } else { start };
                for first in (0..num_values).step_by(ROWS_PER_STEP) {
                    let range = first..num_values.min(first + ROWS_PER_STEP);
                    let rows = sort.buckets.rows(bucket, range);
                    write_ties(&rows, first, num_values, before);
                }
                return 1;
            }
            let SortedRows { rows, is_tie } = sort.sorted_rows(&chunks, bucket);
            let (rows, is_tie) = (&rows[..num_values], &is_tie[..num_values]);
            let mut first = 0;
            let mut num_different = 0;
            while first < num_values {
                let ties = is_tie[first + 1..].iter().take_while(|is_tie| **is_tie);
                let end = first + 1 + ties.count();
                let before = if is_dense {
                    num_different
                } else {
                    start + first
                };
                write_ties(&rows[first..end], 0, end - first, before);
                num_different += 1;
                first = end;
            }
            num_different
        };
        let num_different: Vec<_> = (starts.into_par_iter().enumerate())
            .map(|(bucket, start)| rank_bucket(bucket, start))
            .collect();

        if is_dense {
            // Now it is known how many different values the buckets before each one have.
            let mut before = 0;
            let offsets: Vec<_> = num_different
                .iter()
                .map(|n| {
                    before += n;
                    (before - n) as IdxSize
                })
                .collect();
            offsets.par_iter().enumerate().for_each(|(bucket, offset)| {
                for first in (0..heights[bucket]).step_by(ROWS_PER_STEP) {
                    let range = first..heights[bucket].min(first + ROWS_PER_STEP);
                    for row in sort.buckets.rows(bucket, range) {
                        // SAFETY: the row is in this part, and every row is in one bucket.
                        unsafe {
                            let rank = target(row);
                            if *rank > 0 {
                                *rank += offset;
                            }
                        }
                    }
                }
            });
        }
        Ranks {
            parts: parts.into_iter().map(Mutex::new).collect(),
            has_nulls: null_count > 0,
            seq: AtomicU64::new(0),
        }
    }
}

impl Ranks {
    fn is_finished(&self) -> bool {
        self.seq.load(Ordering::Relaxed) >= self.parts.len() as u64
    }

    /// The ranks of a part of the rows, or `None` after the last one.
    fn morsel(&self, seq: u64, name: &PlSmallStr, method: RankMethod) -> Option<DataFrame> {
        let ranks = std::mem::take(&mut *self.parts.get(seq as usize)?.lock());
        let validity = self
            .has_nulls
            .then(|| ranks.iter().map(|rank| *rank > 0).collect());
        let name = name.clone();
        let column = if matches!(method, RankMethod::Average) {
            let ranks = ranks.iter().map(|rank| 0.5 * *rank as f64).collect();
            Float64Chunked::from_vec_validity(name, ranks, validity).into_column()
        } else {
            IdxCa::from_vec_validity(name, ranks, validity).into_column()
        };
        Some(column.into_frame())
    }
}

impl ComputeNode for RankNode {
    fn name(&self) -> &str {
        "rank"
    }

    fn update_state(
        &mut self,
        recv: &mut [PortState],
        send: &mut [PortState],
        state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        assert!(recv.len() == 1 && send.len() == 1);

        // State transitions.
        match &mut self.state {
            // If the output doesn't want any more data, transition to being done.
            _ if send[0] == PortState::Done => self.state = RankState::Done,
            RankState::Buffer(buffer) if recv[0] == PortState::Done => {
                let buffer = core::mem::take(buffer);
                self.state = self.finish_buffer(buffer, state.num_pipelines);
            },
            RankState::Ranked(ranks) if ranks.is_finished() => self.state = RankState::Done,
            _ => {},
        }
        if let RankState::Source(source) = &mut self.state {
            source.update_state(&mut [], send, state)?;
            if send[0] == PortState::Done {
                self.state = RankState::Done;
            }
        }

        // Communicate our state.
        (recv[0], send[0]) = match &self.state {
            RankState::Buffer(_) => (PortState::Ready, PortState::Blocked),
            RankState::Source(_) | RankState::Ranked(_) => (PortState::Done, PortState::Ready),
            RankState::Done => (PortState::Done, PortState::Done),
        };
        Ok(())
    }

    fn memory_usage(&self) -> NodeMemoryUsage {
        match &self.state {
            RankState::Buffer(_) => NodeMemoryUsage::Accumulating,
            RankState::Ranked(_) => NodeMemoryUsage::Draining,
            RankState::Source(source) => source.memory_usage(),
            RankState::Done => NodeMemoryUsage::Bounded,
        }
    }

    fn spawn<'env, 's>(
        &'env mut self,
        scope: &'s TaskScope<'s, 'env>,
        recv_ports: &mut [Option<RecvPort<'_>>],
        send_ports: &mut [Option<SendPort<'_>>],
        state: &'s StreamingExecutionState,
        join_handles: &mut Vec<JoinHandle<PolarsResult<()>>>,
    ) {
        assert!(recv_ports.len() == 1 && send_ports.len() == 1);
        match &mut self.state {
            RankState::Buffer(buffer) => {
                assert!(send_ports[0].is_none());
                let recv = recv_ports[0].take().unwrap();
                buffer.spawn_receivers(scope, recv, &self.keys, &self.tuning, join_handles);
            },
            RankState::Source(source) => {
                assert!(recv_ports[0].is_none());
                source.spawn(scope, &mut [], send_ports, state, join_handles);
            },
            RankState::Ranked(ranks) => {
                assert!(recv_ports[0].is_none());
                let senders = send_ports[0].take().unwrap().parallel();
                let (ranks, name, method) = (&*ranks, &self.keys[0].name, self.method);
                let limit = InFlightLimit::default_size(senders.len());
                spawn_in_memory_senders(
                    scope,
                    senders,
                    &ranks.seq,
                    MorselSeq::new(0),
                    limit,
                    move |seq| std::future::ready(Ok(ranks.morsel(seq, name, method))),
                    join_handles,
                );
            },
            RankState::Done => unreachable!(),
        }
    }
}
