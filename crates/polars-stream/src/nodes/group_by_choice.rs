//! Chooses how the groups of a group-by are aggregated, from a sample of its input.
//!
//! The streaming [`super::group_by`] keeps states per group, which take little memory if there are
//! few groups. With millions of groups the states take more memory than the rows themselves, the
//! more so if they depend on the order of the rows. Then [`super::partitioned_group_by`] needs less
//! memory and time. It also adds up floats in the same order as the in-memory engine, so that even
//! the last digits are the same. The same goes for the sets of `n_unique`, if they hold most of the
//! values.
//!
//! The node sends all rows to one of its two outputs, one per kind of group-by.

use std::sync::Arc;

use polars_core::prelude::PlRandomState;
use polars_core::schema::SchemaRef;
use polars_expr::hash_keys::KeyEncoder;
use polars_ooc::MostRecentSpillContext;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::relaxed_cell::RelaxedCell;

use super::compute_node_prelude::*;
use super::joins::{BufferedStream, fold_sample, sample_sink};

/// The outputs of the node.
pub const STREAMING: usize = 0;
pub const PARTITIONED: usize = 1;

const DEFAULT_SAMPLE_ROWS: usize = 1 << 17;

/// Inputs that take less than this are partitioned whatever the number of groups is, unless the
/// groups have no states.
const SMALL_INPUT_BYTES: f64 = (64 << 20) as f64;

/// The memory that one state of one group takes in the hot tables, the pre-aggregates and the
/// tables of the partitions together.
const STATE_BYTES: f64 = 72.0;

/// The memory that a distinct value of a group takes in the sets of the streaming group-by, to
/// count them.
const VALUE_BYTES: f64 = 24.0;

/// From this share of the size of the rows on, these sets take more time and memory than
/// partitioning the rows and counting the values of one partition after the other.
const MIN_SETS_SHARE: f64 = 0.25;

/// With fewer groups than this, most partitions are empty and the others are large.
const MIN_COUNTED_GROUPS: f64 = 32.0;

/// The hot tables of the streaming group-by do not hold more groups than about this. With more, and
/// rows in random order, most rows make a group leave the table, and the states that this leaves
/// behind take more memory than the rows. If they depend on the order of the rows, there is no way
/// to combine them before the end.
const MAX_HOT_GROUPS: f64 = (1 << 16) as f64;

const MAX_FEW_STATES: usize = 3;

/// Counts distinct hashes by the bits that they set. Unlike a `CardinalitySketch`, this can tell
/// apart if few or none of the rows of a sample have the same key.
struct HashCounter {
    bits: Vec<u64>,
}

impl HashCounter {
    /// Exact to about 0.1% for a million hashes.
    const LOG2_BITS: u32 = 23;

    fn new() -> Self {
        Self {
            bits: vec![0; 1 << (Self::LOG2_BITS - 6)],
        }
    }

    fn insert(&mut self, hash: u64) {
        let bit = hash >> (64 - Self::LOG2_BITS);
        self.bits[(bit / 64) as usize] |= 1 << (bit % 64);
    }

    fn combine(&mut self, other: &Self) {
        for (word, other) in self.bits.iter_mut().zip(&other.bits) {
            *word |= other;
        }
    }

    fn estimate(&self) -> f64 {
        let num_bits = (1_u64 << Self::LOG2_BITS) as f64;
        let num_zeros: u64 = self.bits.iter().map(|word| word.count_zeros() as u64).sum();
        num_bits * (num_bits / num_zeros.max(1) as f64).ln()
    }
}

pub struct Params {
    /// The keys are columns of the input.
    pub keys: Vec<PlSmallStr>,
    pub input_schema: SchemaRef,
    /// The number of states that the streaming group-by keeps per group, besides the number of rows.
    pub num_states: usize,
    /// The columns whose distinct values it also keeps per group.
    pub unique_columns: Vec<PlSmallStr>,
    pub is_order_sensitive: bool,
    /// The input does not have more rows, if that is known.
    pub max_rows: Option<usize>,
}

struct Sample {
    morsels: Vec<Morsel>,
    num_rows: usize,
    limit: Arc<RelaxedCell<usize>>,
    spill_ctx: MostRecentSpillContext,
}

enum State {
    Sample(Sample),
    Send { sample: BufferedStream, port: usize },
    Done,
}

pub struct GroupByChoiceNode {
    params: Params,
    sample_rows: usize,
    state: State,
}

impl GroupByChoiceNode {
    pub fn new(params: Params) -> Self {
        const SAMPLE_ROWS: &str = "POLARS_GROUP_BY_SAMPLE_ROWS";
        let sample_rows = match std::env::var(SAMPLE_ROWS) {
            Ok(v) => (v.parse()).unwrap_or_else(|_| panic!("invalid value for {SAMPLE_ROWS}: {v}")),
            Err(_) => DEFAULT_SAMPLE_ROWS,
        };
        Self {
            params,
            sample_rows,
            state: State::Sample(Sample {
                morsels: Vec::new(),
                num_rows: 0,
                limit: Arc::new(RelaxedCell::from(sample_rows)),
                spill_ctx: MostRecentSpillContext::new("group-by-sample".into(), None),
            }),
        }
    }
}

impl Params {
    fn choose(&self, sample: &Sample, is_complete: bool) -> PolarsResult<usize> {
        if sample.num_rows == 0 {
            return Ok(STREAMING);
        }
        if is_complete {
            return Ok(PARTITIONED);
        }
        let (num_bytes, _) = fold_sample(
            &sample.morsels,
            sample.num_rows,
            || 0,
            |bytes, df| Ok(bytes + df.estimated_size(false)),
            |a, b| a + b,
        )?;
        let num_bytes = num_bytes as f64;
        let [distinct, distinct_in_half] = count_distinct(sample, &self.keys, &self.input_schema)?;

        let num_rows = sample.num_rows as f64;
        let max_rows = self.max_rows.map(|n| n as f64);
        let (groups, is_random) = estimate_groups(distinct, distinct_in_half, num_rows, max_rows);
        // Assume a large input if its size is not known. The streaming group-by is good at those,
        // unless there are very many groups.
        let max_rows = max_rows.unwrap_or((20.0 * groups).max(1e7));
        let groups = groups.min(max_rows);
        let rows_bytes = max_rows * (num_bytes / num_rows);
        let states_bytes = groups * self.num_states as f64 * STATE_BYTES;
        // With few states, the streaming group-by is faster if half of the groups fit.
        let max_groups = if self.is_order_sensitive || self.num_states > MAX_FEW_STATES {
            MAX_HOT_GROUPS
        } else {
            2.0 * MAX_HOT_GROUPS
        };
        // The sets of distinct values.
        let mut set_bytes = 0.0;
        for column in &self.unique_columns {
            let mut columns = self.keys.clone();
            if !columns.contains(column) {
                columns.push(column.clone());
                let [distinct, in_half] = count_distinct(sample, &columns, &self.input_schema)?;
                let (values, _) = estimate_groups(distinct, in_half, num_rows, Some(max_rows));
                set_bytes += values * VALUE_BYTES;
            }
        }
        let has_large_sets =
            groups >= MIN_COUNTED_GROUPS && set_bytes >= MIN_SETS_SHARE * rows_bytes;
        let port = if (self.num_states > 0 && rows_bytes <= SMALL_INPUT_BYTES)
            || rows_bytes <= states_bytes
            || has_large_sets
            || ((is_random || self.is_order_sensitive) && groups > max_groups)
        {
            PARTITIONED
        } else {
            STREAMING
        };
        if polars_config::config().verbose() {
            eprintln!(
                "group-by: about {groups:.0} groups ({distinct_in_half:.0} and {distinct:.0} in {num_rows} rows), \
                 up to {rows_bytes:.0} bytes of rows, {states_bytes:.0} bytes of states, \
                 {set_bytes:.0} bytes of distinct values: {}",
                ["streaming", "partitioned"][port]
            );
        }
        Ok(port)
    }
}

/// The number of distinct rows of these columns in the sample, and in its first half.
fn count_distinct(
    sample: &Sample,
    columns: &[PlSmallStr],
    input_schema: &SchemaRef,
) -> PolarsResult<[f64; 2]> {
    let key_schema = input_schema.try_project(columns.iter())?;
    let key_encoder = KeyEncoder::new(Arc::new(key_schema), true, &[]);
    let random_state = PlRandomState::default();
    let count = |num_rows: usize| {
        let (counter, _) = fold_sample(
            &sample.morsels,
            num_rows,
            HashCounter::new,
            |mut counter, df| {
                let keys = df.select(columns.iter().cloned())?;
                let keys = key_encoder.hash_keys(&keys, random_state.clone(), true);
                keys.for_each_hash(|_, hash| counter.insert(hash.unwrap_or(0)));
                Ok(counter)
            },
            |mut counter, other| {
                counter.combine(&other);
                counter
            },
        )?;
        PolarsResult::Ok(counter.estimate())
    };
    Ok([count(sample.num_rows)?, count(sample.num_rows.div_ceil(2))?])
}

/// The number of groups of an input that starts with `num_rows` rows, which have `distinct` groups,
/// and `distinct_in_half` in their first half, and whether the rows are in random order.
fn estimate_groups(
    distinct: f64,
    distinct_in_half: f64,
    num_rows: f64,
    max_rows: Option<f64>,
) -> (f64, bool) {
    let max_rows = max_rows.unwrap_or(1e9).max(num_rows);
    // Too few rows with the same key to tell how many groups there are.
    if distinct > 0.998 * num_rows {
        return (max_rows, true);
    }

    // Assume that the rows are in random order.
    let expected = |groups: f64, num_rows: f64| groups * (1.0 - (-num_rows / groups).exp());
    let (mut low, mut high) = (distinct.max(1.0), 500.0 * num_rows);
    for _ in 0..50 {
        let middle = (low + high) / 2.0;
        if expected(middle, num_rows) < distinct {
            low = middle;
        } else {
            high = middle;
        }
    }
    if distinct_in_half > 0.85 * expected(high, num_rows / 2.0) {
        return (high.min(max_rows), true);
    }

    // The rows of a group are close to each other, so that other groups follow at the same rate.
    let new_per_row = (distinct - distinct_in_half) / (num_rows / 2.0);
    (distinct + new_per_row * (max_rows - num_rows), false)
}

impl ComputeNode for GroupByChoiceNode {
    fn name(&self) -> &str {
        "group-by-choice"
    }

    fn update_state(
        &mut self,
        recv: &mut [PortState],
        send: &mut [PortState],
        state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        assert!(recv.len() == 1 && send.len() == 2);

        // State transitions.
        if let State::Sample(sample) = &mut self.state
            && (recv[0] == PortState::Done || sample.num_rows >= self.sample_rows)
        {
            let port = self.params.choose(sample, recv[0] == PortState::Done)?;
            let sample = BufferedStream::new(
                "group-by-sample".into(),
                std::mem::take(&mut sample.morsels),
                MorselSeq::default(),
                state.task_metrics.clone(),
            );
            self.state = State::Send { sample, port };
        }
        let is_done = match &self.state {
            State::Sample(_) => send.iter().all(|s| *s == PortState::Done),
            State::Send { sample, port } => {
                send[*port] == PortState::Done || (sample.is_empty() && recv[0] == PortState::Done)
            },
            State::Done => true,
        };
        if is_done {
            self.state = State::Done;
        }

        // Communicate our state.
        match &self.state {
            State::Sample(_) => {
                recv[0] = PortState::Ready;
                send.fill(PortState::Blocked);
            },
            State::Send { sample, port } => {
                send[1 - port] = PortState::Done;
                if recv[0] == PortState::Done {
                    assert!(!sample.is_empty());
                    send[*port] = PortState::Ready;
                } else {
                    std::mem::swap(&mut send[*port], &mut recv[0]);
                }
            },
            State::Done => {
                recv[0] = PortState::Done;
                send.fill(PortState::Done);
            },
        }
        Ok(())
    }

    fn memory_usage(&self) -> NodeMemoryUsage {
        match &self.state {
            State::Sample(_) => NodeMemoryUsage::WillAccumulate,
            State::Send { sample, .. } if !sample.is_empty() => NodeMemoryUsage::Draining,
            _ => NodeMemoryUsage::Bounded,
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
        assert!(recv_ports.len() == 1 && send_ports.len() == 2);
        match &mut self.state {
            State::Sample(sample) => {
                assert!(send_ports.iter().all(|s| s.is_none()));
                join_handles.push(scope.spawn_task(
                    TaskPriority::High,
                    sample_sink(
                        // In order, so that the rows are sent in order later.
                        recv_ports[0].take().unwrap().serial(),
                        &mut sample.morsels,
                        &mut sample.num_rows,
                        sample.limit.clone(),
                        Arc::default(),
                        &sample.spill_ctx,
                    ),
                ));
            },
            State::Send { sample, port } => {
                let receivers = sample
                    .reinsert(
                        state.num_pipelines,
                        recv_ports[0].take(),
                        scope,
                        join_handles,
                    )
                    .unwrap();
                let senders = send_ports[*port].take().unwrap().parallel();
                for (mut recv, mut send) in receivers.into_iter().zip(senders) {
                    join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                        while let Ok(morsel) = recv.recv().await {
                            if send.send(morsel).await.is_err() {
                                break;
                            }
                        }
                        Ok(())
                    }));
                }
            },
            State::Done => unreachable!(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{HashCounter, estimate_groups};

    #[test]
    fn test_estimate_groups() {
        let num_rows = 100_000.0;
        let max_rows = 1e7;
        let check = |distinct: f64, distinct_in_half: f64, expected: f64, is_random: bool| {
            let (actual, is_actually_random) =
                estimate_groups(distinct, distinct_in_half, num_rows, Some(max_rows));
            assert_eq!(is_actually_random, is_random);
            assert!(
                (actual / expected - 1.0).abs() < 1e-6,
                "{actual} {expected}"
            );
        };
        // Rows in random order.
        for groups in [1.0_f64, 100.0, 50_000.0, 100_000.0, 500_000.0, 5e6] {
            let distinct = |num_rows: f64| groups * (1.0 - (-num_rows / groups).exp());
            check(distinct(num_rows), distinct(num_rows / 2.0), groups, true);
        }
        // Rows sorted by group.
        for rows_per_group in [2.0, 10.0, 1_000.0] {
            let distinct = num_rows / rows_per_group;
            check(distinct, distinct / 2.0, max_rows / rows_per_group, false);
        }
        // Each row is a group.
        check(99_900.0, 49_950.0, max_rows, true);
    }

    #[test]
    fn test_hash_counter() {
        for num_hashes in [1_u64, 1_000, 200_000, 1_000_000] {
            let mut counters = [HashCounter::new(), HashCounter::new()];
            for i in 0..2 * num_hashes {
                // Each of them twice.
                let hash = (i % num_hashes + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                let hash = (hash ^ (hash >> 31)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                counters[(i % 3 == 0) as usize].insert(hash ^ (hash >> 32));
            }
            let [mut counter, other] = counters;
            counter.combine(&other);
            let error = counter.estimate() / num_hashes as f64 - 1.0;
            assert!(error.abs() < 2e-3, "{error} for {num_hashes}");
        }
    }
}
