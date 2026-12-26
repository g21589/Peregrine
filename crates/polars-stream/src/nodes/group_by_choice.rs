//! Chooses how the groups of a group-by are aggregated, from a sample of its input.
//!
//! The streaming [`super::group_by`] keeps states per group, which take little memory if there are
//! few groups. With millions of groups the states take more memory than the rows themselves, the
//! more so if they depend on the order of the rows. Then [`super::partitioned_group_by`] needs less
//! memory and time. It also adds up floats in the same order as the in-memory engine, so that even
//! the last digits are the same.
//!
//! The node sends all rows to one of its two outputs, one per kind of group-by.

use std::sync::Arc;

use polars_core::prelude::PlRandomState;
use polars_core::schema::SchemaRef;
use polars_expr::hash_keys::KeyEncoder;
use polars_ooc::MostRecentSpillContext;
use polars_utils::cardinality_sketch::CardinalitySketch;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::relaxed_cell::RelaxedCell;

use super::compute_node_prelude::*;
use super::joins::{BufferedStream, fold_sample, sample_sink};

/// The outputs of the node.
pub const STREAMING: usize = 0;
pub const PARTITIONED: usize = 1;

const DEFAULT_SAMPLE_ROWS: usize = 1 << 17;

/// Inputs that take less than this are partitioned whatever the number of groups is.
const SMALL_INPUT_BYTES: f64 = (64 << 20) as f64;

/// The memory that one state of one group takes in the hot tables, the pre-aggregates and the
/// tables of the partitions together.
const STATE_BYTES: f64 = 72.0;

/// The hot tables of the streaming group-by do not hold more groups than about this. States that
/// depend on the order of the rows are kept for each time that a group leaves the hot table.
const MAX_HOT_GROUPS: f64 = (1 << 16) as f64;

pub struct Params {
    /// The keys are columns of the input.
    pub keys: Vec<PlSmallStr>,
    pub input_schema: SchemaRef,
    /// The number of states that the streaming group-by keeps per group.
    pub num_states: usize,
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
        let key_schema = self.input_schema.try_project(self.keys.iter())?;
        let key_encoder = KeyEncoder::new(Arc::new(key_schema), true, &[]);
        let random_state = PlRandomState::default();
        let fold = |num_rows: usize| {
            let ((sketch, num_bytes), _) = fold_sample(
                &sample.morsels,
                num_rows,
                || (CardinalitySketch::new(), 0),
                |(mut sketch, num_bytes), df| {
                    let keys = df.select(self.keys.iter().cloned())?;
                    let keys = key_encoder.hash_keys(&keys, random_state.clone(), true);
                    keys.for_each_hash(|_, hash| sketch.insert(hash.unwrap_or(0)));
                    Ok((sketch, num_bytes + df.estimated_size(false)))
                },
                |(mut sketch, num_bytes), (other, other_bytes)| {
                    sketch.combine(&other);
                    (sketch, num_bytes + other_bytes)
                },
            )?;
            PolarsResult::Ok((sketch.estimate() as f64, num_bytes as f64))
        };
        let (distinct, num_bytes) = fold(sample.num_rows)?;
        let (distinct_in_half, _) = fold(sample.num_rows.div_ceil(2))?;

        let num_rows = sample.num_rows as f64;
        let max_rows = self.max_rows.map(|n| n as f64);
        let groups = estimate_groups(distinct, distinct_in_half, num_rows, max_rows);
        // Assume a large input if its size is not known. The streaming group-by is good at those,
        // unless there are very many groups.
        let max_rows = max_rows.unwrap_or((20.0 * groups).max(1e7));
        let groups = groups.min(max_rows);
        let rows_bytes = max_rows * (num_bytes / num_rows);
        let states_bytes = groups * self.num_states as f64 * STATE_BYTES;
        let port = if rows_bytes <= SMALL_INPUT_BYTES
            || rows_bytes <= states_bytes
            || (self.is_order_sensitive && groups > MAX_HOT_GROUPS)
        {
            PARTITIONED
        } else {
            STREAMING
        };
        if polars_config::config().verbose() {
            eprintln!(
                "group-by: about {groups:.0} groups ({distinct_in_half} and {distinct} in {num_rows} rows), \
                 up to {rows_bytes:.0} bytes of rows, {states_bytes:.0} bytes of states: {}",
                ["streaming", "partitioned"][port]
            );
        }
        Ok(port)
    }
}

/// The number of groups of an input that starts with `num_rows` rows, which have `distinct` groups,
/// and `distinct_in_half` in their first half.
fn estimate_groups(
    distinct: f64,
    distinct_in_half: f64,
    num_rows: f64,
    max_rows: Option<f64>,
) -> f64 {
    let max_rows = max_rows.unwrap_or(1e9).max(num_rows);
    // The sketch is off by a few percent.
    if distinct > 0.95 * num_rows {
        return max_rows;
    }

    // Assume that the rows are in random order.
    let expected = |groups: f64, num_rows: f64| groups * (1.0 - (-num_rows / groups).exp());
    let (mut low, mut high) = (distinct.max(1.0), 20.0 * num_rows);
    for _ in 0..50 {
        let middle = (low + high) / 2.0;
        if expected(middle, num_rows) < distinct {
            low = middle;
        } else {
            high = middle;
        }
    }
    if distinct_in_half > 0.85 * expected(high, num_rows / 2.0) {
        return high.min(max_rows);
    }

    // The rows of a group are close to each other, so that other groups follow at the same rate.
    let new_per_row = (distinct - distinct_in_half) / (num_rows / 2.0);
    distinct + new_per_row * (max_rows - num_rows)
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
    use super::estimate_groups;

    #[test]
    fn test_estimate_groups() {
        let num_rows = 100_000.0;
        let max_rows = 1e7;
        let check = |distinct: f64, distinct_in_half: f64, expected: f64| {
            let actual = estimate_groups(distinct, distinct_in_half, num_rows, Some(max_rows));
            assert!(
                (actual / expected - 1.0).abs() < 1e-6,
                "{actual} {expected}"
            );
        };
        // Rows in random order.
        for groups in [1.0_f64, 100.0, 50_000.0, 100_000.0, 500_000.0] {
            let distinct = |num_rows: f64| groups * (1.0 - (-num_rows / groups).exp());
            check(distinct(num_rows), distinct(num_rows / 2.0), groups);
        }
        // Rows sorted by group.
        for rows_per_group in [2.0, 10.0, 1_000.0] {
            let distinct = num_rows / rows_per_group;
            check(distinct, distinct / 2.0, max_rows / rows_per_group);
        }
        // Each row is a group.
        check(99_000.0, 49_500.0, max_rows);
    }
}
