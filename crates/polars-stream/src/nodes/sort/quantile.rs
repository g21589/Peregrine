//! Quantiles of a column.
//!
//! If there are few different values, it is enough to count them. Otherwise they are kept
//! compressed. They are counted in many buckets, and only those of the few buckets that have the
//! quantiles are read again.

use std::sync::OnceLock;

use polars_arrow::array::PrimitiveArray;
use polars_compute::rolling::QuantileMethod;
use polars_core::prelude::*;
use polars_core::scalar::Scalar;
#[cfg(feature = "dtype-f16")]
use polars_utils::float16::pf16;
use polars_utils::total_ord::canonical_f64;

use super::keys::{order_f32, order_f64};
use super::*;

/// The number of buckets.
const NUM_BUCKETS: usize = 1 << 14;
/// Buckets with more values are divided into buckets again.
const MAX_VALUES: usize = 1 << 18;
/// The number of values that give the first buckets.
const NUM_SAMPLES: usize = 1 << 12;

/// The input of the node.
struct Input {
    blocks: Mutex<InputBlocks>,
    bytes: AtomicU64,
    /// Set if values of this type can be counted.
    counter: Option<ValueCounter>,
    /// Set once there is a value.
    buckets: OnceLock<Buckets>,
}

#[derive(Default)]
struct InputBlocks {
    /// The first part of the input, enough of it to have all of a small one. The flag tells
    /// whether the values were counted.
    first: Vec<(DataFrame, bool)>,
    /// Values that were not counted and are not in the first part, not in the order in which they
    /// arrived.
    blocks: Vec<CompressedFrame>,
    /// The number of values in each bucket.
    heights: Vec<usize>,
}

enum QuantileState {
    Buffer(Input),
    Source(InMemorySourceNode),
    Done,
}

/// Which quantiles to return.
#[derive(Clone, Debug)]
pub struct Quantiles {
    pub fractions: Vec<f64>,
    pub method: QuantileMethod,
    /// Whether the output is a list. Otherwise there is one fraction.
    pub is_list: bool,
}

/// Aggregates the only column to its quantiles.
pub struct QuantileNode {
    state: QuantileState,
    quantiles: Quantiles,
    input_schema: Arc<Schema>,
    tuning: SortTuning,
}

/// Whether the node supports a column of this type.
pub fn has_quantiles(dtype: &DataType) -> bool {
    (dtype.is_primitive_numeric() || dtype.is_temporal())
        && !matches!(dtype, DataType::Int128 | DataType::UInt128)
}

/// Divides integers into buckets of the same width.
#[derive(Clone, Copy)]
struct Buckets {
    /// The smallest and the largest integer in any bucket. The first and the last bucket are
    /// wider if the others do not reach these.
    range: (u64, u64),
    /// The start of the second bucket, less the width of a bucket.
    start: u64,
    /// The width is a power of two.
    log2_width: u32,
}

impl Buckets {
    /// Buckets for the integers of `range`, most of which are between `min` and `max`.
    fn new(range: (u64, u64), min: u64, max: u64) -> Self {
        let num_bits = 64 - (max - min).leading_zeros();
        Self {
            range,
            start: min,
            log2_width: num_bits.saturating_sub(NUM_BUCKETS.ilog2()),
        }
    }

    #[inline(always)]
    fn bucket(&self, integer: u64) -> usize {
        let bucket = integer.saturating_sub(self.start) >> self.log2_width;
        bucket.min(NUM_BUCKETS as u64 - 1) as usize
    }

    /// The smallest and the largest integer of a bucket.
    fn range_of(&self, bucket: usize) -> (u64, u64) {
        let start_of = |bucket: usize| {
            let start = self.start as u128 + ((bucket as u128) << self.log2_width);
            start.min(self.range.1 as u128) as u64
        };
        let start = if bucket == 0 {
            self.range.0
        } else {
            start_of(bucket)
        };
        let end = if bucket == NUM_BUCKETS - 1 {
            self.range.1
        } else {
            let end = self.start as u128 + ((bucket as u128 + 1) << self.log2_width) - 1;
            end.min(self.range.1 as u128) as u64
        };
        (start, end)
    }
}

/// Calls `f` with the index of each value that is not null, and an integer. The integers have the
/// same order as the values.
fn for_each_integer(values: &Series, mut f: impl FnMut(usize, u64)) {
    let physical = values.to_physical_repr();
    let mut first = 0;
    for array in physical.chunks() {
        let validity = array.validity().filter(|v| v.unset_bits() > 0);
        macro_rules! integers {
            ($t:ty, $f:expr) => {{
                let array: &PrimitiveArray<$t> = array.as_any().downcast_ref().unwrap();
                let values = array.values().as_slice();
                match validity {
                    None => (values.iter().enumerate()).for_each(|(i, v)| f(first + i, $f(*v))),
                    Some(validity) => {
                        (validity.true_idx_iter()).for_each(|i| f(first + i, $f(values[i])))
                    },
                }
            }};
        }
        match physical.dtype() {
            DataType::UInt8 => integers!(u8, |v| v as u64),
            DataType::UInt16 => integers!(u16, |v| v as u64),
            DataType::UInt32 => integers!(u32, |v| v as u64),
            DataType::UInt64 => integers!(u64, |v| v),
            DataType::Int8 => integers!(i8, |v| (v as i64 as u64) ^ (1 << 63)),
            DataType::Int16 => integers!(i16, |v| (v as i64 as u64) ^ (1 << 63)),
            DataType::Int32 => integers!(i32, |v| (v as i64 as u64) ^ (1 << 63)),
            DataType::Int64 => integers!(i64, |v| (v as u64) ^ (1 << 63)),
            #[cfg(feature = "dtype-f16")]
            DataType::Float16 => integers!(pf16, |v: pf16| order_f32(v.into())),
            DataType::Float32 => integers!(f32, order_f32),
            DataType::Float64 => integers!(f64, |v| order_f64(canonical_f64(v))),
            dtype => unreachable!("no quantiles of {dtype}"),
        }
        first += array.len();
    }
}

/// Buckets for a column of which these are some values. Returns `None` if all are null.
fn buckets_from(values: &Series) -> Option<Buckets> {
    let step = values.len().div_ceil(NUM_SAMPLES).max(1);
    let rows: Vec<_> = (0..values.len())
        .step_by(step)
        .map(|i| i as IdxSize)
        .collect();
    let find = |values: &Series| {
        let (mut min, mut max) = (u64::MAX, 0);
        for_each_integer(values, |_, integer| {
            min = min.min(integer);
            max = max.max(integer);
        });
        (min <= max).then(|| Buckets::new((0, u64::MAX), min, max))
    };
    // SAFETY: the rows are in bounds.
    let sample = unsafe { values.take_slice_unchecked(&rows) };
    find(&sample).or_else(|| find(values))
}

/// The number of values in each bucket.
fn count(values: &Series, buckets: &Buckets, heights: &mut Vec<usize>) {
    heights.resize(NUM_BUCKETS, 0);
    for_each_integer(values, |_, integer| heights[buckets.bucket(integer)] += 1);
}

fn add(mut a: Vec<usize>, b: Vec<usize>) -> Vec<usize> {
    if a.is_empty() {
        return b;
    }
    a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
    a
}

/// Finds values by their position in the sorted column.
struct Selection<'a> {
    chunks: &'a [CompressedFrame],
    name: &'a PlSmallStr,
}

impl Selection<'_> {
    fn values(&self, chunk: &CompressedFrame) -> Column {
        chunk.decompress_column(self.name).unwrap()
    }

    /// Returns the values at these positions, which are sorted, among those in the buckets.
    fn find(
        &self,
        positions: &[usize],
        buckets: Buckets,
        heights: Vec<usize>,
    ) -> PolarsResult<Vec<Series>> {
        let mut output: Vec<Option<Series>> = vec![None; positions.len()];
        // The buckets that have one of the values, with the positions of their first value.
        let mut needed: Vec<(usize, usize)> = Vec::new();
        let mut positions_left = positions.iter().peekable();
        let mut start = 0;
        for (bucket, height) in heights.iter().enumerate() {
            let end = start + height;
            if positions_left
                .next_if(|position| **position < end)
                .is_some()
            {
                needed.push((bucket, start));
                while positions_left
                    .next_if(|position| **position < end)
                    .is_some()
                {}
            }
            start = end;
        }
        assert!(positions_left.next().is_none());
        let of_bucket = |bucket: usize, start: usize| {
            let range = start..start + heights[bucket];
            (0..positions.len()).filter(move |i| range.contains(&positions[*i]))
        };

        // One value of each bucket is enough if they are all equal.
        let has_one_value = |bucket: usize| {
            let (first, last) = buckets.range_of(bucket);
            first == last
        };
        let is_large = |bucket: usize| heights[bucket] > MAX_VALUES && !has_one_value(bucket);
        let (large, small): (Vec<_>, Vec<_>) = needed
            .into_iter()
            .partition(|(bucket, _)| is_large(*bucket));

        for (bucket, start) in large {
            let range = buckets.range_of(bucket);
            let is_in_range = |integer| range.0 <= integer && integer <= range.1;
            let (min, max) = (self.chunks.par_iter())
                .map(|chunk| {
                    let (mut min, mut max) = (u64::MAX, 0);
                    for_each_integer(self.values(chunk).as_materialized_series(), |_, integer| {
                        if is_in_range(integer) {
                            min = min.min(integer);
                            max = max.max(integer);
                        }
                    });
                    (min, max)
                })
                .reduce(|| (u64::MAX, 0), |a, b| (a.0.min(b.0), a.1.max(b.1)));
            let new = Buckets::new((min, max), min, max);
            let heights = (self.chunks.par_iter())
                .map(|chunk| {
                    let mut heights = vec![0; NUM_BUCKETS];
                    for_each_integer(self.values(chunk).as_materialized_series(), |_, integer| {
                        if is_in_range(integer) {
                            heights[new.bucket(integer)] += 1;
                        }
                    });
                    heights
                })
                .reduce(Vec::new, |a, b| if b.is_empty() { a } else { add(a, b) });
            let indices: Vec<_> = of_bucket(bucket, start).collect();
            let positions: Vec<_> = indices.iter().map(|i| positions[*i] - start).collect();
            for (i, value) in indices
                .into_iter()
                .zip(self.find(&positions, new, heights)?)
            {
                output[i] = Some(value);
            }
        }
        if small.is_empty() {
            return Ok(output.into_iter().flatten().collect());
        }

        // The index of each bucket in `small`.
        let mut slots = vec![u16::MAX; NUM_BUCKETS];
        for (slot, (bucket, _)) in small.iter().enumerate() {
            slots[*bucket] = slot as u16;
        }
        let (first, last) = buckets.range;
        let parts: Vec<_> = (self.chunks.par_iter())
            .map(|chunk| {
                let values = self.values(chunk);
                let values = values.as_materialized_series();
                let mut rows = vec![Vec::new(); small.len()];
                for_each_integer(values, |i, integer| {
                    let slot = slots[buckets.bucket(integer)];
                    if slot != u16::MAX && first <= integer && integer <= last {
                        let rows: &mut Vec<_> = &mut rows[slot as usize];
                        if rows.is_empty() || !has_one_value(small[slot as usize].0) {
                            rows.push(i as IdxSize);
                        }
                    }
                });
                // SAFETY: these are rows of the chunk.
                let parts = rows
                    .iter()
                    .map(|rows| unsafe { values.take_slice_unchecked(rows) });
                parts.collect::<Vec<_>>()
            })
            .collect();
        for (slot, (bucket, start)) in small.into_iter().enumerate() {
            let mut parts = parts.iter().map(|parts| &parts[slot]);
            let mut values = parts.next().unwrap().clone();
            for part in parts {
                values.append(part)?;
            }
            let values = values.sort(SortOptions::default())?;
            for i in of_bucket(bucket, start) {
                let index = if has_one_value(bucket) {
                    0
                } else {
                    positions[i] - start
                };
                output[i] = Some(values.take_slice(&[index as IdxSize])?);
            }
        }
        Ok(output.into_iter().flatten().collect())
    }
}

impl QuantileNode {
    pub fn new(input_schema: Arc<Schema>, quantiles: Quantiles) -> Self {
        assert!(input_schema.len() == 1);
        assert!(quantiles.is_list || quantiles.fractions.len() == 1);
        assert!(has_quantiles(input_schema.get_at_index(0).unwrap().1));
        let (name, dtype) = input_schema.get_at_index(0).unwrap();
        let key = SortKey {
            name: name.clone(),
            descending: false,
            nulls_last: true,
        };
        let counter = ValueCounter::new(key, dtype);
        Self {
            state: QuantileState::Buffer(Input {
                blocks: Default::default(),
                bytes: AtomicU64::new(0),
                counter,
                buckets: OnceLock::new(),
            }),
            quantiles,
            input_schema,
            tuning: SortTuning::from_env(),
        }
    }

    fn finish_input(&self, input: Input) -> PolarsResult<DataFrame> {
        let Quantiles {
            fractions,
            method,
            is_list,
        } = &self.quantiles;
        let (name, dtype) = self.input_schema.get_at_index(0).unwrap();
        let is_large = input.bytes.load(Ordering::Relaxed) > self.tuning.compress_threshold_bytes;
        let quantiles: Vec<_> = if is_large {
            RAYON.install(|| self.quantiles_of_large_input(input))?
        } else {
            let empty = DataFrame::empty_with_schema(&self.input_schema);
            let frames = input
                .blocks
                .into_inner()
                .first
                .into_iter()
                .map(|(df, _)| df);
            let df = accumulate_dataframes_vertical_unchecked([empty].into_iter().chain(frames));
            let values = df.columns()[0].as_materialized_series();
            (fractions.iter())
                .map(|fraction| values.quantile_reduce(*fraction, *method))
                .collect::<PolarsResult<_>>()?
        };
        let scalar = if *is_list {
            let no_values = Series::new_empty(PlSmallStr::EMPTY, dtype);
            let dtype = no_values.quantile_reduce(0.5, *method)?.dtype().clone();
            let values: Vec<_> = quantiles.iter().map(|q| q.value().clone()).collect();
            let name = PlSmallStr::from_static("quantiles");
            let values = Series::from_any_values_and_dtype(name, &values, &dtype, true)?;
            Scalar::new(DataType::List(Box::new(dtype)), AnyValue::List(values))
        } else {
            quantiles.into_iter().next().unwrap()
        };
        Ok(scalar.into_column(name.clone()).into_frame())
    }

    fn quantiles_of_large_input(&self, input: Input) -> PolarsResult<Vec<Scalar>> {
        let (name, _) = self.input_schema.get_at_index(0).unwrap();
        let counted = input.counter.and_then(ValueCounter::finish);
        let mut blocks = input.blocks.into_inner();
        blocks.first.retain(|(_, is_counted)| !is_counted);
        if blocks.first.is_empty()
            && blocks.blocks.is_empty()
            && let Some(counted) = counted
        {
            let value_at = |position: &usize| {
                let value = counted.rows(*position..position + 1);
                value.take_materialized_series()
            };
            return self.quantiles_of(counted.len(), |positions| {
                Ok(positions.iter().map(value_at).collect())
            });
        }

        // The counted values and the others have to be in the same buckets.
        let first = std::mem::take(&mut blocks.first);
        let first = first.into_par_iter().map(|(df, _)| df);
        let num_counted = counted.as_ref().map_or(0, |values| values.len());
        let starts = (0..num_counted)
            .into_par_iter()
            .step_by(ROWS_PER_COUNTED_BLOCK);
        let counted = starts.map(|start| {
            let range = start..num_counted.min(start + ROWS_PER_COUNTED_BLOCK);
            (counted.as_ref().unwrap().rows(range)).into_frame()
        });
        let others = (first.chain(counted))
            .fold(InputBlocks::default, |mut blocks, df| {
                blocks.push(&df, &input.buckets);
                blocks
            })
            .reduce(InputBlocks::default, InputBlocks::append);
        let InputBlocks {
            blocks, heights, ..
        } = blocks.append(others);
        let chunks = Selection {
            chunks: &blocks,
            name,
        };
        self.quantiles_of(heights.iter().sum(), |positions| {
            chunks.find(positions, input.buckets.into_inner().unwrap(), heights)
        })
    }

    /// Computes the quantiles of so many values. `find` returns the values at some positions, which
    /// are sorted.
    fn quantiles_of(
        &self,
        num_values: usize,
        find: impl FnOnce(&[usize]) -> PolarsResult<Vec<Series>>,
    ) -> PolarsResult<Vec<Scalar>> {
        let Quantiles {
            fractions, method, ..
        } = &self.quantiles;
        if num_values == 0 {
            let (name, dtype) = self.input_schema.get_at_index(0).unwrap();
            let no_values = Series::new_empty(name.clone(), dtype);
            let quantiles = fractions.iter();
            return quantiles
                .map(|fraction| no_values.quantile_reduce(*fraction, *method))
                .collect();
        }
        let indices: Vec<_> = (fractions.iter())
            .map(|fraction| quantile_indices(num_values, *fraction, *method))
            .collect();
        let mut positions: Vec<_> = indices
            .iter()
            .flat_map(|(lower, upper, _)| [*lower, *upper])
            .collect();
        positions.sort_unstable();
        positions.dedup();
        let values = find(&positions)?;
        let value_at = |position: usize| &values[positions.binary_search(&position).unwrap()];
        let quantiles = indices.into_iter().map(|(lower, upper, fraction)| {
            // The quantile of two values at this fraction is computed from both of them and the
            // same fraction.
            if lower == upper {
                value_at(lower).quantile_reduce(0.0, *method)
            } else {
                let mut values = value_at(lower).clone();
                values.append(value_at(upper))?;
                values.quantile_reduce(fraction, *method)
            }
        });
        quantiles.collect()
    }
}

impl InputBlocks {
    /// Adds values that were not counted.
    fn push(&mut self, df: &DataFrame, buckets: &OnceLock<Buckets>) {
        let values = df.columns()[0].as_materialized_series();
        if buckets.get().is_none()
            && let Some(new) = buckets_from(values)
        {
            buckets.get_or_init(|| new);
        }
        if let Some(buckets) = buckets.get() {
            count(values, buckets, &mut self.heights);
        }
        self.blocks
            .push(CompressedFrame::new_indexable(df, &SharedTables::default()));
    }

    fn append(mut self, mut other: Self) -> Self {
        self.first.append(&mut other.first);
        self.blocks.append(&mut other.blocks);
        if !other.heights.is_empty() {
            self.heights = add(self.heights, other.heights);
        }
        self
    }
}

impl Input {
    /// Starts to receive the input.
    fn spawn_receivers<'env, 's>(
        &'env self,
        scope: &'s TaskScope<'s, 'env>,
        recv: RecvPort<'_>,
        tuning: &'env SortTuning,
        join_handles: &mut Vec<JoinHandle<PolarsResult<()>>>,
    ) {
        for mut recv in recv.parallel() {
            join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                let mut input = InputBlocks::default();
                let mut counts = ValueCounts::default();
                while let Ok(mut morsel) = recv.recv().await {
                    morsel.take_consume_token();
                    let df = morsel.into_df().await;
                    if df.height() == 0 {
                        continue;
                    }
                    let size = df.estimated_size(false) as u64;
                    let total = self.bytes.fetch_add(size, Ordering::Relaxed) + size;
                    let is_counted = self.counter.as_ref().is_some_and(|counter| {
                        counter.count(df.columns()[0].as_materialized_series(), &mut counts)
                    });
                    if total <= tuning.compress_threshold_bytes {
                        input.first.push((df, is_counted));
                        continue;
                    }
                    input.first.retain(|(_, is_counted)| !is_counted);
                    if !is_counted {
                        input.push(&df, &self.buckets);
                    }
                }
                if let Some(counter) = &self.counter {
                    counter.add(counts);
                }
                let mut all = self.blocks.lock();
                *all = std::mem::take(&mut *all).append(input);
                Ok(())
            }));
        }
    }
}

impl ComputeNode for QuantileNode {
    fn name(&self) -> &str {
        "quantile"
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
            _ if send[0] == PortState::Done => self.state = QuantileState::Done,
            QuantileState::Buffer(_) if recv[0] == PortState::Done => {
                let QuantileState::Buffer(input) =
                    std::mem::replace(&mut self.state, QuantileState::Done)
                else {
                    unreachable!()
                };
                let output = Arc::new(self.finish_input(input)?);
                self.state =
                    QuantileState::Source(InMemorySourceNode::new(output, MorselSeq::new(0)));
            },
            _ => {},
        }
        if let QuantileState::Source(source) = &mut self.state {
            source.update_state(&mut [], send, state)?;
            if send[0] == PortState::Done {
                self.state = QuantileState::Done;
            }
        }

        // Communicate our state.
        (recv[0], send[0]) = match &self.state {
            QuantileState::Buffer(_) => (PortState::Ready, PortState::Blocked),
            QuantileState::Source(_) => (PortState::Done, PortState::Ready),
            QuantileState::Done => (PortState::Done, PortState::Done),
        };
        Ok(())
    }

    fn memory_usage(&self) -> NodeMemoryUsage {
        match &self.state {
            QuantileState::Buffer(_) => NodeMemoryUsage::Accumulating,
            QuantileState::Source(source) => source.memory_usage(),
            QuantileState::Done => NodeMemoryUsage::Bounded,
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
            QuantileState::Buffer(input) => {
                assert!(send_ports[0].is_none());
                let recv = recv_ports[0].take().unwrap();
                input.spawn_receivers(scope, recv, &self.tuning, join_handles);
            },
            QuantileState::Source(source) => {
                assert!(recv_ports[0].is_none());
                source.spawn(scope, &mut [], send_ports, state, join_handles);
            },
            QuantileState::Done => unreachable!(),
        }
    }
}
