use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use parking_lot::Mutex;
use polars_core::prelude::*;
use polars_core::runtime::RAYON;
use polars_expr::state::ExecutionState;
use polars_utils::aliases::PlRandomState;
use polars_utils::hashing::HashPartitioner;
use rayon::prelude::*;

use super::WindowParams;
use super::evaluate::{SortedPartition, evaluate_partition, in_row_order, window_bytes_per_row};
use super::flush::OutputUnit;
use super::tuning::RowSizes;
use crate::hash_shuffle::split::{NullRows, split};
use crate::morsel::MorselSeq;
use crate::utils::partitioned_rows::{
    DEFAULT_BUFFER_BYTES, PartitionedRows, ResultsInOrder, SplitMorsel, default_num_partitions,
};

/// The size of the input from which on its rows are partitioned as they arrive.
const MAX_WHOLE_BYTES: usize = 32 << 20;

/// The most working memory that the partitions evaluated at the same time may need together.
const MAX_WORK_BYTES: usize = 128 << 20;

/// The columns that the windows read, compressed in hash partitions as they arrive, and the other
/// columns that are output, compressed as morsels. Until the input needs more than
/// `MAX_WHOLE_BYTES`, its rows are not partitioned.
pub struct OrderedPartitions {
    whole_bytes: AtomicUsize,
    partitioning: AtomicBool,
    rows: PartitionedRows,
    morsels: Mutex<Vec<(MorselSeq, SplitMorsel)>>,
    partitioner: HashPartitioner,
    random_state: PlRandomState,
}

impl OrderedPartitions {
    pub fn new(num_pipelines: usize) -> Self {
        let num_partitions = default_num_partitions(num_pipelines);
        Self {
            whole_bytes: AtomicUsize::new(0),
            partitioning: AtomicBool::new(false),
            rows: PartitionedRows::new(num_partitions, DEFAULT_BUFFER_BYTES),
            morsels: Mutex::default(),
            partitioner: HashPartitioner::new(num_partitions, 0),
            random_state: PlRandomState::default(),
        }
    }

    /// Whether rows are partitioned as they arrive.
    pub fn is_partitioning(&self) -> bool {
        self.partitioning.load(Ordering::Relaxed)
    }

    /// Counts a morsel that is stored whole, and starts partitioning once they need too much
    /// memory.
    pub fn add_whole_bytes(&self, bytes: usize) {
        let total = self.whole_bytes.fetch_add(bytes, Ordering::Relaxed) + bytes;
        if total > MAX_WHOLE_BYTES {
            self.partitioning.store(true, Ordering::Relaxed);
        }
    }

    /// Adds the rows of `df` to their partitions.
    pub fn insert(
        &self,
        seq: MorselSeq,
        df: &DataFrame,
        params: &WindowParams,
    ) -> PolarsResult<()> {
        if df.height() == 0 {
            return Ok(());
        }
        let mut read = df.select(params.read_schema.iter_names_cloned())?;
        // Gathering rows by index needs single-chunk columns.
        read.rechunk_mut();
        let keys = read.select(params.partition_by.iter().cloned())?;
        let keys = params
            .key_encoder
            .hash_keys(&keys, self.random_state.clone(), true);
        let split = split(&keys, None, &self.partitioner, NullRows::FirstPartition);
        let split = split.expect("there are several partitions");
        drop(keys);
        self.rows.insert(seq, &read, &split);
        drop(read);

        let kept = (!params.kept_columns.is_empty())
            .then(|| df.select(params.kept_columns.iter().cloned()))
            .transpose()?;
        let morsel = SplitMorsel::new(
            df.height(),
            &split,
            self.rows.num_partitions(),
            kept.as_ref(),
        );
        self.morsels.lock().push((seq, morsel));
        Ok(())
    }

    /// Evaluates the windows of every partition and returns the output.
    pub fn evaluate(
        self,
        params: &WindowParams,
        state: &ExecutionState,
    ) -> PolarsResult<Vec<OutputUnit>> {
        let mut morsels = self.morsels.into_inner();
        // Keeps the order of morsels with the same sequence number: they come from one pipeline.
        morsels.sort_by_key(|(seq, _)| *seq);
        let morsels = morsels.into_iter().map(|(_, morsel)| morsel).collect();
        let results = ResultsInOrder::new(morsels, self.rows.num_partitions());

        let mut partitions: Vec<_> = (self.rows.into_partitions().into_iter().enumerate())
            .filter(|(_, partition)| !partition.is_empty())
            .collect();
        partitions.sort_by_key(|(_, partition)| std::cmp::Reverse(partition.bytes()));
        let row_sizes = RowSizes {
            read: 0,
            window: window_bytes_per_row(params),
        };
        if polars_core::config::verbose() {
            eprintln!(
                "window: {} partitions, {} output ranges",
                partitions.len(),
                results.num_ranges()
            );
        }

        let mut partitions = partitions.into_iter().peekable();
        while partitions.peek().is_some() {
            // Evaluate as many partitions together as fit in the working memory, at least one.
            let mut batch = Vec::new();
            let mut batch_work = 0;
            while let Some(partition) = partitions.next_if(|(_, partition)| {
                let work = 2 * partition.bytes() + partition.height() * row_sizes.work();
                batch_work += work;
                batch_work == work || batch_work <= MAX_WORK_BYTES
            }) {
                batch.push(partition);
            }
            RAYON.install(|| {
                batch.into_par_iter().try_for_each(|(p, partition)| {
                    let mut df = partition.into_df();
                    df.rechunk_mut();
                    let height = df.height();
                    let SortedPartition {
                        df,
                        windows,
                        gathered_row_for_sorted_row,
                    } = evaluate_partition(params, df, &self.random_state, state)?;
                    drop(df);
                    let windows = in_row_order(windows, gathered_row_for_sorted_row);
                    // SAFETY: the window columns have the height of the partition and unique names.
                    let windows = unsafe { DataFrame::new_unchecked(height, windows) };
                    results.insert(p, &windows, None);
                    PolarsResult::Ok(())
                })
            })?;
        }

        let results = Arc::new(results);
        Ok((0..results.num_ranges())
            .map(|range| OutputUnit::Restored {
                bytes: results.num_rows(range) * row_sizes.work(),
                results: results.clone(),
                range,
            })
            .collect())
    }
}
