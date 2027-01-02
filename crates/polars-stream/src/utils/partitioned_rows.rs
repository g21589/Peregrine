//! Rows that are kept until all have arrived, compressed and split into partitions, and columns
//! that are computed per partition and put back in the order of the rows.

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use parking_lot::Mutex;
use polars_arrow::array::builder::ShareStrategy;
use polars_arrow::bitmap::{Bitmap, BitmapBuilder};
use polars_core::frame::DataFrame;
use polars_core::frame::builder::DataFrameBuilder;
use polars_core::prelude::{Column, IDX_DTYPE, IdxCa, IntoColumn, PlHashMap};
use polars_core::series::Series;
use polars_core::series::builder::SeriesBuilder;
use polars_core::utils::accumulate_dataframes_vertical_unchecked;
use polars_ooc::{CompressedFrame, SharedTables};
use polars_utils::IdxSize;
use polars_utils::pl_str::PlSmallStr;

use crate::hash_shuffle::split::SplitRows;
use crate::morsel::MorselSeq;

/// The partitions of most nodes buffer about this much together before they compress their rows.
pub const DEFAULT_BUFFER_BYTES: usize = 16 << 20;

const MIN_PARTITIONS: usize = 64;
const PARTITIONS_PER_PIPELINE: usize = 64;
const MAX_PARTITIONS: usize = 512;

/// The number of partitions for nodes that work on one partition per pipeline at a time.
pub fn default_num_partitions(num_pipelines: usize) -> usize {
    (PARTITIONS_PER_PIPELINE * num_pipelines).clamp(MIN_PARTITIONS, MAX_PARTITIONS)
}

/// The rows that are moved to the partitions at once.
const BLOCK_BYTES: usize = 1 << 20;
const MIN_BLOCK_ROWS: usize = 4096;

/// The results are put back in the order of the rows for about this many rows at a time.
const ROWS_PER_RANGE: usize = 1 << 18;

/// Rows of one partition from several morsels.
struct Frame {
    rows: FrameRows,
    /// The size before compression.
    bytes: usize,
    /// The morsels that the rows come from, with the number of rows from each.
    morsels: Vec<(MorselSeq, usize)>,
}

enum FrameRows {
    /// The rows are being compressed.
    Pending,
    Plain(DataFrame),
    Compressed(CompressedFrame),
}

/// The rows of one partition.
#[derive(Default)]
pub struct Partition {
    builder: Option<DataFrameBuilder>,
    /// The estimated size of the rows in `builder`.
    builder_bytes: usize,
    /// The morsels of the rows in `builder`.
    morsels: Vec<(MorselSeq, usize)>,
    /// In the order in which their rows arrived.
    frames: Vec<Frame>,
}

impl Partition {
    /// Moves the buffered rows to a new frame.
    fn freeze(&mut self) -> Option<DataFrame> {
        let builder = self.builder.as_mut().filter(|b| !b.is_empty())?;
        let df = builder.freeze_reset();
        self.frames.push(Frame {
            rows: FrameRows::Pending,
            bytes: std::mem::take(&mut self.builder_bytes),
            morsels: std::mem::take(&mut self.morsels),
        });
        Some(df)
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    pub fn height(&self) -> usize {
        let frames = self.frames.iter().flat_map(|frame| &frame.morsels);
        frames.map(|(_, height)| height).sum()
    }

    /// The size of the rows when they are not compressed.
    pub fn bytes(&self) -> usize {
        self.frames.iter().map(|frame| frame.bytes).sum()
    }

    /// All rows in the order of the input.
    pub fn into_df(mut self) -> DataFrame {
        if let [frame] = self.frames.as_mut_slice()
            && frame.morsels.is_sorted_by_key(|(seq, _)| *seq)
        {
            return match std::mem::replace(&mut frame.rows, FrameRows::Pending) {
                FrameRows::Plain(df) => df,
                FrameRows::Compressed(df) => df.decompress(),
                FrameRows::Pending => unreachable!(),
            };
        }
        let rows = self.into_ordered();
        rows.take(0..rows.height())
    }

    /// To read the rows in the order of the input.
    pub fn into_ordered(self) -> OrderedRows {
        let mut parts = Vec::new();
        let mut frames = Vec::with_capacity(self.frames.len());
        for (i, frame) in self.frames.into_iter().enumerate() {
            let mut offset = 0;
            for (seq, height) in frame.morsels {
                parts.push((seq, i, offset, height));
                offset += height;
            }
            frames.push(OrderedFrame {
                rows: Mutex::new(Some(Arc::new(frame.rows))),
                num_left: AtomicUsize::new(offset),
            });
        }
        // Parts of the same morsel sequence number are in the order in which they arrived.
        parts.sort_unstable();
        let mut start = 0;
        let parts = parts.into_iter().map(|(_, frame, offset, height)| {
            start += height;
            Part {
                frame,
                offset,
                rows: start - height..start,
            }
        });
        OrderedRows {
            parts: parts.collect(),
            frames,
        }
    }
}

struct OrderedFrame {
    /// `None` once all rows were taken.
    rows: Mutex<Option<Arc<FrameRows>>>,
    /// The number of rows that were not taken yet.
    num_left: AtomicUsize,
}

/// Rows that follow each other in the input and in a frame.
struct Part {
    frame: usize,
    /// The first of the rows in the frame.
    offset: usize,
    /// The rows in the partition.
    rows: Range<usize>,
}

/// The rows of one partition in the order of the input.
pub struct OrderedRows {
    parts: Vec<Part>,
    frames: Vec<OrderedFrame>,
}

impl OrderedRows {
    pub fn height(&self) -> usize {
        self.parts.last().map_or(0, |part| part.rows.end)
    }

    /// Takes some rows out, and frees the memory of frames that have no others.
    pub fn take(&self, rows: Range<usize>) -> DataFrame {
        let first = self
            .parts
            .partition_point(|part| part.rows.end <= rows.start);
        let end = self
            .parts
            .partition_point(|part| part.rows.start < rows.end);
        // The frame, the first row in it, and the number of rows.
        let parts: Vec<_> = self.parts[first..end]
            .iter()
            .map(|part| {
                let start = part.rows.start.max(rows.start);
                let end = part.rows.end.min(rows.end);
                (
                    part.frame,
                    part.offset + start - part.rows.start,
                    end - start,
                )
            })
            .collect();
        // The last of these parts that comes from each frame.
        let mut last_parts = PlHashMap::default();
        for (part, (frame, _, _)) in parts.iter().enumerate() {
            last_parts.insert(*frame, part);
        }
        let frames: PlHashMap<_, _> = last_parts
            .keys()
            .map(|i| {
                let frame = self.frames[*i].rows.lock().clone();
                (*i, frame.expect("rows are only taken once"))
            })
            .collect();
        let num_columns = match &*frames[&parts[0].0] {
            FrameRows::Plain(df) => df.width(),
            FrameRows::Compressed(df) => df.width(),
            FrameRows::Pending => unreachable!(),
        };
        // One column after the other, so that the parts are still in the cache when they are
        // copied. The frames arrived in about the order of their parts, so only a few are
        // decompressed at a time.
        let columns = (0..num_columns)
            .map(|column| {
                let mut decompressed: PlHashMap<usize, Series> = PlHashMap::default();
                let mut builder: Option<SeriesBuilder> = None;
                let mut name = PlSmallStr::EMPTY;
                for (part, (frame, offset, height)) in parts.iter().enumerate() {
                    let series =
                        decompressed
                            .entry(*frame)
                            .or_insert_with(|| match &*frames[frame] {
                                FrameRows::Plain(df) => {
                                    df.columns()[column].as_materialized_series().clone()
                                },
                                FrameRows::Compressed(df) => {
                                    df.decompress_column_at(column).take_materialized_series()
                                },
                                FrameRows::Pending => unreachable!(),
                            });
                    let builder = builder.get_or_insert_with(|| {
                        name = series.name().clone();
                        let mut builder = SeriesBuilder::new(series.dtype().clone());
                        builder.reserve(rows.len());
                        builder
                    });
                    builder.subslice_extend(series, *offset, *height, ShareStrategy::Always);
                    if last_parts[frame] == part {
                        decompressed.remove(frame);
                    }
                }
                let builder = builder.expect("there are rows to take");
                builder.freeze(name).into()
            })
            .collect();
        for (frame, _, height) in &parts {
            let frame = &self.frames[*frame];
            if frame.num_left.fetch_sub(*height, Ordering::Relaxed) == *height {
                *frame.rows.lock() = None;
            }
        }
        // SAFETY: the columns have all rows, and their names are those of the input.
        unsafe { DataFrame::new_unchecked(rows.len(), columns) }
    }
}

/// Rows in partitions, added by several threads.
pub struct PartitionedRows {
    partitions: Vec<Mutex<Partition>>,
    /// The size of the frames before they are compressed.
    frame_bytes: usize,
    tables: SharedTables,
    /// For the columns that are not divided.
    kept_tables: SharedTables,
}

impl PartitionedRows {
    /// The partitions buffer about `buffer_bytes` together before they compress their rows.
    pub fn new(num_partitions: usize, buffer_bytes: usize) -> Self {
        Self {
            partitions: (0..num_partitions).map(|_| Mutex::default()).collect(),
            frame_bytes: buffer_bytes / num_partitions,
            tables: SharedTables::default(),
            kept_tables: SharedTables::default(),
        }
    }

    pub fn num_partitions(&self) -> usize {
        self.partitions.len()
    }

    /// Adds the rows of a morsel to their partitions. Morsels with the same sequence number have to
    /// be added in their order. The columns of `df` have one chunk.
    pub fn insert(&self, seq: MorselSeq, df: &DataFrame, split: &SplitRows) {
        let num_partitions = self.partitions.len();
        let row_bytes = df.estimated_size(false) as f64 / df.height() as f64;
        // The partitions take the rows of one block after the other, which stays in the cache.
        let block_rows = ((BLOCK_BYTES as f64 / row_bytes.max(1.0)) as usize).max(MIN_BLOCK_ROWS);
        // With room for the last of these blocks.
        let frame_rows = (self.frame_bytes as f64 / row_bytes.max(1.0)) as usize * 9 / 8;
        let mut done = vec![0; num_partitions];
        // Threads that work at the same time start at different partitions, to not wait for locks.
        let first = seq.to_u64() as usize;
        for end in (0..df.height())
            .step_by(block_rows)
            .map(|start| start + block_rows)
        {
            for p in (0..num_partitions).map(|p| (first + p) % num_partitions) {
                let rows = &split.partition(p)[done[p]..];
                let rows = &rows[..rows.partition_point(|row| (*row as usize) < end)];
                if rows.is_empty() {
                    continue;
                }
                done[p] += rows.len();
                let (frame, df) = {
                    let mut partition = self.partitions[p].lock();
                    let builder = partition
                        .builder
                        .get_or_insert_with(|| DataFrameBuilder::new(df.schema().clone()));
                    if builder.is_empty() {
                        builder.reserve(frame_rows);
                    }
                    // SAFETY: the rows were split from `df`.
                    unsafe { builder.gather_extend(df, rows, ShareStrategy::Never) };
                    match partition.morsels.last_mut() {
                        Some((last, height)) if *last == seq => *height += rows.len(),
                        _ => partition.morsels.push((seq, rows.len())),
                    }
                    partition.builder_bytes += (rows.len() as f64 * row_bytes) as usize;
                    if partition.builder_bytes < self.frame_bytes {
                        continue;
                    }
                    let df = partition.freeze().unwrap();
                    (partition.frames.len() - 1, df)
                };
                let rows = CompressedFrame::new_similar(&df, &self.tables);
                let rows = FrameRows::Compressed(rows);
                self.partitions[p].lock().frames[frame].rows = rows;
            }
        }
    }

    /// What is needed to put the results for the rows of this morsel back in their order, after
    /// the columns in `kept`.
    pub fn split_morsel(
        &self,
        height: usize,
        split: &SplitRows,
        kept: Option<&DataFrame>,
    ) -> SplitMorsel {
        let kept = kept.map(|kept| CompressedFrame::new_similar(kept, &self.kept_tables));
        SplitMorsel::new(height, split, self.num_partitions(), kept)
    }

    /// The partitions in the order of their numbers. Some may be empty.
    pub fn into_partitions(self) -> Vec<Partition> {
        self.partitions
            .into_iter()
            .map(|partition| {
                let mut partition = partition.into_inner();
                if let Some(df) = partition.freeze() {
                    partition.frames.last_mut().unwrap().rows = FrameRows::Plain(df);
                }
                partition.builder = None;
                partition
            })
            .collect()
    }
}

/// What is needed to put the results for the rows of a morsel back in their order.
pub struct SplitMorsel {
    height: usize,
    /// The partition of each row.
    partitions: CompressedFrame,
    /// The number of rows in each partition.
    counts: Vec<IdxSize>,
    /// Other columns of the morsel, for the output.
    kept: Option<CompressedFrame>,
}

impl SplitMorsel {
    fn new(
        height: usize,
        split: &SplitRows,
        num_partitions: usize,
        kept: Option<CompressedFrame>,
    ) -> Self {
        let mut partition_of_row = vec![0 as IdxSize; height];
        let mut counts = Vec::with_capacity(num_partitions);
        for p in 0..num_partitions {
            let rows = split.partition(p);
            counts.push(rows.len() as IdxSize);
            for row in rows {
                partition_of_row[*row as usize] = p as IdxSize;
            }
        }
        let partitions = IdxCa::from_vec(PlSmallStr::EMPTY, partition_of_row).into_column();
        Self {
            height,
            partitions: CompressedFrame::new(&partitions.into_frame()),
            counts,
            kept,
        }
    }

    /// Calls `f` with the partition of each row.
    fn for_each_partition(&self, mut f: impl FnMut(IdxSize)) {
        let partitions = self.partitions.decompress_column_at(0);
        debug_assert_eq!(partitions.dtype(), &IDX_DTYPE);
        for partitions in partitions.idx().unwrap().downcast_iter() {
            partitions.values().iter().for_each(|p| f(*p));
        }
    }
}

/// The results for the rows of one partition in one range.
struct Results {
    /// The rows that have a result. If `None`, all do.
    kept: Option<Bitmap>,
    /// `None` if no row is kept.
    rows: Option<CompressedFrame>,
}

/// Consecutive morsels whose results are read together.
struct RowRange {
    morsels: Vec<SplitMorsel>,
    /// The results of each partition, if it has rows in this range.
    results: Vec<Mutex<Option<Results>>>,
}

/// Collects the results of the partitions, and puts them back in the order of the rows.
pub struct ResultsInOrder {
    ranges: Vec<Mutex<Option<RowRange>>>,
    /// For every range the number of rows in each partition.
    counts: Vec<Vec<usize>>,
    tables: SharedTables,
}

impl ResultsInOrder {
    /// `morsels` are all morsels in the order of the input.
    pub fn new(morsels: Vec<SplitMorsel>, num_partitions: usize) -> Self {
        let mut ranges = Vec::new();
        let mut counts = Vec::new();
        let mut morsels = morsels.into_iter().peekable();
        while morsels.peek().is_some() {
            let mut range = Vec::new();
            let mut height = 0;
            let mut range_counts = vec![0; num_partitions];
            while let Some(morsel) =
                morsels.next_if(|m| height == 0 || height + m.height <= ROWS_PER_RANGE)
            {
                height += morsel.height;
                for (count, more) in range_counts.iter_mut().zip(&morsel.counts) {
                    *count += *more as usize;
                }
                range.push(morsel);
            }
            counts.push(range_counts);
            ranges.push(Mutex::new(Some(RowRange {
                morsels: range,
                results: (0..num_partitions).map(|_| Mutex::new(None)).collect(),
            })));
        }
        Self {
            ranges,
            counts,
            tables: SharedTables::default(),
        }
    }

    pub fn num_ranges(&self) -> usize {
        self.ranges.len()
    }

    /// The number of rows in one range.
    pub fn num_rows(&self, range: usize) -> usize {
        self.counts[range].iter().sum()
    }

    /// Adds the results for the rows of partition `p`, in the order of the input. Without `kept`,
    /// there is one for each row, otherwise one for each of the rows that are set there.
    pub fn insert(&self, p: usize, results: &DataFrame, kept: Option<&Bitmap>) {
        let mut start = 0;
        let mut first_row = 0;
        for (range, counts) in self.ranges.iter().zip(&self.counts) {
            let num_rows = counts[p];
            if num_rows == 0 {
                continue;
            }
            let kept = kept.map(|kept| kept.clone().sliced(first_row, num_rows));
            first_row += num_rows;
            let count = kept.as_ref().map_or(num_rows, Bitmap::set_bits);
            let rows = (count > 0).then(|| {
                let results = results.slice(start..start + count);
                CompressedFrame::new_similar(&results, &self.tables)
            });
            start += count;
            *range.lock().as_ref().unwrap().results[p].lock() = Some(Results { kept, rows });
        }
        debug_assert_eq!(start, results.height());
    }

    /// Takes the results for the rows of one range out, in the order of the input, with the kept
    /// columns before them. One frame per morsel, of which some may be empty if not all rows are
    /// kept.
    pub fn take(&self, range: usize) -> Vec<DataFrame> {
        let RowRange { morsels, results } = self.ranges[range].lock().take().unwrap();
        let results: Vec<_> = results.into_iter().map(|r| r.into_inner()).collect();
        if results.iter().flatten().all(|r| r.kept.is_none()) {
            return self.take_all(range, morsels, results);
        }

        // The next row and the next result of each partition.
        let mut next = Vec::with_capacity(results.len());
        let mut kept = BitmapBuilder::with_capacity(self.num_rows(range));
        let mut start = 0;
        let mut frames = Vec::new();
        for results in results {
            next.push((kept.len(), start as IdxSize));
            if let Some(results) = results {
                let results_kept = results.kept.expect("all partitions have kept rows");
                start += results_kept.set_bits();
                kept.extend_from_bitmap(&results_kept);
                frames.extend(results.rows);
            }
        }
        let kept = kept.freeze();
        if frames.is_empty() {
            return Vec::new();
        }
        let frames = frames.into_iter().map(|rows| rows.decompress());
        let mut results = accumulate_dataframes_vertical_unchecked(frames);
        results.rechunk_mut();
        let mut rows = Vec::with_capacity(results.height());
        for morsel in morsels {
            debug_assert!(morsel.kept.is_none());
            morsel.for_each_partition(|p| {
                let (row, result) = &mut next[p as usize];
                // SAFETY: a partition has as many rows as the morsels say.
                if unsafe { kept.get_bit_unchecked(*row) } {
                    rows.push(*result);
                    *result += 1;
                }
                *row += 1;
            });
        }
        // SAFETY: there is one result per kept row.
        vec![unsafe { results.take_slice_unchecked(&rows) }]
    }

    fn take_all(
        &self,
        range: usize,
        morsels: Vec<SplitMorsel>,
        results: Vec<Option<Results>>,
    ) -> Vec<DataFrame> {
        let mut next = Vec::with_capacity(results.len());
        let mut start = 0;
        for count in &self.counts[range] {
            next.push(start as IdxSize);
            start += count;
        }
        let results = results.into_iter().flatten();
        let results = results.map(|r| r.rows.expect("all rows are kept").decompress());
        let mut results = accumulate_dataframes_vertical_unchecked(results);
        results.rechunk_mut();
        morsels
            .into_iter()
            .map(|morsel| {
                let mut rows = Vec::with_capacity(morsel.height);
                morsel.for_each_partition(|p| {
                    let next = &mut next[p as usize];
                    rows.push(*next);
                    *next += 1;
                });
                let columns: Vec<Column> = results
                    .columns()
                    .iter()
                    // SAFETY: the results have as many rows as the counts of the partitions say.
                    .map(|c| unsafe { c.take_slice_unchecked(&rows) })
                    .collect();
                match morsel.kept {
                    Some(kept) => {
                        let mut df = kept.decompress();
                        // SAFETY: the results have the height of the morsel and new names.
                        unsafe { df.hstack_mut_unchecked(&columns) };
                        df
                    },
                    // SAFETY: the columns have the height of the morsel and unique names.
                    None => unsafe { DataFrame::new_unchecked(morsel.height, columns) },
                }
            })
            .collect()
    }
}
