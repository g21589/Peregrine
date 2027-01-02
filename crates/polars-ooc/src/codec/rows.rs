//! Which rows to read from a list of chunks.

use std::ops::Range;

/// When rows are read in no order, their values are not in the cache. These are the rows ahead to
/// load the place of a value, and the value itself.
const PREFETCH_PLACE: usize = 32;
pub const PREFETCH_VALUE: usize = 16;

/// The place of a row in a list of chunks.
#[derive(Clone, Copy, Debug)]
pub struct RowRef {
    pub chunk: u32,
    pub row: u32,
}

/// Rows to read from a list of chunks.
#[derive(Clone, Copy, Debug)]
pub enum Rows<'a> {
    /// Rows in no order.
    Single(&'a [RowRef]),
    /// Numbers of rows in their chunks, of which many that follow each other are in the same chunk.
    /// This is faster, above all if they are close to each other.
    Runs(&'a [u32], &'a [RowRun]),
    /// Rows that follow each other in their chunks, and the number of all rows.
    Ranges(&'a [RowRange], usize),
}

/// Rows that are in the same chunk.
#[derive(Clone, Copy, Debug)]
pub struct RowRun {
    pub chunk: u32,
    /// The number of rows up to the end of this run.
    pub end: u32,
}

/// Rows that follow each other in a chunk.
#[derive(Clone, Copy, Debug)]
pub struct RowRange {
    pub chunk: u32,
    pub start: u32,
    pub end: u32,
}

impl RowRange {
    pub fn rows(&self) -> Range<usize> {
        self.start as usize..self.end as usize
    }
}

/// What can load its values into the cache before they are read.
pub trait Prefetch {
    /// Loads what tells where the value is.
    fn prefetch_place(&self, row: usize);

    /// Loads the value.
    ///
    /// # Safety
    /// The row must be in-bounds.
    unsafe fn prefetch_value(&self, row: usize);
}

impl Rows<'_> {
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        match self {
            Self::Single(rows) => rows.len(),
            Self::Runs(rows, _) => rows.len(),
            Self::Ranges(_, len) => *len,
        }
    }
}

/// Calls `f` with the number of the chunk and the numbers of the rows there, for each run.
#[inline(always)]
pub fn for_each_run(rows: &[u32], runs: &[RowRun], mut f: impl FnMut(usize, &[u32])) {
    let mut start = 0;
    for run in runs {
        f(run.chunk as usize, &rows[start..run.end as usize]);
        start = run.end as usize;
    }
}

/// Calls `f` with the chunk and the number of the row there, for every row. Loads the values of the
/// rows after it into the cache, which are in `values`.
///
/// # Safety
/// The rows must be in-bounds.
#[inline(always)]
pub unsafe fn for_each_single<'a, T, P: Prefetch>(
    chunks: &[&'a T],
    rows: &[RowRef],
    values: impl Fn(&T) -> &P,
    mut f: impl FnMut(&'a T, usize),
) {
    let chunk = |at: &RowRef| unsafe { *chunks.get_unchecked(at.chunk as usize) };
    let prefetch_place = |at: &RowRef| values(chunk(at)).prefetch_place(at.row as usize);
    let prefetch_value = |at: &RowRef| unsafe {
        values(chunk(at)).prefetch_value(at.row as usize);
    };
    rows.iter().take(PREFETCH_PLACE).for_each(prefetch_place);
    rows.iter().take(PREFETCH_VALUE).for_each(prefetch_value);
    for (i, at) in rows.iter().enumerate() {
        if let Some(next) = rows.get(i + PREFETCH_VALUE) {
            prefetch_value(next);
            if let Some(next) = rows.get(i + PREFETCH_PLACE) {
                prefetch_place(next);
            }
        }
        f(chunk(at), at.row as usize);
    }
}

/// The rows of a chunk that each of several new chunks gets, in any order.
#[derive(Clone, Copy)]
pub struct Split<'a> {
    rows: &'a [u32],
    ends: &'a [usize],
}

impl<'a> Split<'a> {
    /// Gets the rows, and where those of each new chunk end. To use it panics if these are out of
    /// bounds.
    pub fn new(rows: &'a [u32], ends: &'a [usize]) -> Self {
        Self { rows, ends }
    }

    /// The number of new chunks.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.ends.len()
    }

    /// The rows of each new chunk.
    pub fn parts(&self) -> impl Iterator<Item = &'a [u32]> {
        let (rows, mut start) = (self.rows, 0);
        self.ends.iter().map(move |end| {
            let part = &rows[start..*end];
            start = *end;
            part
        })
    }
}
