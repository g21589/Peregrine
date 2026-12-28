use std::io::{Read, Seek};

use polars_arrow::io::avro::{self, read};
use polars_arrow::record_batch::RecordBatch;
use polars_core::error::to_compute_err;
use polars_core::prelude::*;
use polars_core::runtime::RAYON;
use polars_core::utils::accumulate_dataframes_vertical_unchecked;
use rayon::prelude::*;

use crate::prelude::*;
use crate::shared::{ArrowReader, read_frames};

/// Read [Apache Avro] format into a [`DataFrame`]
///
/// [Apache Avro]: https://avro.apache.org
///
/// # Example
/// ```
/// use std::fs::File;
/// use polars_core::prelude::*;
/// use polars_io::avro::AvroReader;
/// use polars_io::SerReader;
///
/// fn example() -> PolarsResult<DataFrame> {
///     let file = File::open("file.avro").expect("file not found");
///
///     AvroReader::new(file)
///             .finish()
/// }
/// ```
#[must_use]
pub struct AvroReader<R> {
    reader: R,
    rechunk: bool,
    n_rows: Option<usize>,
    columns: Option<Vec<String>>,
    projection: Option<Vec<usize>>,
}

impl<R: Read + Seek> AvroReader<R> {
    /// Get schema of the Avro File
    pub fn schema(&mut self) -> PolarsResult<Schema> {
        let schema = self.arrow_schema()?;
        Ok(Schema::from_arrow_schema(&schema))
    }

    /// Get arrow schema of the avro File, this is faster than a polars schema.
    pub fn arrow_schema(&mut self) -> PolarsResult<ArrowSchema> {
        let metadata =
            avro::avro_schema::read::read_metadata(&mut self.reader).map_err(to_compute_err)?;
        let schema = read::infer_schema(&metadata.record)?;
        Ok(schema)
    }

    /// Stop reading when `n` rows are read.
    pub fn with_n_rows(mut self, num_rows: Option<usize>) -> Self {
        self.n_rows = num_rows;
        self
    }

    /// Set the reader's column projection. This counts from 0, meaning that
    /// `vec![0, 4]` would select the 1st and 5th column.
    pub fn with_projection(mut self, projection: Option<Vec<usize>>) -> Self {
        self.projection = projection;
        self
    }

    /// Columns to select/ project
    pub fn with_columns(mut self, columns: Option<Vec<String>>) -> Self {
        self.columns = columns;
        self
    }
}

/// Decodes several blocks at the same time.
struct ParallelReader<R: Read> {
    reader: read::Reader<R>,
    /// The number of rows needed that are not read yet.
    rows_left: usize,
    /// Kept for their memory.
    blocks: Vec<read::Block>,
    decoded: std::vec::IntoIter<PolarsResult<RecordBatch>>,
}

impl<R: Read> ParallelReader<R> {
    /// Small blocks are read until they have this many bytes together.
    const MIN_BYTES: usize = 1 << 20;

    fn new(reader: read::Reader<R>, n_rows: Option<usize>) -> Self {
        Self {
            reader,
            // With a limit of no rows, the first block is read all the same.
            rows_left: n_rows.map_or(usize::MAX, |n| n.max(1)),
            blocks: Vec::new(),
            decoded: Vec::new().into_iter(),
        }
    }

    fn read_blocks(&mut self) {
        let (mut num_blocks, mut num_bytes) = (0, 0);
        let mut error = None;
        while self.rows_left > 0
            && (num_blocks < RAYON.current_num_threads() || num_bytes < Self::MIN_BYTES)
        {
            if num_blocks == self.blocks.len() {
                self.blocks.push(read::Block::default());
            }
            let block = &mut self.blocks[num_blocks];
            match self.reader.read_block(block) {
                Ok(true) => {},
                Ok(false) => self.rows_left = 0,
                // The blocks before this one come first.
                Err(err) => {
                    self.rows_left = 0;
                    error = Some(Err(err));
                },
            }
            if self.rows_left == 0 {
                break;
            }
            num_blocks += 1;
            num_bytes += block.data.len();
            self.rows_left = self.rows_left.saturating_sub(block.number_of_rows);
        }
        let decoder = self.reader.decoder();
        let blocks = &self.blocks[..num_blocks];
        let mut decoded = RAYON.install(|| {
            let decoded = blocks.par_iter().map(|block| decoder.decode(block));
            decoded.collect::<Vec<_>>()
        });
        decoded.extend(error);
        self.decoded = decoded.into_iter();
    }
}

impl<R: Read> ArrowReader for ParallelReader<R> {
    fn next_record_batch(&mut self) -> PolarsResult<Option<RecordBatch>> {
        if self.decoded.len() == 0 {
            self.read_blocks();
        }
        self.decoded.next().transpose()
    }
}

impl<R> SerReader<R> for AvroReader<R>
where
    R: Read + Seek,
{
    fn new(reader: R) -> Self {
        AvroReader {
            reader,
            rechunk: true,
            n_rows: None,
            columns: None,
            projection: None,
        }
    }

    fn set_rechunk(mut self, rechunk: bool) -> Self {
        self.rechunk = rechunk;
        self
    }

    fn finish(self) -> PolarsResult<DataFrame> {
        let rechunk = self.rechunk;
        let mut dfs = Vec::new();
        let schema = self.read_batches(|df| dfs.push(df))?;
        if dfs.is_empty() {
            return Ok(DataFrame::empty_with_schema(&schema));
        }
        let mut df = accumulate_dataframes_vertical_unchecked(dfs);
        if rechunk {
            df.rechunk_mut_par();
        }
        Ok(df)
    }
}

impl<R: Read + Seek> AvroReader<R> {
    /// Calls `push` with one block of the file after another. Returns the schema of the file.
    pub fn read_batches(mut self, push: impl FnMut(DataFrame)) -> PolarsResult<Schema> {
        let metadata = read::read_metadata(&mut self.reader)?;
        let schema = read::infer_schema(&metadata.record)?;

        if let Some(columns) = &self.columns {
            self.projection = Some(columns_to_projection(columns, &schema)?);
        }

        let (projection, projected_schema) = if let Some(projection) = self.projection {
            let mut prj = vec![false; schema.len()];
            for &index in projection.iter() {
                prj[index] = true;
            }
            (Some(prj), apply_projection(&schema, &projection))
        } else {
            (None, schema.clone())
        };

        let avro_reader = avro::read::Reader::new(&mut self.reader, metadata, schema, projection);

        let avro_reader = ParallelReader::new(avro_reader, self.n_rows);
        read_frames(avro_reader, self.n_rows, None, None, push)?;
        Ok(Schema::from_arrow_schema(&projected_schema))
    }
}
