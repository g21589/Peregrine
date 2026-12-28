use std::io::{Read, Seek};
use std::sync::Arc;

use polars_arrow::datatypes::Metadata;
use polars_arrow::io::ipc::read::{StreamReader, StreamState, read_stream_metadata};
use polars_arrow::io::ipc::write::WriteOptions;
use polars_error::{PolarsResult, polars_err, to_compute_err};
use polars_utils::format_pl_smallstr;
use polars_utils::pl_serialize::deserialize_map_bytes;
use polars_utils::pl_str::PlSmallStr;
use serde::de::Error;
use serde::*;

use crate::chunked_array::flags::StatisticsFlags;
use crate::config;
use crate::frame::chunk_df_for_writing;
use crate::prelude::{CompatLevel, DataFrame, SchemaExt};
use crate::schema::Schema;
use crate::utils::accumulate_dataframes_vertical_unchecked;

const FLAGS_KEY: PlSmallStr = PlSmallStr::from_static("_PL_FLAGS");

/// The rows of a record batch, see [`chunk_df_for_writing`].
pub const SERIALIZED_BATCH_ROWS: usize = 512 * 512;

impl DataFrame {
    pub fn serialize_into_json(&self, writer: &mut dyn std::io::Write) -> PolarsResult<()> {
        serde_json::to_writer(writer, self).map_err(to_compute_err)
    }

    pub fn deserialize_from_json(json: &[u8]) -> PolarsResult<Self> {
        serde_json::from_slice(json).map_err(to_compute_err)
    }

    pub fn serialize_into_writer(&mut self, writer: &mut dyn std::io::Write) -> PolarsResult<()> {
        let schema = self.schema().clone();
        let flags: Vec<_> = self.columns().iter().map(|c| c.get_flags()).collect();
        let df = chunk_df_for_writing(self, SERIALIZED_BATCH_ROWS)?.into_owned();
        Self::serialize_blocks(&schema, &flags, std::iter::once(Ok(df)), writer)
    }

    /// Like [`serialize_into_writer`](Self::serialize_into_writer), for a DataFrame that arrives in
    /// blocks of rows. Each of their chunks becomes a record batch.
    pub fn serialize_blocks(
        schema: &Schema,
        flags: &[StatisticsFlags],
        blocks: impl Iterator<Item = PolarsResult<DataFrame>>,
        writer: &mut dyn std::io::Write,
    ) -> PolarsResult<()> {
        if schema.iter_values().any(|x| x.is_object()) {
            return Err(polars_err!(
                ComputeError:
                "serializing data of type Object is not supported",
            ));
        }

        let mut ipc_writer = polars_arrow::io::ipc::write::StreamWriter::new(
            writer,
            WriteOptions { compression: None },
        );

        ipc_writer.set_custom_schema_metadata(Arc::new(Metadata::from_iter(
            schema.iter_names().zip(flags).map(|(name, flags)| {
                (
                    format_pl_smallstr!("{}{}", FLAGS_KEY, name),
                    PlSmallStr::from(flags.bits().to_string()),
                )
            }),
        )));

        ipc_writer.set_custom_schema_metadata(Arc::new(Metadata::from([(
            FLAGS_KEY,
            serde_json::to_string(&flags.iter().map(|f| f.bits()).collect::<Vec<u32>>())
                .map_err(to_compute_err)?
                .into(),
        )])));

        ipc_writer.start(&schema.to_arrow(CompatLevel::newest()), None)?;

        for df in blocks {
            for batch in df?.try_iter_chunks(CompatLevel::newest(), true) {
                ipc_writer.write(&batch?, None)?;
            }
        }

        ipc_writer.finish()?;

        Ok(())
    }

    pub fn deserialize_from_reader<T: Read + Seek>(reader: &mut T) -> PolarsResult<Self> {
        let mut dfs = Vec::new();
        let (schema, flags) = Self::deserialize_batches(reader, |_| {}, |df| dfs.push(df))?;
        if dfs.is_empty() {
            return Ok(DataFrame::empty_with_schema(&schema));
        }

        let mut df = accumulate_dataframes_vertical_unchecked(dfs);
        if let Some(flags) = flags {
            for (c, flags) in unsafe { df.columns_mut_retain_schema() }
                .iter_mut()
                .zip(flags)
            {
                if let Some(flags) = flags {
                    c.set_flags(flags);
                }
            }
        }
        Ok(df)
    }

    /// Calls `start` with the schema, and then `push` with one record batch after another. Returns
    /// the schema and the flags of the columns.
    #[allow(clippy::type_complexity)]
    pub fn deserialize_batches<T: Read + Seek>(
        reader: &mut T,
        start: impl FnOnce(&Schema),
        mut push: impl FnMut(DataFrame),
    ) -> PolarsResult<(Schema, Option<Vec<Option<StatisticsFlags>>>)> {
        let mut md = read_stream_metadata(reader)?;
        let pl_schema = Schema::from_arrow_schema(&md.schema);

        let custom_metadata = md.custom_schema_metadata.take();

        start(&pl_schema);
        for batch in StreamReader::new(reader, md, None) {
            match batch? {
                StreamState::Some(batch) => push(DataFrame::from(batch)),
                StreamState::Waiting => break,
            }
        }

        // Custom metadata (fallible)
        let flags = (|| {
            let custom_metadata = custom_metadata?;
            let flags = custom_metadata.get(&FLAGS_KEY)?;

            let flags: PolarsResult<Vec<u32>> = serde_json::from_str(flags).map_err(to_compute_err);

            let verbose = config::verbose();

            if let Err(e) = &flags {
                if verbose {
                    eprintln!("DataFrame::read_ipc: Error parsing metadata flags: {e}");
                }
            }

            let flags = flags.ok()?;
            let width = pl_schema.len();

            if flags.len() != width {
                if verbose {
                    eprintln!(
                        "DataFrame::read_ipc: Metadata flags width mismatch: {} != {width}",
                        flags.len(),
                    );
                }

                return None;
            }

            let flags: Vec<_> = (flags.into_iter())
                .map(StatisticsFlags::from_bits)
                .collect();
            if verbose {
                eprintln!(
                    "DataFrame::read_ipc: Loaded metadata for {} / {width} columns",
                    flags.iter().flatten().count(),
                );
            }

            Some(flags)
        })();

        Ok((pl_schema, flags))
    }
}

impl Serialize for DataFrame {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        use serde::ser::Error;

        let mut bytes = vec![];
        self.clone()
            .serialize_into_writer(&mut bytes)
            .map_err(S::Error::custom)?;

        serializer.serialize_bytes(bytes.as_slice())
    }
}

impl<'de> Deserialize<'de> for DataFrame {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserialize_map_bytes(deserializer, |b| {
            let v = &mut b.as_ref();
            let mut reader = std::io::Cursor::new(v);
            Self::deserialize_from_reader(&mut reader)
        })?
        .map_err(D::Error::custom)
    }
}

#[cfg(feature = "dsl-schema")]
impl schemars::JsonSchema for DataFrame {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "DataFrame".into()
    }

    fn schema_id() -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Borrowed(concat!(module_path!(), "::", "DataFrame"))
    }

    fn json_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        Vec::<u8>::json_schema(generator)
    }
}
