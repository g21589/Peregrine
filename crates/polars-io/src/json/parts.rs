//! Reads an array of JSON objects one part after another.

use std::io::{Read, Seek};
use std::num::NonZeroUsize;
use std::sync::Arc;

use polars_arrow::array::StructArray;
use polars_core::error::to_compute_err;
use polars_core::prelude::*;
use polars_core::runtime::RAYON;
use rayon::prelude::*;
use simd_json::BorrowedValue;

use super::{JsonReader, infer};
use crate::mmap::MmapBytesReader;
use crate::utils::compression::SupportedCompression;
use crate::utils::overwrite_schema;

/// The number of bytes that a thread parses at once. The values take up several times as much
/// before they are in columns.
const PART_BYTES: usize = 512 * 1024;

/// How many bytes are read at once.
const READ_BYTES: usize = 256 * 1024;

const BYTE_ORDER_MARK: &[u8] = &[0xEF, 0xBB, 0xBF];

/// Divides the text of an array between its elements.
struct Splitter<R> {
    reader: R,
    /// Text that has been read, but not returned.
    text: Vec<u8>,
    /// The number of bytes of the text that have been looked at.
    pos: usize,
    /// How many arrays and objects the position is in, apart from the array itself.
    depth: usize,
    in_string: bool,
    is_escaped: bool,
    has_ended: bool,
}

impl<R: Read> Splitter<R> {
    /// Returns `None` if there is no array at the start.
    fn new(reader: R) -> PolarsResult<Option<Self>> {
        let mut this = Self {
            reader,
            text: Vec::new(),
            pos: 0,
            depth: 0,
            in_string: false,
            is_escaped: false,
            has_ended: false,
        };
        this.read_more()?;
        if SupportedCompression::check(&this.text).is_some() {
            return Ok(None);
        }
        if this.text.starts_with(BYTE_ORDER_MARK) {
            this.pos = BYTE_ORDER_MARK.len();
        }
        while this.text.get(this.pos).is_some_and(is_whitespace) {
            this.pos += 1;
        }
        if this.text.get(this.pos) != Some(&b'[') {
            return Ok(None);
        }
        this.pos += 1;
        this.text.drain(..this.pos);
        this.pos = 0;
        Ok(Some(this))
    }

    /// Returns whether there was more.
    fn read_more(&mut self) -> PolarsResult<bool> {
        self.text.reserve(READ_BYTES);
        let mut part = (&mut self.reader).take(READ_BYTES as u64);
        Ok(part.read_to_end(&mut self.text)? > 0)
    }

    /// Returns some elements as an array of their own, at least `min_elements` ones unless there
    /// are fewer. Returns `None` at the end, and an error if this is not a valid array. That it
    /// returns none does not mean that the elements are valid.
    fn next(&mut self, min_elements: usize) -> PolarsResult<Option<Vec<u8>>> {
        if self.has_ended {
            return Ok(None);
        }
        let mut num_elements = 0;
        let end = 'found: loop {
            while let Some(byte) = self.text.get(self.pos) {
                self.pos += 1;
                if self.in_string {
                    match byte {
                        _ if self.is_escaped => self.is_escaped = false,
                        b'\\' => self.is_escaped = true,
                        b'"' => self.in_string = false,
                        _ => {},
                    }
                    continue;
                }
                match byte {
                    b'"' => self.in_string = true,
                    b'[' | b'{' => self.depth += 1,
                    b']' if self.depth == 0 => {
                        self.has_ended = true;
                        break 'found self.pos - 1;
                    },
                    b']' | b'}' => {
                        let depth = self.depth.checked_sub(1);
                        self.depth =
                            depth.ok_or_else(|| polars_err!(ComputeError: "invalid JSON"))?;
                    },
                    b',' if self.depth == 0 => {
                        num_elements += 1;
                        if self.pos >= PART_BYTES && num_elements >= min_elements {
                            break 'found self.pos - 1;
                        }
                    },
                    _ => {},
                }
            }
            polars_ensure!(self.read_more()?, ComputeError: "invalid JSON");
        };
        let mut part = Vec::with_capacity(end + 2);
        part.push(b'[');
        part.extend_from_slice(&self.text[..end]);
        part.push(b']');
        self.text.drain(..self.pos);
        self.pos = 0;
        if self.has_ended {
            loop {
                let is_empty = self.text.iter().all(is_whitespace);
                polars_ensure!(is_empty, ComputeError: "invalid JSON");
                self.text.clear();
                if !self.read_more()? {
                    break;
                }
            }
        }
        Ok(Some(part))
    }
}

fn is_whitespace(byte: &u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | b'\r')
}

/// How the parts become columns.
struct Columns {
    schema: Schema,
    dtype: ArrowDataType,
    allow_extra_fields_in_struct: bool,
}

impl Columns {
    fn read(&self, mut text: Vec<u8>) -> PolarsResult<DataFrame> {
        let value = simd_json::to_borrowed_value(&mut text).map_err(to_compute_err)?;
        self.deserialize(&value)
    }

    fn deserialize(&self, value: &BorrowedValue) -> PolarsResult<DataFrame> {
        let array = polars_json::json::deserialize(
            value,
            self.dtype.clone(),
            self.allow_extra_fields_in_struct,
        )?;
        let array = array.as_any().downcast_ref::<StructArray>();
        DataFrame::try_from(array.unwrap().clone())
    }
}

impl<R: MmapBytesReader> JsonReader<'_, R> {
    /// Reads an array of objects part by part, which takes less memory than
    /// [`finish`](crate::SerReader::finish). Calls `push` with the rows of each part, in order.
    ///
    /// Returns the schema, or `None` if [`finish`](crate::SerReader::finish) has to read the file.
    /// This is so for everything that is not an array of objects, and for all errors: these
    /// depend on what comes first.
    pub fn read_parts(
        &mut self,
        push: impl FnMut(DataFrame) -> PolarsResult<()> + Send,
    ) -> PolarsResult<Option<Schema>> {
        let (schema, overwrite) = (self.schema.clone(), self.schema_overwrite);
        let infer_len = self.infer_schema_len;
        if let Some(bytes) = self.reader.to_bytes() {
            return Ok(read_parts(bytes, schema, overwrite, infer_len, push).unwrap_or(None));
        }
        self.reader.rewind()?;
        let read = read_parts(&mut self.reader, schema, overwrite, infer_len, push);
        self.reader.rewind()?;
        Ok(read.unwrap_or(None))
    }
}

fn read_parts(
    reader: impl Read + Send,
    schema: Option<SchemaRef>,
    schema_overwrite: Option<&Schema>,
    infer_schema_len: Option<NonZeroUsize>,
    mut push: impl FnMut(DataFrame) -> PolarsResult<()> + Send,
) -> PolarsResult<Option<Schema>> {
    let min_elements = match (&schema, infer_schema_len) {
        (Some(_), _) => 1,
        (None, Some(len)) => len.get(),
        // All values are needed first.
        (None, None) => return Ok(None),
    };
    let Some(mut splitter) = Splitter::new(reader)? else {
        return Ok(None);
    };
    let Some(mut text) = splitter.next(min_elements)? else {
        return Ok(None);
    };
    let value = simd_json::to_borrowed_value(&mut text).map_err(to_compute_err)?;
    let BorrowedValue::Array(values) = &value else {
        return Ok(None);
    };
    if values.is_empty() {
        return Ok(None);
    }
    let allow_extra_fields_in_struct = schema.is_some();
    let mut schema = match schema {
        Some(schema) => Arc::unwrap_or_clone(schema),
        None => {
            let len = NonZeroUsize::new(min_elements).unwrap();
            let DataType::Struct(fields) = infer::json_values_to_supertype(values, len)? else {
                return Ok(None);
            };
            Schema::from_iter(fields)
        },
    };
    if let Some(overwrite) = schema_overwrite {
        overwrite_schema(&mut schema, overwrite)?;
    }
    // The others are cast after they have been read.
    let needs_cast = |schema: &Schema| {
        let mut dtypes = schema.iter_values();
        dtypes.any(|dtype| dtype.json_decode_dtype() != *dtype)
    };
    if schema.is_empty() || needs_cast(&schema) {
        return Ok(None);
    }
    let dtype = DataType::Struct(schema.iter_fields().collect());
    let columns = Columns {
        dtype: dtype.to_arrow(CompatLevel::newest()).to_large_list(true),
        schema,
        allow_extra_fields_in_struct,
    };
    push(columns.deserialize(&value)?)?;
    drop(value);
    drop(text);

    let num_parts = RAYON.current_num_threads();
    let mut read_text = move || -> PolarsResult<Vec<Vec<u8>>> {
        let mut parts = Vec::with_capacity(num_parts);
        while parts.len() < num_parts
            && let Some(part) = splitter.next(1)?
        {
            parts.push(part);
        }
        Ok(parts)
    };
    let mut texts = read_text()?;
    while !texts.is_empty() {
        let read = || -> PolarsResult<()> {
            let parts = std::mem::take(&mut texts).into_par_iter();
            let parts: Vec<_> = parts
                .map(|text| columns.read(text))
                .collect::<PolarsResult<_>>()?;
            parts.into_iter().try_for_each(&mut push)
        };
        let (more, read) = RAYON.join(&mut read_text, read);
        read?;
        texts = more?;
    }
    Ok(Some(columns.schema))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::SerReader;

    fn read(text: &str, infer_schema_len: Option<usize>) -> Option<DataFrame> {
        let infer_schema_len = infer_schema_len.and_then(NonZeroUsize::new);
        let mut reader =
            JsonReader::new(Cursor::new(text.as_bytes())).infer_schema_len(infer_schema_len);
        let mut out: Option<DataFrame> = None;
        let schema = reader
            .read_parts(|df| {
                match &mut out {
                    Some(out) => out.vstack_mut(&df).map(|_| ())?,
                    None => out = Some(df),
                }
                Ok(())
            })
            .unwrap()?;
        let out = out.unwrap();
        assert_eq!(**out.schema(), schema);
        let expected = reader.finish().unwrap();
        assert!(out.equals_missing(&expected));
        Some(out)
    }

    #[test]
    fn test_parts() {
        let row = |i: usize| match i % 5 {
            0 => format!(r#"{{"a": {i}, "b": "x], [\\\"{i}, {{", "c": [1, {i}]}}"#),
            1 => format!("\n {{\"b\": null, \"a\": {i}}}"),
            2 => format!(r#"{{"a": {i}.0, "d": {{"e": "\\", "f": [[], [{i}]]}}}}"#),
            3 => r#"{"a": null, "c": [], "b": "\u00e9\"é"}  "#.to_string(),
            _ => "{}".to_string(),
        };
        let mut num_rows = 5;
        while num_rows < 200_000 {
            let rows: Vec<String> = (0..num_rows).map(row).collect();
            let text = format!("\u{feff} [{}] \n", rows.join(","));
            let df = read(&text, Some(100)).unwrap();
            assert_eq!(df.shape(), (num_rows, 4));
            num_rows *= 13;
        }
    }

    #[test]
    fn test_falls_back() {
        for text in [
            "",
            " ",
            "[]",
            "{}",
            "[{}]",
            r#"{"a": 1}"#,
            r#"[{"a": 1}"#,
            r#"[{"a": 1}] 2"#,
            r#"[{"a": 1},]"#,
            r#"[{"a": 1}, {"a": "1}]"#,
            r#"[{"a": 1]]"#,
            r#"[{"a": 1}}]"#,
            "[1, 2]",
        ] {
            assert!(read(text, Some(100)).is_none(), "{text}");
        }
        assert!(read(r#"[{"a": 1}]"#, None).is_none());
        assert!(read(r#"[{"a": 1}]"#, Some(1)).is_some());
        // An error in a later part.
        let rows = vec![r#"{"a": 1}"#; 200_000].join(",");
        assert!(read(&format!("[{rows}]"), Some(1)).is_some());
        assert!(read(&format!(r#"[{rows}, {{"a": 1]"#), Some(1)).is_none());
        assert!(read(&format!(r#"[{rows}, {{"b": 1}}]"#), Some(1)).is_none());
    }
}
