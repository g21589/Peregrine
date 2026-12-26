use std::io::{Error, ErrorKind, Read, Result, Seek, SeekFrom};
use std::ops::Range;

use polars_arrow::datatypes::PhysicalType;
use polars_arrow::io::ipc::format::ipc::planus::ReadAsRoot;
use polars_arrow::io::ipc::format::ipc::{MessageHeaderRef, MessageRef};
use polars_buffer::Buffer;
use polars_core::prelude::{ArrowDataType, ArrowSchema};

/// The bytes of a block of an IPC file, or those parts of it that are needed.
pub(super) struct BlockBytes {
    /// The position in the block and the contents of each part, in this order.
    parts: Vec<(usize, Buffer<u8>)>,
}

impl BlockBytes {
    pub(super) fn whole(bytes: Buffer<u8>) -> Self {
        Self {
            parts: vec![(0, bytes)],
        }
    }

    /// `parts` do not overlap.
    pub(super) fn from_parts(mut parts: Vec<(usize, Buffer<u8>)>) -> Self {
        parts.sort_unstable_by_key(|(start, _)| *start);
        Self { parts }
    }

    pub(super) fn reader(&self) -> BlockBytesReader<'_> {
        BlockBytesReader {
            parts: &self.parts,
            position: 0,
        }
    }
}

/// Reads from the parts of a block as if it was whole. Fails for all that is in no part.
pub(super) struct BlockBytesReader<'a> {
    parts: &'a [(usize, Buffer<u8>)],
    position: usize,
}

impl Read for BlockBytesReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
        let i = (self.parts).partition_point(|(start, _)| *start <= self.position);
        let rest = i.checked_sub(1).and_then(|i| {
            let (start, bytes) = &self.parts[i];
            bytes.get(self.position - start..)
        });
        let rest = match rest {
            Some(rest) if !rest.is_empty() => rest,
            // The end of the block.
            _ if i == self.parts.len() => return Ok(0),
            _ => {
                let msg = "this part of the IPC block was not read";
                return Err(Error::new(ErrorKind::UnexpectedEof, msg));
            },
        };
        let n = rest.len().min(buf.len());
        buf[..n].copy_from_slice(&rest[..n]);
        self.position += n;
        Ok(n)
    }
}

impl Seek for BlockBytesReader<'_> {
    fn seek(&mut self, position: SeekFrom) -> Result<u64> {
        let position = match position {
            SeekFrom::Start(position) => usize::try_from(position).ok(),
            SeekFrom::Current(offset) => isize::try_from(offset)
                .ok()
                .and_then(|offset| self.position.checked_add_signed(offset)),
            SeekFrom::End(_) => None,
        };
        self.position = position.ok_or(ErrorKind::InvalidInput)?;
        Ok(self.position as u64)
    }
}

/// The ranges within a block that hold the columns at the indices `projection`. `metadata` are the
/// first bytes of the block, up to its body.
///
/// Returns `None` if this cannot tell. Reading the whole block then works, or raises an error.
pub(super) fn column_ranges(
    metadata: &[u8],
    schema: &ArrowSchema,
    projection: &[usize],
) -> Option<Vec<Range<usize>>> {
    // The size of the message is after a marker, which old versions left out.
    let message = match metadata.strip_prefix(&[0xff; 4]) {
        Some(rest) => rest.get(4..)?,
        None => metadata.get(4..)?,
    };
    let message = MessageRef::read_as_root(message).ok()?;
    let Some(MessageHeaderRef::RecordBatch(batch)) = message.header().ok()? else {
        return None;
    };
    let buffers = batch.buffers().ok()??;
    let mut buffers = buffers.iter().map(|buffer| {
        let start = metadata
            .len()
            .checked_add(usize::try_from(buffer.offset()).ok()?)?;
        let end = start.checked_add(usize::try_from(buffer.length()).ok()?)?;
        Some(start..end)
    });
    let variadic_counts = batch.variadic_buffer_counts().ok()?;
    let mut variadic_counts = variadic_counts.iter().flat_map(|counts| counts.iter());

    let mut ranges = Vec::with_capacity(projection.len());
    for (i, field) in schema.iter_values().enumerate() {
        let is_needed = projection.contains(&i);
        let mut range: Option<Range<usize>> = None;
        for _ in 0..count_buffers(&field.dtype, &mut variadic_counts)? {
            let buffer = buffers.next()??;
            if is_needed && !buffer.is_empty() {
                range = Some(match range {
                    Some(range) => range.start.min(buffer.start)..range.end.max(buffer.end),
                    None => buffer,
                });
            }
        }
        ranges.extend(range);
    }
    if buffers.next().is_some() {
        return None;
    }

    // Writers put the buffers one after another.
    ranges.sort_unstable_by_key(|range| range.start);
    let overlaps = |pair: &[Range<usize>]| pair[0].end > pair[1].start;
    (!ranges.windows(2).any(overlaps)).then_some(ranges)
}

/// The number of buffers of a column. `None` for types that are hardly ever used.
fn count_buffers(
    dtype: &ArrowDataType,
    variadic_counts: &mut impl Iterator<Item = i64>,
) -> Option<usize> {
    use PhysicalType as P;

    Some(match dtype.to_physical_type() {
        P::Null => 0,
        P::Boolean | P::Primitive(_) | P::FixedSizeBinary | P::Dictionary(_) => 2,
        P::Binary | P::LargeBinary | P::Utf8 | P::LargeUtf8 => 3,
        P::BinaryView | P::Utf8View => 2 + usize::try_from(variadic_counts.next()?).ok()?,
        P::List | P::LargeList | P::FixedSizeList | P::Struct => match dtype.to_storage() {
            ArrowDataType::List(field) | ArrowDataType::LargeList(field) => {
                2 + count_buffers(&field.dtype, variadic_counts)?
            },
            ArrowDataType::FixedSizeList(field, _) => {
                1 + count_buffers(&field.dtype, variadic_counts)?
            },
            ArrowDataType::Struct(fields) => {
                let mut n = 1;
                for field in fields {
                    n += count_buffers(&field.dtype, variadic_counts)?;
                }
                n
            },
            _ => return None,
        },
        P::Union | P::Map => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_parts() {
        let part = |bytes: &[u8]| Buffer::from(bytes.to_vec());
        let bytes = BlockBytes::from_parts(vec![(6, part(&[6, 7])), (0, part(&[0, 1, 2]))]);
        let mut reader = bytes.reader();
        let mut two = [0; 2];
        reader.read_exact(&mut two).unwrap();
        assert_eq!(two, [0, 1]);
        reader.seek(SeekFrom::Start(6)).unwrap();
        let mut rest = Vec::new();
        reader.read_to_end(&mut rest).unwrap();
        assert_eq!(rest, [6, 7]);
        reader.seek(SeekFrom::Start(2)).unwrap();
        assert!(reader.read_exact(&mut two).is_err());
        reader.seek(SeekFrom::Start(4)).unwrap();
        assert!(reader.read(&mut two).is_err());
    }
}
