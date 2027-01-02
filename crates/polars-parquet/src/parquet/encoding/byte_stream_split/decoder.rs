use crate::parquet::error::ParquetError;

const MAX_ELEMENT_SIZE: usize = 8;

/// Decodes using the [Byte Stream Split](https://github.com/apache/parquet-format/blob/master/Encodings.md#byte-stream-split-byte_stream_split--9) encoding.
/// # Implementation
/// A fixed size buffer is stored inline to support reading types of up to 8 bytes in size.
#[derive(Debug)]
pub struct Decoder<'a> {
    values: &'a [u8],
    buffer: [u8; MAX_ELEMENT_SIZE],
    num_elements: usize,
    position: usize,
    element_size: usize,
}

impl<'a> Decoder<'a> {
    pub fn try_new(values: &'a [u8], element_size: usize) -> Result<Self, ParquetError> {
        if element_size > MAX_ELEMENT_SIZE {
            // Since Parquet format version 2.11 it's valid to use byte stream split for fixed-length byte array data,
            // which could be larger than 8 bytes, but Polars doesn't yet support reading byte stream split encoded FLBA data.
            return Err(ParquetError::oos(format!(
                "Byte stream split decoding only supports up to {MAX_ELEMENT_SIZE} byte element sizes"
            )));
        }

        let values_size = values.len();
        if !values_size.is_multiple_of(element_size) {
            return Err(ParquetError::oos(format!(
                "Values array length ({values_size}) is not a multiple of the element size ({element_size})"
            )));
        }
        let num_elements = values.len() / element_size;

        Ok(Self {
            values,
            buffer: [0; MAX_ELEMENT_SIZE],
            num_elements,
            position: 0,
            element_size,
        })
    }

    pub fn move_next(&mut self) -> bool {
        if self.position >= self.num_elements {
            return false;
        }

        debug_assert!(self.element_size <= MAX_ELEMENT_SIZE);
        debug_assert!(self.values.len() >= self.num_elements * self.element_size);
        for n in 0..self.element_size {
            unsafe {
                // SAFETY:
                // We have the invariants that element_size <= MAX_ELEMENT_SIZE,
                // buffer.len() == MAX_ELEMENT_SIZE,
                // position < num_elements and
                // values.len() >= num_elements * element_size.
                *self.buffer.get_unchecked_mut(n) = *self
                    .values
                    .get_unchecked((self.num_elements * n) + self.position)
            }
        }

        self.position += 1;
        true
    }

    /// The number of remaining values
    pub fn len(&self) -> usize {
        self.num_elements - self.position
    }

    pub fn current_value(&self) -> &[u8] {
        &self.buffer[0..self.element_size]
    }

    /// The remaining values in the encoding `PLAIN`. To go through them in this way is several times
    /// as fast as one by one.
    pub fn to_plain(&self) -> Vec<u8> {
        match self.element_size {
            2 => join_streams::<2, 1>(self.values, self.position),
            4 => join_streams::<4, 2>(self.values, self.position),
            8 => join_streams::<8, 3>(self.values, self.position),
            size => {
                let values = self.position..self.num_elements;
                let bytes = values
                    .flat_map(|i| (0..size).map(move |n| self.values[self.num_elements * n + i]));
                bytes.collect()
            },
        }
    }

    pub fn iter_converted<'b, T, F>(&'b mut self, converter: F) -> DecoderIterator<'a, 'b, T, F>
    where
        F: Copy + Fn(&[u8]) -> T,
    {
        DecoderIterator {
            decoder: self,
            converter,
        }
    }
}

/// Takes one byte of each of the `N` streams in turn, from the byte `start` of each on. `LOG_N` is
/// the logarithm of `N`.
fn join_streams<const N: usize, const LOG_N: usize>(values: &[u8], start: usize) -> Vec<u8> {
    const BLOCK: usize = 16;

    let len = values.len() / N;
    let streams: [&[u8]; N] = std::array::from_fn(|n| &values[n * len..][start..len]);
    let len = len - start;
    let mut out = Vec::with_capacity(len * N);
    for i in (0..len / BLOCK).map(|block| block * BLOCK) {
        let mut blocks: [[u8; BLOCK]; N] =
            std::array::from_fn(|n| streams[n][i..i + BLOCK].try_into().unwrap());
        for _ in 0..LOG_N {
            // Shuffles the first half of the bytes with the second one, as cards. The bits of an
            // index rotate by one, so that those of `n` become the lowest ones.
            let halves = blocks;
            for n in 0..N / 2 {
                [blocks[2 * n], blocks[2 * n + 1]] = interleave(halves[n], halves[n + N / 2]);
            }
        }
        blocks.iter().for_each(|block| out.extend_from_slice(block));
    }
    for i in len / BLOCK * BLOCK..len {
        out.extend(streams.iter().map(|stream| stream[i]));
    }
    out
}

#[inline(always)]
fn interleave(a: [u8; 16], b: [u8; 16]) -> [[u8; 16]; 2] {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{__m128i, _mm_unpackhi_epi8, _mm_unpacklo_epi8};
        // SAFETY: all processors of this architecture have SSE2, and the types have the same size.
        unsafe {
            let (a, b): (__m128i, __m128i) = (std::mem::transmute(a), std::mem::transmute(b));
            std::mem::transmute([_mm_unpacklo_epi8(a, b), _mm_unpackhi_epi8(a, b)])
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let half = |offset| {
            std::array::from_fn(|i| match i % 2 {
                0 => a[offset + i / 2],
                _ => b[offset + i / 2],
            })
        };
        [half(0), half(8)]
    }
}

#[derive(Debug)]
pub struct DecoderIterator<'a, 'b, T, F>
where
    F: Copy + Fn(&[u8]) -> T,
{
    decoder: &'b mut Decoder<'a>,
    converter: F,
}

impl<T, F> Iterator for DecoderIterator<'_, '_, T, F>
where
    F: Copy + Fn(&[u8]) -> T,
{
    type Item = T;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.decoder.move_next() {
            Some((self.converter)(self.decoder.current_value()))
        } else {
            None
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.decoder.len(), Some(self.decoder.len()))
    }
}
