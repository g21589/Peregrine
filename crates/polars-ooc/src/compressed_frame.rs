use polars_core::datatypes::CompatLevel;
use polars_core::frame::DataFrame;
use polars_io::ipc::{IpcCompression, IpcStreamReader, IpcStreamWriter};
use polars_io::{SerReader, SerWriter};
use polars_utils::compression::ZstdLevel;

/// A [`DataFrame`] as a compressed IPC stream in memory.
///
/// Peregrine never writes intermediate data to disk. Where Polars spills a frame to a file,
/// Peregrine keeps it here.
pub struct CompressedFrame {
    ipc: Box<[u8]>,
    height: usize,
}

impl CompressedFrame {
    pub fn new(mut df: DataFrame) -> Self {
        let height = df.height();
        let mut buf = Vec::new();
        let mut writer = IpcStreamWriter::new(&mut buf).with_compat_level(CompatLevel::newest());
        let level = polars_config::config().ooc_spill_compression_level();
        if level > 0 {
            let level = ZstdLevel::try_new(level.try_into().unwrap()).unwrap();
            writer = writer.with_compression(Some(IpcCompression::ZSTD(level)));
        }
        writer
            .finish(&mut df)
            .unwrap_or_else(|e| panic!("failed to compress spilled frame: {e}"));
        Self {
            ipc: buf.into_boxed_slice(),
            height,
        }
    }

    pub fn decompress(&self) -> DataFrame {
        let df = IpcStreamReader::new(std::io::Cursor::new(&*self.ipc))
            .finish()
            .unwrap_or_else(|e| panic!("failed to decompress spilled frame: {e}"));
        if df.width() == 0 {
            // The IPC stream of a frame without columns has no height.
            return DataFrame::empty_with_height(self.height);
        }
        df
    }

    /// The number of bytes this takes up in memory.
    pub fn size(&self) -> usize {
        self.ipc.len()
    }
}

#[cfg(test)]
mod tests {
    use polars_core::prelude::*;

    use super::*;

    #[test]
    fn test_roundtrip() {
        let n = 100_000;
        let df = df!(
            "i" => (0..n).map(|i| (i % 7 != 0).then_some(i % 100)).collect::<Vec<_>>(),
            "f" => (0..n).map(|i| if i % 5 == 0 { f64::NAN } else { -0.0 }).collect::<Vec<_>>(),
            "s" => (0..n).map(|i| format!("a string that is not inlined {}", i % 10)).collect::<Vec<_>>(),
        )
        .unwrap();

        let compressed = CompressedFrame::new(df.clone());
        assert!(compressed.size() * 4 < df.estimated_size(false));
        assert!(compressed.decompress().equals_missing(&df));
    }

    #[test]
    fn test_empty_and_zero_width() {
        for df in [
            DataFrame::empty(),
            DataFrame::empty_with_height(5),
            DataFrame::empty_with_schema(&Schema::from_iter([Field::new(
                "a".into(),
                DataType::Int32,
            )])),
        ] {
            let out = CompressedFrame::new(df.clone()).decompress();
            assert_eq!(out.shape(), df.shape());
            assert_eq!(out.schema(), df.schema());
        }
    }
}
