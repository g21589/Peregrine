use std::fmt;
use std::str::FromStr;

/// How data that is kept compressed in memory is stored.
#[repr(u8)]
#[derive(Clone, Debug, Copy, Default, Eq, PartialEq, Hash)]
pub enum MemoryFormat {
    /// The format of Peregrine, of which any value can be read without the others.
    #[default]
    Native = 1,
    /// The pages of a Parquet file.
    Parquet = 2,
}

impl FromStr for MemoryFormat {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "native" => Ok(Self::Native),
            "parquet" => Ok(Self::Parquet),
            v => Err(format!(
                "`memory_compression_format` must be one of {{'native', 'parquet'}}, got {v}",
            )),
        }
    }
}

/// The algorithm for the pages of [`MemoryFormat::Parquet`], with its level if that is not the
/// default.
#[derive(Clone, Debug, Copy, Eq, PartialEq, Hash)]
pub enum MemoryAlgorithm {
    Uncompressed,
    Snappy,
    Lz4,
    Zstd(Option<u8>),
    Gzip(Option<u8>),
    Brotli(Option<u8>),
}

impl fmt::Display for MemoryAlgorithm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (name, level) = match self {
            Self::Uncompressed => ("uncompressed", &None),
            Self::Snappy => ("snappy", &None),
            Self::Lz4 => ("lz4", &None),
            Self::Zstd(level) => ("zstd", level),
            Self::Gzip(level) => ("gzip", level),
            Self::Brotli(level) => ("brotli", level),
        };
        match level {
            None => write!(f, "{name}"),
            Some(level) => write!(f, "{name}:{level}"),
        }
    }
}

/// Reads for example `lz4` or `zstd:3`.
impl FromStr for MemoryAlgorithm {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let (name, level) = match s.split_once(':') {
            None => (s, None),
            Some((name, level)) => (name, Some(level)),
        };
        let (algorithm, levels): (fn(_) -> _, _) = match name {
            "uncompressed" => (|_| Self::Uncompressed, None),
            "snappy" => (|_| Self::Snappy, None),
            "lz4" => (|_| Self::Lz4, None),
            "zstd" => (Self::Zstd, Some(1..=22)),
            "gzip" => (Self::Gzip, Some(0..=9)),
            "brotli" => (Self::Brotli, Some(0..=11)),
            v => {
                return Err(format!(
                    "`memory_compression_algorithm` must be one of \
                    {{'uncompressed', 'snappy', 'lz4', 'zstd', 'gzip', 'brotli'}}, got {v}",
                ));
            },
        };
        let Some(level) = level else {
            return Ok(algorithm(None));
        };
        let Some(levels) = levels else {
            return Err(format!("`{name}` has no levels, got {level}"));
        };
        match level.parse() {
            Ok(level) if levels.contains(&level) => Ok(algorithm(Some(level))),
            _ => Err(format!(
                "the level of `{name}` must be from {} to {}, got {level}",
                levels.start(),
                levels.end(),
            )),
        }
    }
}

/// Zero stands for an option that is not set.
impl MemoryFormat {
    pub(crate) fn from_discriminant(d: u8) -> Option<Self> {
        match d {
            0 => None,
            1 => Some(Self::Native),
            2 => Some(Self::Parquet),
            _ => unreachable!(),
        }
    }
}

/// Zero stands for an option that is not set.
impl MemoryAlgorithm {
    /// The number of the algorithm in the upper byte. The lower one is zero, or one more than the
    /// level.
    pub(crate) fn to_bits(self) -> u16 {
        let (number, level) = match self {
            Self::Uncompressed => (1, None),
            Self::Snappy => (2, None),
            Self::Lz4 => (3, None),
            Self::Zstd(level) => (4, level),
            Self::Gzip(level) => (5, level),
            Self::Brotli(level) => (6, level),
        };
        (number << 8) | level.map_or(0, |level| level as u16 + 1)
    }

    pub(crate) fn from_bits(bits: u16) -> Option<Self> {
        let level = (bits as u8).checked_sub(1);
        Some(match bits >> 8 {
            0 => return None,
            1 => Self::Uncompressed,
            2 => Self::Snappy,
            3 => Self::Lz4,
            4 => Self::Zstd(level),
            5 => Self::Gzip(level),
            6 => Self::Brotli(level),
            _ => unreachable!(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_algorithms() {
        for name in [
            "uncompressed",
            "snappy",
            "lz4",
            "zstd",
            "zstd:1",
            "zstd:22",
            "gzip",
            "gzip:0",
            "gzip:9",
            "brotli",
            "brotli:0",
            "brotli:11",
        ] {
            let algorithm: MemoryAlgorithm = name.parse().unwrap();
            assert_eq!(algorithm.to_string(), name);
            let bits = algorithm.to_bits();
            assert_eq!(MemoryAlgorithm::from_bits(bits), Some(algorithm));
        }
        for name in [
            "",
            "lzma",
            "lz4:1",
            "zstd:",
            "zstd:0",
            "zstd:23",
            "gzip:10",
            "gzip:-1",
            "brotli:12",
        ] {
            assert!(name.parse::<MemoryAlgorithm>().is_err(), "{name}");
        }
        assert_eq!(MemoryAlgorithm::from_bits(0), None);
    }
}
