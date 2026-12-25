/// The size of the input from which on it is compressed. Below it a single in-memory sort is
/// faster.
const DEFAULT_COMPRESS_THRESHOLD_BYTES: u64 = 32 << 20;

/// Tuning knobs of the sort node, read from the environment at node
/// construction so that each query sees the current values.
pub struct SortTuning {
    pub compress_threshold_bytes: u64,
}

impl SortTuning {
    pub fn from_env() -> Self {
        const NAME: &str = "POLARS_SORT_COMPRESS_THRESHOLD_BYTES";
        let compress_threshold_bytes = match std::env::var(NAME) {
            Ok(v) => (v.parse()).unwrap_or_else(|_| panic!("invalid value for {NAME}: {v}")),
            Err(_) => DEFAULT_COMPRESS_THRESHOLD_BYTES,
        };
        Self {
            compress_threshold_bytes,
        }
    }
}
