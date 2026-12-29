"""Compare read_parquet policies. Run python -m acceptance.memory_compression."""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from acceptance.worker import _memory, _reset_peak

POLICIES = ["auto", "always", "never"]
REPEATS = 5
MIB = 1024 * 1024


def measure(path: str, rows: str, policy: str) -> None:
    import pereg as pl

    # An explicit row limit forces immediate reading, even when it covers every row.
    limit = int(rows) or None
    pl.thread_pool_size()
    _reset_peak()
    start_rss, _ = _memory()
    start = time.perf_counter()
    df = pl.read_parquet(path, n_rows=limit, memory_compression=policy)
    read = time.perf_counter() - start
    resident, _ = _memory()
    use = time.perf_counter()
    sums = df.select(pl.all().sum()).row(0)
    total = read + time.perf_counter() - use
    _, peak = _memory()
    print(
        json.dumps(
            {
                "sums": sums,
                "read_ms": read * 1000,
                "total_ms": total * 1000,
                "resident_mib": (resident - start_rss) / MIB,
                "peak_mib": (peak - start_rss) / MIB,
            }
        )
    )


def compare(path: Path, size: int, *, immediate: bool) -> None:
    import numpy as np

    import pereg as pl

    n = size * MIB // 32
    i = np.arange(n, dtype=np.int64)
    data = {"row": i, "group": i % 127, "amount": (i * 17) % 10007, "time": i // 60}
    expected = [int(c.sum()) for c in data.values()]
    pl.DataFrame(data).write_parquet(path, row_group_size=131072)
    samples = {mode: [] for mode in POLICIES}
    for repeat in range(REPEATS):
        start = repeat % len(POLICIES)
        for mode in POLICIES[start:] + POLICIES[:start]:
            command = [
                sys.executable,
                "-m",
                "acceptance.memory_compression",
                str(path),
                str(n if immediate else 0),
                mode,
            ]
            result = subprocess.run(command, check=True, capture_output=True, text=True)
            sample = json.loads(result.stdout)
            assert sample.pop("sums") == expected, (mode, size)
            samples[mode].append(sample)
    for mode, runs in samples.items():
        medians = {key: statistics.median(run[key] for run in runs) for key in runs[0]}
        print(
            json.dumps(
                {
                    "input_mib": size,
                    "immediate": immediate,
                    "mode": mode,
                    "median": medians,
                    "runs": runs,
                }
            ),
            flush=True,
        )


def main() -> None:
    for prefix in ("POLARS_", "PEREG_"):
        for name in ("MEMORY_COMPRESSION", "DEFER_MIN_MB", "COMPRESS_MIN_MB"):
            os.environ.pop(prefix + name, None)
    os.environ["PEREG_MAX_THREADS"] = "2"
    import pereg as pl

    print(json.dumps({"version": pl.__version__, "threads": pl.thread_pool_size()}), flush=True)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "data.parquet"
        compare(path, 16, immediate=True)
        compare(path, 128, immediate=True)
        compare(path, 128, immediate=False)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        measure(*sys.argv[1:])
