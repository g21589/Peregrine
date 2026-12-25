"""Run one query in a fresh process and print its measurements as JSON."""

from __future__ import annotations

import gc
import importlib
import io
import json
import sys
import time
from pathlib import Path


def _status_kb(field: str) -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1])
    raise RuntimeError(f"{field} is missing from /proc/self/status")


def _bytes_written() -> int:
    """Bytes passed to write calls (tmpfs included), or dirtied through mmap."""
    counters = dict(line.split(": ") for line in Path("/proc/self/io").read_text().splitlines())
    return max(int(counters["wchar"]), int(counters["write_bytes"]))


class _Discard(io.RawIOBase):
    """A file that keeps nothing. Unlike `/dev/null`, it does not count as written bytes."""

    def writable(self) -> bool:
        return True

    def write(self, data) -> int:
        return len(data)


def main(module: str, name: str, data: str, save: str) -> None:
    pl = importlib.import_module(module)
    from acceptance.queries import QUERIES
    from acceptance.tpch import TPCH_QUERIES

    q = (QUERIES | TPCH_QUERIES)[name]
    # Start the thread pool, so that it counts as import cost and not as query cost.
    pl.DataFrame({"a": [1, 2]}).lazy().select(pl.col("a").sum()).collect()
    gc.collect()

    Path("/proc/self/clear_refs").write_text("5")  # Reset the peak (VmHWM).
    rss_before = _status_kb("VmRSS")
    written_before = _bytes_written()
    start = time.perf_counter()
    df = q.run(pl, Path(data))
    # Write out the whole result, so that one that is not computed yet cannot hide its cost.
    df.write_ipc(_Discard(), compression="uncompressed")
    seconds = time.perf_counter() - start
    peak_kb = _status_kb("VmHWM") - rss_before
    written = _bytes_written() - written_before

    from acceptance.digest import digest  # pyarrow must not count towards the peak.

    if save:
        (df if q.ordered else df.sort(df.columns)).write_ipc(save, compression="lz4")
    print(
        json.dumps(
            {
                "seconds": seconds,
                "peak_mb": peak_kb / 1024,
                "written_mb": written / 2**20,
                "result_mb": df.estimated_size("mb"),
                "rows": df.height,
                "digest": digest(df, ordered=q.ordered),
            }
        )
    )


if __name__ == "__main__":
    main(*sys.argv[1:5])
