"""Run one query in a fresh process and print its measurements as JSON."""

from __future__ import annotations

import gc
import importlib
import io
import json
import sys
import time
from pathlib import Path


if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    class _MemoryCounters(ctypes.Structure):
        _fields_ = (
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        )

    class _IoCounters(ctypes.Structure):
        _fields_ = tuple(
            (f"{operation}{kind}Count", ctypes.c_ulonglong)
            for kind in ("Operation", "Transfer")
            for operation in ("Read", "Write", "Other")
        )

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.GetCurrentProcess.restype = wintypes.HANDLE

    def _ask(function: str, counters: ctypes.Structure, *args: int) -> None:
        call = getattr(_kernel32, function)
        call.argtypes = [wintypes.HANDLE, ctypes.c_void_p, *([wintypes.DWORD] * len(args))]
        if not call(_kernel32.GetCurrentProcess(), ctypes.byref(counters), *args):
            raise ctypes.WinError(ctypes.get_last_error())

    def _memory() -> tuple[int, int]:
        """The memory of this process that is in use, and the peak."""
        counters = _MemoryCounters()
        _ask("K32GetProcessMemoryInfo", counters, ctypes.sizeof(counters))
        return counters.WorkingSetSize, counters.PeakWorkingSetSize

    def _reset_peak() -> None:
        """Windows keeps the peak since the start, which is that of the imports."""

    def _bytes_written() -> int:
        counters = _IoCounters()
        _ask("GetProcessIoCounters", counters)
        return counters.WriteTransferCount

else:

    def _memory() -> tuple[int, int]:
        """The memory of this process that is in use, and the peak."""
        lines = Path("/proc/self/status").read_text().splitlines()
        fields = dict(line.split(":", 1) for line in lines)
        used, peak = (int(fields[name].split()[0]) * 1024 for name in ("VmRSS", "VmHWM"))
        return used, peak

    def _reset_peak() -> None:
        Path("/proc/self/clear_refs").write_text("5")

    def _bytes_written() -> int:
        """Bytes passed to write calls (tmpfs included), or dirtied through mmap."""
        lines = Path("/proc/self/io").read_text().splitlines()
        counters = dict(line.split(": ") for line in lines)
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

    _reset_peak()
    used_before, _ = _memory()
    written_before = _bytes_written()
    start = time.perf_counter()
    df = q.run(pl, Path(data))
    # Write out the whole result, so that one that is not computed yet cannot hide its cost.
    df.write_ipc(_Discard(), compression="uncompressed")
    seconds = time.perf_counter() - start
    peak = _memory()[1] - used_before
    written = _bytes_written() - written_before

    from acceptance.digest import digest  # pyarrow must not count towards the peak.

    if save:
        (df if q.ordered else df.sort(df.columns)).write_ipc(save, compression="lz4")
    print(
        json.dumps(
            {
                "seconds": seconds,
                "peak_mb": peak / 2**20,
                "written_mb": written / 2**20,
                "result_mb": df.estimated_size("mb"),
                "rows": df.height,
                "digest": digest(df, ordered=q.ordered),
            }
        )
    )


if __name__ == "__main__":
    main(*sys.argv[1:5])
