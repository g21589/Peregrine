"""Compare the formats and algorithms for data that is kept compressed in memory.

Run `python -m acceptance.memory_formats DIRECTORY [RUNS]`, with the tables of TPC-H from README.md.
"""

from __future__ import annotations

import gc
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

from acceptance.worker import _memory, _reset_peak

# What `pl.Config` gets: the format, the algorithm and its level.
SETTINGS = [
    ("native", None, None),
    ("parquet", "uncompressed", None),
    ("parquet", "snappy", None),
    ("parquet", "lz4", None),
    ("parquet", "zstd", 1),
    ("parquet", "zstd", 3),
    ("parquet", "gzip", 1),
    ("parquet", "brotli", 1),
]


def read(pl, data, table):
    """Read from a buffer, as Peregrine leaves the contents of files where they are."""
    return pl.read_parquet((data / f"{table}.parquet").read_bytes())


def keep(pl, data):
    """Read a table and use all of it once."""
    df = read(pl, data, "lineitem")
    return df, df.select(pl.all().is_null().sum())


def scans(pl, data):
    """Ten aggregations of the same table, each of which unpacks the columns that it uses."""
    df = read(pl, data, "lineitem")
    keys = "l_returnflag", "l_shipmode"
    results = [
        df.filter(pl.col("l_quantity") <= quantity)
        .group_by(keys)
        .agg(pl.sum("l_extendedprice"), pl.len())
        .sort(keys)
        for quantity in range(5, 55, 5)
    ]
    return df, pl.concat(results)


def groups(pl, data):
    """Statistics that need all values of a group, for many groups."""
    df = read(pl, data, "lineitem")
    result = df.group_by("l_partkey").agg(
        pl.median("l_extendedprice"), pl.col("l_comment").n_unique(), pl.col("l_shipdate").last()
    )
    return df, result.sort("l_partkey")


def join(pl, data):
    """A join of two whole tables, whose result is kept."""
    orders, lineitem = read(pl, data, "orders"), read(pl, data, "lineitem")
    df = orders.join(lineitem, left_on="o_orderkey", right_on="l_orderkey")
    return df, df.select(pl.all().is_null().sum())


def sort(pl, data):
    """A sort of a whole table, whose result is kept. The sort itself always uses `native`."""
    df = read(pl, data, "lineitem").sort("l_shipdate", "l_orderkey", "l_linenumber")
    return df, df.select(pl.all().is_null().sum())


PROGRAMS = {fn.__name__: fn for fn in (keep, scans, groups, join, sort)}


def measure(data: str, name: str, setting: str) -> None:
    import pereg as pl

    format, algorithm, level = json.loads(setting)
    pl.Config.set_memory_compression_format(format)
    pl.Config.set_memory_compression_algorithm(algorithm, level)
    pl.DataFrame({"a": [1, 2]}).lazy().select(pl.col("a").sum()).collect()
    gc.collect()
    _reset_peak()
    before, _ = _memory()
    start = time.perf_counter()
    df, result = PROGRAMS[name](pl, Path(data))
    result = result.hash_rows().sum()
    seconds = time.perf_counter() - start
    _, peak = _memory()
    gc.collect()
    held, _ = _memory()
    print(
        json.dumps(
            {
                "seconds": seconds,
                "held_mb": (held - before) / 1e6,
                "peak_mb": (peak - before) / 1e6,
                "check": [df.height, result],
            }
        )
    )


def main(data: str, runs: int) -> None:
    print("| | " + " | ".join("-".join(str(s) for s in x if s) for x in SETTINGS) + " |")
    print("|---|" + "---:|" * len(SETTINGS))
    for name in PROGRAMS:
        samples = {setting: [] for setting in SETTINGS}
        # In turns, as the speed of a machine changes with time.
        for _ in range(runs):
            for setting in SETTINGS:
                command = [sys.executable, "-m", "acceptance.memory_formats"]
                command += ["--measure", data, name, json.dumps(setting)]
                result = subprocess.run(command, check=True, capture_output=True, text=True)
                samples[setting].append(json.loads(result.stdout))
        checks = {str(sample["check"]) for x in samples.values() for sample in x}
        assert len(checks) == 1, f"{name}: the results differ: {checks}"
        for key, text in ("held_mb", "MB held"), ("peak_mb", "MB peak"), ("seconds", "s"):
            medians = [statistics.median(s[key] for s in x) for x in samples.values()]
            cells = [f"{x:.2f}" if key == "seconds" else f"{x:.0f}" for x in medians]
            print(f"| {name}, {text} | " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--measure":
        measure(*sys.argv[2:])
    else:
        main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3)
