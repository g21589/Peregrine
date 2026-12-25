"""Print the memory in use after each step."""

import gc
import sys
import time
from pathlib import Path

import polars as pl

from acceptance.worker import _memory

data = Path(sys.argv[1])
pl.DataFrame({"a": [1, 2]}).lazy().select(pl.col("a").sum()).collect()
base = _memory()[0]


def step(name, run):
    start = time.perf_counter()
    run()
    seconds = time.perf_counter() - start
    gc.collect()
    now, peak = _memory()
    print(f"{name:14} {seconds:5.2f}s now {(now - base) >> 20:5} peak {(peak - base) >> 20:5}", flush=True)


df = pl.read_parquet(data / "fact.parquet")
if sys.argv[2] == "series":
    keep = {}
    step("total", lambda: keep.update(t=(df["price"] * df["qty"]).fill_null(0)))
    step("score", lambda: keep.update(s=(df["price"] - df["price"].mean()) / df["price"].std()))
    step("categories", lambda: df["category"].str.to_uppercase().value_counts(sort=True, name="n"))
    step("sum", lambda: keep["t"].sum())
    step("max", lambda: keep["t"].max())
    step("median", lambda: df["price"].median())
    step("scores", lambda: (keep["s"] > 2).sum())
    step("users", lambda: df["user"].n_unique())
    step("month", lambda: (df["ts"].dt.month() == 3).sum())
    step("changes", lambda: (df["key_low"] != df["key_low"].shift(1)).sum())
else:
    by = df.group_by("category")
    step("mean", lambda: df.group_by("category").agg(pl.col("price").mean()))
    step("max", lambda: df.group_by("category").agg(pl.col("price").max()))
    step("qty", lambda: df.group_by("category").agg(pl.col("qty").mean()))
    step("filter", lambda: df.filter(pl.col("price") > 50).group_by("category").agg(pl.col("qty").mean()))
    step("filter 2", lambda: df.filter(pl.col("price") < 10).group_by("category").agg(pl.col("qty").mean()))
    step("computed", lambda: df.with_columns(v=pl.col("price") * pl.col("qty")).group_by("category").agg(pl.col("v").sum()))
    step("n_unique", lambda: df.group_by("category").agg(pl.col("key_low").n_unique()))
    step("median", lambda: df.group_by("category").agg(pl.median("price")))
    step("column max", lambda: df["price"].max())
