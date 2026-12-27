"""Lazy queries that gave other results than the same operations on a DataFrame."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import pereg as pl
from pereg.testing import assert_frame_equal

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from pereg._typing import EngineType

N = 3000

OPERATIONS: dict[str, Callable[[Any], Any]] = {
    # The first sort decides which rows the second one compares.
    "sort by cum_sum": lambda df: df.sort("k", maintain_order=True).sort(
        pl.col("few").cum_sum(), maintain_order=True
    ),
    "sort by shift": lambda df: df.sort("k", maintain_order=True).sort(
        pl.col("few").shift(1), maintain_order=True
    ),
    "sort twice": lambda df: df.sort("k", maintain_order=True).sort(
        pl.col("few") % 2, maintain_order=True
    ),
    # Not one of the categories.
    "enum ==": lambda df: df.filter(pl.col("level") == "none"),
    "enum eq_missing": lambda df: df.filter(pl.col("level").eq_missing("none")),
    "enum !=": lambda df: df.filter(pl.col("level") != "none"),
    "enum or": lambda df: df.filter((pl.lit("none") == pl.col("level")) | pl.col("b")),
    "enum in both": lambda df: df.filter(pl.col("level") == "high", pl.col("k") > 3),
    # Values where two parts of a column meet.
    "peaks": lambda df: df.select(
        pl.col("price", "level").peak_max(),
        low=pl.col("price").peak_min(),
    ),
    "rle": lambda df: df.with_columns(
        x=pl.when(pl.col("few") > 1).then(pl.col("few") + 1)
    ).select(pl.col("x").rle()),
    # Types.
    "shift date": lambda df: df.select(pl.col("d").shift(3, fill_value=True)),
    "shift all rows": lambda df: df.select(
        pl.col("d").shift(-2 * N, fill_value=True),
        pl.col("few").shift(N, fill_value=1.5),
    ),
    "shift int": lambda df: df.select(pl.col("few").shift(3, fill_value=1.5)),
    "interpolate": lambda df: df.select(pl.col("b").interpolate()),
    "cum_prod": lambda df: df.with_columns(
        x=pl.lit(1.5).cum_prod(), y=pl.lit(2).cum_prod()
    ),
    # The product of a part of the column overflows.
    "cum_prod after zero": lambda df: df.select(
        (pl.col("price").cast(pl.Float64).fill_null(1).abs() + 5).cum_prod(),
        x=pl.when(pl.int_range(pl.len()) != 5).then(9.0).otherwise(0.0).cum_prod(),
        y=pl.when(pl.int_range(pl.len()) > 9)
        .then(pl.lit(1e20, dtype=pl.Float32))
        .otherwise(pl.lit(1e-20, dtype=pl.Float32))
        .cum_prod(),
    ),
    "top_k": lambda df: df.select(pl.col("value").top_k(3)),
    "bottom_k": lambda df: df.select(pl.col("value").bottom_k(3)),
    "reverse nulls": lambda df: df.select(
        pl.when(pl.col("k") > 99).then(pl.concat_list("k")).reverse()
    ),
    # Every row is null, although the column is kept as a single value.
    "constant list": lambda df: (
        df.with_columns(x=pl.lit(None, dtype=pl.List(pl.Int64)))
        .group_by("few", maintain_order=True)
        .agg(pl.col("x").list.concat("x"))
    ),
}


@pytest.mark.parametrize("operation", OPERATIONS.values(), ids=OPERATIONS.keys())
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize("from_file", [False, True])
def test_same_results(
    tmp_path: Path,
    operation: Callable[[Any], Any],
    engine: EngineType,
    from_file: bool,
) -> None:
    rng = np.random.default_rng(3)
    few = pl.Series(rng.integers(0, 5, N))
    names = ["low", "middle", "high"]
    level = np.array(names)[rng.integers(0, 3, N)]
    df = pl.select(
        row=pl.int_range(N),
        value=pl.Series(rng.integers(0, 10**9, N)),
        k=pl.Series(rng.integers(0, 20, N)),
        few=few,
        level=pl.Series(level, dtype=pl.Enum(names)),
        price=few.cast(pl.Decimal(9, 2)),
        d=few.cast(pl.Date),
        b=few > 2,
    )
    lf = df.lazy()
    if from_file:
        df.write_parquet(tmp_path / "data.parquet", row_group_size=500)
        lf = pl.scan_parquet(tmp_path / "data.parquet")
    assert_frame_equal(operation(lf).collect(engine=engine), operation(df))
