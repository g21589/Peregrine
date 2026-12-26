"""Tests of group-bys that aggregate one partition of the groups at a time."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import numpy as np
import pytest

import peregrine as pl
from peregrine.exceptions import PolarsError
from peregrine.testing import assert_frame_equal

N = 5000
c = pl.col


@pytest.fixture(autouse=True, params=["partitioned", "whole"])
def _partition(
    request: pytest.FixtureRequest, plmonkeypatch: pytest.MonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "97")
    if request.param == "partitioned":
        plmonkeypatch.setenv("POLARS_PARTITIONED_GROUP_BY_MIN_BYTES", "0")


@pytest.fixture(scope="module")
def df() -> pl.DataFrame:
    rng = np.random.default_rng(3)
    small = rng.integers(0, 7, N)
    words = [None, "", "a", "a string that is not inlined", "b\0"]
    floats = [0.0, -0.0, float("nan"), 1.5, None]
    return pl.DataFrame(
        {
            "small": small,
            "large": rng.integers(0, 2000, N),
            "nulls": [None if v == 0 else int(v) for v in small],
            "float": [floats[i] for i in rng.integers(0, 5, N)],
            "string": [words[i] for i in rng.integers(0, 5, N)],
            "x": rng.normal(size=N),
            "y": rng.integers(-50, 50, N),
        }
    ).with_columns(
        category=c.string.cast(pl.Categorical),
        list=pl.concat_list(c.small % 3, c.small % 2),
        struct=pl.struct(c.small % 3, c.string),
        boolean=c.small == 1,
        time=pl.datetime(2020, 1, 1) + pl.duration(days="small"),
        skewed=pl.when(c.small < 6).then(1).otherwise("large"),
    )


KEYS: list[Any] = [
    "small",
    "large",
    "nulls",
    "float",
    "string",
    "category",
    "list",
    "struct",
    "boolean",
    "time",
    "skewed",
    ["nulls", "string"],
    [c.small + 1, c.string.str.len_chars().alias("length")],
    [c.small, pl.lit(1).alias("one")],
]

AGGS = [
    c.x.median(),
    c.x.quantile(0.9, "linear"),
    c.y.mode().sort(),
    c.x,
    c.string.implode(),
    c.x.head(2),
    c.y.value_counts(sort=True).struct.field("count"),
    c.string.str.join("|"),
    c.y.rank("ordinal"),
    c.x.diff().sum(),
    c.y.top_k(3),
    c.y.arg_max(),
    c.x.cum_sum(),
    c.string.sort(),
    pl.struct("x", "category"),
    c.y.reverse().slice(1, 3),
    c.x.get(0),
    (c.x - c.x.mean()).abs().max(),
    c.x.filter(c.y > 0).median(),
    c.y.sort_by("x"),
    c.time.max() - c.time.median(),
    c.list.first(),
    c.struct.last(),
]


@pytest.mark.parametrize("maintain_order", [True, False])
@pytest.mark.parametrize("key", KEYS)
def test_same_as_in_memory(df: pl.DataFrame, key: Any, maintain_order: bool) -> None:
    aggs = [agg.alias(f"{i}") for i, agg in enumerate(AGGS)]
    q = (
        df.lazy()
        .group_by(key, maintain_order=maintain_order)
        .agg(*aggs, pl.len(), first=c.x.first())
    )
    plan = q.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
    assert plan is not None
    assert "partitioned-group-by" in plan
    actual = q.collect(engine="streaming")
    expected = q.collect(engine="in-memory")
    if not maintain_order:
        # No two rows have the same value.
        actual, expected = actual.sort("first"), expected.sort("first")
    assert_frame_equal(actual, expected, check_exact=True)


@pytest.mark.parametrize("agg", AGGS)
def test_single_aggregation(df: pl.DataFrame, agg: pl.Expr) -> None:
    q = df.lazy().group_by("nulls", maintain_order=True).agg(agg.alias("agg"))
    assert_frame_equal(
        q.collect(engine="streaming"), q.collect(engine="in-memory"), check_exact=True
    )


def test_rows_minus_aggregate(df: pl.DataFrame) -> None:
    # Expressions choose how to add floats by the average size of all groups they get,
    # so the last digits can differ.
    q = df.lazy().group_by("skewed", maintain_order=True)
    q = q.agg((c.x - c.x.mean()).abs().mean())
    assert_frame_equal(
        q.collect(engine="streaming"), q.collect(engine="in-memory"), rel_tol=1e-14
    )


@pytest.mark.parametrize("offset", [0, 3, -4])
def test_slice(df: pl.DataFrame, offset: int) -> None:
    q = df.lazy().group_by("large", maintain_order=True).agg(c.x.median())
    q = q.slice(offset, 3)
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))
    q = df.lazy().group_by("large").agg(c.x.median()).slice(offset, 3)
    assert q.collect(engine="streaming").height == 3


def test_no_rows(df: pl.DataFrame) -> None:
    q = df.clear().lazy().group_by("small", "string").agg(c.x.median(), c.y)
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


def test_key_is_aggregated(df: pl.DataFrame) -> None:
    q = (
        df.lazy()
        .group_by(c.small.alias("k"), maintain_order=True)
        .agg(c.small.head(1), pl.len())
    )
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


def test_errors(df: pl.DataFrame) -> None:
    q = df.lazy().group_by("large").agg(c.string.head(1).str.to_integer())
    with pytest.raises(PolarsError, match="strict integer parsing failed"):
        q.collect(engine="streaming")


def test_user_functions_get_all_groups_at_once(df: pl.DataFrame) -> None:
    q = df.lazy().group_by("small", maintain_order=True)
    agg = q.agg(c.x.map_batches(lambda s: s.median(), returns_scalar=True))
    assert_frame_equal(
        agg.collect(engine="streaming"), q.agg(c.x.median()).collect(engine="in-memory")
    )
    period = timedelta(days=2)
    rolling = df.sort("time").lazy().rolling("time", period=period, group_by="small")
    result = rolling.agg(c.x.median())
    assert_frame_equal(
        result.collect(engine="streaming"),
        result.collect(engine="in-memory"),
        check_row_order=False,
    )
