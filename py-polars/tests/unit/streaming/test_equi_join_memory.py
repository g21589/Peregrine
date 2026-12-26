"""Joins that keep the order of the probed side, and joins of tables of known sizes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import peregrine as pl
from peregrine.testing import assert_frame_equal

if TYPE_CHECKING:
    from pathlib import Path

    from peregrine._typing import JoinStrategy, MaintainOrderJoin
    from tests.conftest import PlMonkeyPatch

N = 20_000


@pytest.fixture(scope="module")
def many() -> pl.DataFrame:
    rng = np.random.default_rng(5)
    key = pl.Series("k", rng.integers(0, 3000, N))
    i = pl.int_range(N)
    return pl.select(
        k=pl.when(i % 13 == 0).then(None).otherwise(key),
        id=i,
        text=(i % 31).cast(pl.String) + " and some more text",
    ).with_columns(s=pl.col("k").cast(pl.String))


@pytest.fixture(scope="module")
def unique(many: pl.DataFrame) -> pl.DataFrame:
    """Some of the keys, and some that are not in the other table."""
    keys = pl.int_range(1000, 4000, eager=True).shuffle(seed=1)
    return pl.DataFrame({"k": keys}).select(
        "k",
        s=pl.col("k").cast(pl.String),
        w=pl.col("k") * 2.5,
        name="name of " + pl.col("k").cast(pl.String),
        flag=pl.col("k") % 3 == 0,
    )


@pytest.mark.parametrize("morsel_size", ["100", "7000", "100000"])
@pytest.mark.parametrize("build", ["unique", "null", "duplicates", "all", "none"])
@pytest.mark.parametrize("on", ["k", "s", ["k", "s"]])
@pytest.mark.parametrize("how", ["left", "inner", "right", "full"])
def test_ordered_equi_join(
    many: pl.DataFrame,
    unique: pl.DataFrame,
    how: JoinStrategy,
    on: Any,
    build: str,
    morsel_size: str,
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", morsel_size)
    plmonkeypatch.setenv("POLARS_JOIN_SINGLE_TABLE_MAX_ROWS", "0")
    if build == "null":
        unique = pl.concat([unique, unique.clear(1)])
    elif build == "duplicates":
        unique = pl.concat([unique, unique.head(5)])
    elif build == "all":
        many = many.filter(pl.col("k").is_between(1000, 2999))
    elif build == "none":
        unique = unique.filter(pl.col("k") >= 3000)

    # Number the rows, to tell their order.
    many = many.with_row_index("row_many")
    unique = unique.with_row_index("row_unique")
    orders: list[MaintainOrderJoin] = ["left", "right", "left_right", "right_left"]
    for maintain_order in orders:
        for left, right in [(many, unique), (unique, many)]:
            for columns in [right.columns, [c for c in right.columns if c in on]]:
                q = left.lazy().join(
                    right.lazy().select(columns),
                    on=on,
                    how=how,
                    maintain_order=maintain_order,
                )
                actual = q.collect(engine="streaming")
                expected = q.collect(engine="in-memory")
                if "_" not in maintain_order:
                    # The order of the rows that match the same row is not promised.
                    side = left if maintain_order == "left" else right.select(columns)
                    row = [c for c in side.columns if c.startswith("row_")]
                    assert_frame_equal(actual.select(row), expected.select(row))
                    columns = actual.columns
                    actual, expected = actual.sort(columns), expected.sort(columns)
                assert_frame_equal(actual, expected)


@pytest.mark.parametrize("columns", [["k"], ["k", "w", "name", "s"]])
@pytest.mark.parametrize("short", ["left", "right"])
@pytest.mark.parametrize("how", ["left", "inner", "right", "full", "semi", "anti"])
def test_long_side_is_not_sampled(
    many: pl.DataFrame,
    unique: pl.DataFrame,
    how: JoinStrategy,
    short: str,
    columns: list[str],
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: Any,
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "1000")
    # The plan names the smaller table if the difference in bytes is large. Else there
    # are only the numbers of rows.
    unique = unique.select(columns)
    many.write_parquet(tmp_path / "many.parquet")
    unique.write_parquet(tmp_path / "unique.parquet")
    left = pl.scan_parquet(tmp_path / "many.parquet")
    right = pl.scan_parquet(tmp_path / "unique.parquet")
    if short == "left":
        left, right = right, left
    q = left.join(right, on="k", how=how)
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()
    actual = q.collect(engine="streaming")
    log = capfd.readouterr().err
    plmonkeypatch.delenv("POLARS_VERBOSE")
    if short == "right" or how not in ("semi", "anti"):
        assert "preferred build side done with 3000 rows" in log
        # With a named side, the join may filter the scan of the other one, which can
        # make it the smaller one.
        keeps_long_side = how in ("full", "anti") or how == {"right": "left"}.get(
            short, "right"
        )
        if columns != ["k"] or keeps_long_side:
            assert "sample lengths are" not in log
    assert_frame_equal(actual, q.collect(engine="in-memory"), check_row_order=False)


def test_wrong_estimate(
    many: pl.DataFrame, unique: pl.DataFrame, tmp_path: Path
) -> None:
    # The filter keeps far fewer rows than any estimate.
    many.write_parquet(tmp_path / "many.parquet")
    unique.write_parquet(tmp_path / "unique.parquet")
    left = pl.scan_parquet(tmp_path / "many.parquet").filter(pl.col("id") == 5)
    right = pl.scan_parquet(tmp_path / "unique.parquet")
    q = left.join(right, on="k", how="full")
    assert_frame_equal(
        q.collect(engine="streaming"),
        q.collect(engine="in-memory"),
        check_row_order=False,
    )
