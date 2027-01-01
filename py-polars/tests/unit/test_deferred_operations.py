"""Operations that run as fast as in a LazyFrame, with the results of a DataFrame."""

from __future__ import annotations

import itertools
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import pereg as pl
from pereg import _deferred
from pereg.exceptions import PolarsError
from pereg.testing import assert_frame_equal, assert_series_equal

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

N = 3000


@pytest.fixture(autouse=True)
def _defer_all(plmonkeypatch: pytest.MonkeyPatch) -> None:
    plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", "0")
    plmonkeypatch.setenv("PEREG_COMPRESS_MIN_MB", "0")
    # The expected results come from DataFrames in memory.
    plmonkeypatch.setattr(_deferred, "_is_large_operation", lambda plan: False)
    plmonkeypatch.setattr(_deferred, "_is_large", lambda df: False)


def stored(df: pl.DataFrame, path: Path, name: str = "data") -> pl.DataFrame:
    path = path / f"{name}.parquet"
    df.write_parquet(path, row_group_size=700)
    out = pl.read_parquet(path)
    assert out._deferred is not None
    return out


def check(
    f: Callable[..., Any], *dfs: pl.DataFrame, path: Path, exact: bool = True
) -> Any:
    """Compare the results for files and for DataFrames in memory."""
    expected = f(*dfs)
    actual = f(*(stored(df, path, str(i)) for i, df in enumerate(dfs)))
    result = actual
    if isinstance(expected, pl.Series):
        assert len(actual) == len(expected)
        assert_series_equal(actual, expected, check_exact=exact)
    else:
        assert actual.height == expected.height
        assert_frame_equal(actual, expected, check_exact=exact)
    return result


@pytest.fixture
def df() -> pl.DataFrame:
    rng = np.random.default_rng(1)
    i = np.arange(N)
    return pl.DataFrame(
        {
            "i": i,
            "key": rng.integers(0, 50, N),
            "code": rng.integers(32, 127, N),
            "x": rng.normal(size=N),
            "y": rng.normal(size=N).round(1),
            "small": rng.integers(0, 5, N),
        }
    ).with_columns(
        pl.when(pl.col("i") % 7 != 0).then("x").alias("x_null"),
        pl.when(pl.col("i") % 11 == 0).then(float("nan")).otherwise("x").alias("x_nan"),
        pl.col("code").cast(pl.String).alias("text"),
        pl.concat_list("i", "key").alias("list"),
        pl.struct("x", z="key").alias("struct"),
        (pl.date(2024, 1, 1) + pl.duration(days="key")).alias("day"),
    )


# The order of the rows of joins


def tables() -> list[pl.DataFrame]:
    rng = np.random.default_rng(3)
    a = pl.DataFrame(
        {
            "k1": rng.integers(0, 300, N),
            "k2": rng.integers(0, 40, N),
            "a": np.arange(N),
        }
    )
    b = pl.DataFrame({"k1": rng.permutation(400), "k3": rng.integers(0, 20, 400)})
    b = b.with_columns(b=pl.int_range(pl.len()))
    c = pl.DataFrame({"k2": rng.integers(0, 50, 60), "c": np.arange(60)})
    d = pl.DataFrame({"k3": rng.integers(0, 20, 200), "d": np.arange(200)})
    return [a, b, c, d]


CHAINS: list[Callable[..., pl.DataFrame]] = [
    lambda a, b, c, d: a.join(b, on="k1").join(c, on="k2"),
    lambda a, b, c, d: b.join(a, on="k1").join(c, on="k2").join(d, on="k3"),
    lambda a, b, c, d: c.join(a, on="k2").join(b, on="k1"),
    lambda a, b, c, d: d.join(b, on="k3").join(a, on="k1"),
    # It depends on the filters which input is longer.
    lambda a, b, c, d: (
        a.filter(pl.col("a") % 9 == 0)
        .join(b.filter(pl.col("b") > 20), on="k1")
        .join(c.filter(pl.col("c") < 50), on="k2")
    ),
    lambda a, b, c, d: (
        a.filter(pl.col("a") % 7 == 0)
        .join(b, on="k1")
        .filter(pl.col("b") % 3 != 0)
        .join(d.filter(pl.col("d") % 2 == 0), on="k3")
    ),
    lambda a, b, c, d: b.filter(pl.col("b") > 200).join(
        a.filter(pl.col("a") < 0), on="k1"
    ),
    lambda a, b, c, d: a.join(b, on="k1", how="left").join(c, on="k2"),
    lambda a, b, c, d: a.join(b, on="k1").join(c, on="k2", how="semi"),
    lambda a, b, c, d: (
        d.filter(pl.col("d") > 20).join(b, on="k3").join(a.head(900), on="k1")
    ),
]


@pytest.mark.parametrize("chain", range(len(CHAINS)))
@pytest.mark.parametrize(
    "then",
    [
        lambda df: df,
        lambda df: df.head(50),
        lambda df: df.tail(7),
        lambda df: df.select("a", x=pl.col("a").cum_sum()),
        lambda df: df.group_by("k1", maintain_order=True).agg(pl.col("a").first()),
        lambda df: df.group_by("k1").agg(pl.col("a")).sort("k1"),
        lambda df: df.group_by("k1").agg(pl.col("a").sum()).sort("k1"),
        lambda df: df.select(pl.col("a").sum(), n=pl.len()),
        lambda df: df.sort("k1", maintain_order=True),
        lambda df: df.unique("k1", keep="first", maintain_order=True),
        lambda df: df["a"],
        lambda df: df.filter(pl.col("a") % 3 == 0).with_row_index(),
    ],
)
def test_order_of_joins(
    chain: int, then: Callable[[pl.DataFrame], Any], tmp_path: Path
) -> None:
    check(lambda *dfs: then(CHAINS[chain](*dfs)), *tables(), path=tmp_path)


def test_order_of_a_join_that_is_used_several_times(tmp_path: Path) -> None:
    def program(*dfs: pl.DataFrame) -> list[pl.DataFrame]:
        a, b, c, d = dfs
        joined = a.filter(pl.col("a") % 5 == 0).join(
            b.filter(pl.col("b") % 2 == 0), on="k1"
        )
        out = [
            joined.select(pl.col("a").sum()),
            joined.join(c, on="k2"),
            joined.join(joined.group_by("k3").agg(m=pl.col("a").max()), on="k3"),
            joined,
        ]
        out.append(joined.join(d, on="k3").group_by("k2").len().sort("k2"))
        return out

    expected = program(*tables())
    dfs = [stored(df, tmp_path, str(i)) for i, df in enumerate(tables())]
    for actual, e in zip(program(*dfs), expected, strict=True):
        assert_frame_equal(actual, e)


def test_lazy_plan_of_joins_with_an_open_order(tmp_path: Path) -> None:
    a, b, c, _ = tables()
    expected = a.filter(pl.col("a") % 9 == 0).join(b, on="k1").join(c, on="k2")
    a, b, c = (stored(df, tmp_path, str(i)) for i, df in enumerate((a, b, c)))
    actual = a.filter(pl.col("a") % 9 == 0).join(b, on="k1").join(c, on="k2")
    assert_frame_equal(actual.lazy().collect(), expected)
    assert_frame_equal(actual.clone().lazy().head(9).collect(), expected.head(9))


# Decimals


@pytest.fixture
def prices() -> pl.DataFrame:
    i = np.arange(N)
    return pl.DataFrame({"i": i, "j": i % 11}).select(
        pl.when(pl.col("i") % 13 != 0)
        .then(pl.col("i"))
        .cast(pl.Decimal(12, 2))
        .alias("price"),
        (pl.col("j").cast(pl.Decimal(15, 2)) / 100).cast(pl.Decimal(15, 2)).alias("d"),
        pl.col("i").cast(pl.Decimal(38, 0)).alias("wide"),
        "j",
    )


@pytest.mark.parametrize(
    "f",
    [
        lambda df: df["price"] * (1 - df["d"]),
        lambda df: df["price"] * (1 - df["d"]) * (1 + df["d"]),
        lambda df: df["price"] + df["d"],
        lambda df: 5 - df["price"],
        lambda df: df["price"] - 5,
        lambda df: df["price"] * 3,
        lambda df: df["price"] / 3,
        lambda df: df["price"] / (df["d"] + 1),
        lambda df: df["price"] + df["wide"],
        lambda df: df["price"] * df["j"],
        lambda df: df["price"] + 1.5,
        lambda df: df["price"] + Decimal("1.55"),
        lambda df: df["price"] > 24,
        lambda df: df["price"] > Decimal("24.5"),
        lambda df: df["price"] > 24.5,
        lambda df: df["price"] == df["d"],
        lambda df: df["d"] <= df["price"],
        lambda df: 24 <= df["price"],  # noqa: SIM300
        lambda df: df.filter(df["d"] * 100 > 5),
        lambda df: df.with_columns(v=df["price"] * (1 - df["d"])),
        lambda df: df.with_columns(v=pl.col("price") * (1 - pl.col("d"))),
        lambda df: df.select(pl.col("price") * pl.col("price") * pl.col("price")),
        lambda df: df.select(pl.col("price") * pl.col("j")),
        lambda df: df.select(pl.col("price") - pl.col("wide")),
        lambda df: df.select(-pl.col("price")),
        lambda df: df.select(pl.col("price").cast(pl.Float64) * 2),
        lambda df: pl.DataFrame(
            {
                "sum": [(df["price"] * df["d"]).sum(), df["price"].sum()],
                "max": [df["price"].max(), (df["price"] + 1).max()],
                "min": [df["price"].min(), (df["price"] + 1).min()],
                "count": [df["price"].null_count(), (df["price"] + 1).null_count()],
            }
        ),
        lambda df: pl.DataFrame({"x": [df["price"].mean(), (df["price"] * 2).mean()]}),
        lambda df: pl.DataFrame({"x": [df["price"].std(), (df["price"] * 2).std()]}),
    ],
)
def test_decimals(
    prices: pl.DataFrame, f: Callable[[pl.DataFrame], Any], tmp_path: Path
) -> None:
    check(f, prices, path=tmp_path)


def test_decimals_that_overflow(tmp_path: Path) -> None:
    df = pl.DataFrame({"a": [Decimal(10) ** 19, Decimal(2)]}).select(
        pl.col("a").cast(pl.Decimal(38, 2))
    )
    deferred = stored(df, tmp_path)
    for f in [
        lambda df: df.select(pl.col("a") * pl.col("a")),
        lambda df: df.with_columns(b=pl.col("a") * pl.col("a") * pl.col("a")),
        lambda df: df["a"] * df["a"],
    ]:
        try:
            expected = f(df)
        except PolarsError as e:
            with pytest.raises(type(e)):
                f(deferred)
        else:
            actual = f(deferred)
            if isinstance(expected, pl.Series):
                assert_series_equal(actual, expected)
            else:
                assert_frame_equal(actual, expected)


# Operations on rows


ROWS: dict[str, Callable[[pl.DataFrame], Any]] = {
    "drop_nulls": lambda df: df.select(pl.col("x_null").drop_nulls()),
    "drop_nulls of an expression": lambda df: df.select(
        (pl.col("x_null") * 2).drop_nulls().alias("z")
    ),
    "drop_nulls without nulls": lambda df: df.select(pl.col("i").drop_nulls()),
    "drop_nans": lambda df: df.select(pl.col("x_nan").drop_nans()),
    "drop_nans with nulls": lambda df: df.select(pl.col("x_null").drop_nans()),
    "append": lambda df: df.select(pl.col("x").append(pl.col("y"))),
    "append another type": lambda df: df.select(pl.col("x").append(pl.col("i"))),
    "append with upcast": lambda df: df.select(
        pl.col("i").append(pl.col("small").cast(pl.Int32))
    ),
    "append a value": lambda df: df.select(pl.col("x").append(pl.col("x").max())),
    "append a literal": lambda df: df.select(pl.col("x").append(pl.lit(1.0))),
    "extend_constant": lambda df: df.select(pl.col("x").extend_constant(1.5, 10)),
    "extend_constant null": lambda df: df.select(
        pl.col("i").extend_constant(None, 10).alias("z")
    ),
    "extend_constant text": lambda df: df.select(
        pl.col("text").extend_constant("abc", 2)
    ),
    "extend_constant date": lambda df: df.select(
        pl.col("day").extend_constant(date(2000, 1, 1), 3)
    ),
    "extend_constant 0": lambda df: df.select(pl.col("x").extend_constant(1.5, 0)),
    "explode": lambda df: df.select(pl.col("list").explode()),
    "explode an expression": lambda df: df.select(
        pl.concat_list("x", "x_null").explode().alias("z")
    ),
    "explode empty lists": lambda df: df.select(
        pl.col("list").list.head(pl.col("small")).explode()
    ),
    "explode empty lists away": lambda df: df.select(
        pl.col("list").list.head(pl.col("small")).explode(empty_as_null=False)
    ),
    "list.explode": lambda df: df.select(pl.col("list").list.explode()),
    "arr.explode": lambda df: df.select(pl.concat_arr("x", "x_null").arr.explode()),
    "arr.explode nulls": lambda df: df.select(
        pl.when(pl.col("i") % 3 > 0).then(pl.concat_arr("x", "y")).arr.explode()
    ),
    "arr.explode without nulls": lambda df: df.select(
        pl.when(pl.col("i") % 3 > 0)
        .then(pl.concat_arr("x", "y"))
        .arr.explode(keep_nulls=False)
    ),
    "filter by a pattern": lambda df: df.filter(pl.col("text").str.contains("[1-4]$")),
    "filter by a pattern and more": lambda df: df.filter(
        pl.col("text").str.contains("[1-4]$"), pl.col("x_null") > 0
    ).select("i", "x"),
    "filter by a pattern, twice": lambda df: pl.concat(
        [
            (kept := df.filter(~pl.col("text").str.contains("^1"))).select("i"),
            kept.filter(pl.col("x") > 0).select(pl.col("key").alias("i")),
        ]
    ),
    "filter by a pattern that matches nothing": lambda df: df.filter(
        pl.col("text").str.contains("x+")
    ),
    "filter by a count": lambda df: df.filter(
        pl.col("text").str.count_matches("[0-9]") == 2
    ).filter(pl.col("x") > 0),
    "filter a slice by a pattern": lambda df: df[100:2000].filter(
        pl.col("text").str.contains("[1-4]$")
    ),
    "unique": lambda df: df.select("small").unique(maintain_order=True),
    "unique two": lambda df: df.select("small", "key").unique(maintain_order=True),
    "unique last": lambda df: df.select("small", "key").unique(
        keep="last", maintain_order=True
    ),
    "unique none": lambda df: df.select("key", "code").unique(
        keep="none", maintain_order=True
    ),
    "unique rows": lambda df: df.select("i", "key").unique(maintain_order=True),
    "unique with nulls": lambda df: df.select(
        pl.col("x_null") > 0, pl.col("x_nan").round(0)
    ).unique(maintain_order=True),
    "unique without order": lambda df: (
        df.select("small", "key").unique().sort("small", "key")
    ),
    "DataFrame.explode": lambda df: df.select("i", "list").explode("list"),
    "DataFrame.explode empty": lambda df: df.select(
        "i", pl.col("list").list.head(pl.col("small"))
    ).explode("list"),
    "DataFrame.explode two": lambda df: df.select(
        "i", "list", other=pl.col("list")
    ).explode("list", "other"),
    "explode and filter": lambda df: (
        df.select("i", "list").explode("list").filter(pl.col("list") > 20)
    ),
    "explode and count": lambda df: df.select("i", "list").explode("list")[3:7],
    "unnest": lambda df: df.select("i", "struct").unnest("struct"),
    "unnest and filter": lambda df: (
        df.select("i", "struct").unnest("struct").filter(pl.col("x") > 0)
    ),
    "top_k_by": lambda df: df.select(pl.col("i").top_k_by("x", 20)),
    "bottom_k_by": lambda df: df.select(pl.col("i").bottom_k_by("x", 20)),
    "top_k_by two": lambda df: df.select(
        pl.col("i").top_k_by(["y", "x"], 20, reverse=[True, False])
    ),
    "top_k_by with ties": lambda df: df.select(pl.col("i").top_k_by("small", 20)),
    "top_k_by two with ties": lambda df: df.select(
        pl.col("i").bottom_k_by(["small", "y"], 400)
    ),
    "top_k_by nulls": lambda df: df.select(pl.col("i").bottom_k_by("x_null", 2999)),
    "top_k_by nan": lambda df: df.select(pl.col("i").top_k_by("x_nan", 5)),
    "top_k_by all": lambda df: df.select(pl.col("i").top_k_by("x", 5000)),
    "top_k_by none": lambda df: df.select(pl.col("i").top_k_by("x", 0)),
    "top_k_by an expression": lambda df: df.select(
        (pl.col("i") + 1).top_k_by(pl.col("x") * -1, 5).alias("z")
    ),
    "head": lambda df: df.head(1000).select(pl.col("x").cum_sum()),
    "slice": lambda df: df.slice(500, 1000).filter(pl.col("x") > 0),
    "slice from the end": lambda df: df.slice(-900, 300),
    "slices of computed columns": lambda df: df.with_columns(
        z=pl.col("x").rank()
    ).slice(100, 1000),
}


@pytest.mark.parametrize("name", ROWS)
def test_rows(df: pl.DataFrame, name: str, tmp_path: Path) -> None:
    check(ROWS[name], df, path=tmp_path)


@pytest.mark.parametrize(
    "f",
    [
        lambda s: s.drop_nulls(),
        lambda s: s.drop_nans(),
        lambda s: s.extend_constant(2.5, 3),
        lambda s: s.drop_nulls() + 1,
        lambda s: s.extend_constant(None, 3) * 2,
        lambda s: s.head(900).cum_sum(),
        lambda s: s.slice(100, 900).sort(),
    ],
)
def test_rows_of_a_series(
    df: pl.DataFrame, f: Callable[[pl.Series], pl.Series], tmp_path: Path
) -> None:
    for name in ("x_null", "x_nan"):
        actual = check(lambda df, name=name: f(df[name]), df, path=tmp_path)
        expected = f(df[name])
        assert actual.sum() == pytest.approx(expected.sum(), nan_ok=True)
        assert len(actual.to_list()) == len(expected)


# Evenly spaced values


@pytest.mark.parametrize("closed", ["both", "left", "right", "none"])
@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64])
def test_linear_spaces_like_linear_space(closed: Any, dtype: Any) -> None:
    rows = [
        (0.1, 0.7, 4),
        (3.0, -1.5, 1),
        (2.5, 2.5, 2),
        (1.0, 2.0, 0),
        (-1e30, 1e9, 7),
    ]
    df = pl.DataFrame(rows, schema=["a", "b", "n"], orient="row")
    df = df.with_columns(pl.col("a", "b").cast(dtype))
    actual = df.select(v=pl.linear_spaces("a", "b", "n", closed=closed))["v"]
    for (a, b, n), values in zip(df.rows(), actual, strict=True):
        start, end = (pl.lit(x, dtype=dtype) for x in (a, b))
        expected = pl.linear_space(start, end, n, closed=closed, eager=True)
        assert_series_equal(values, expected, check_names=False, check_exact=True)


# Reversing blocks of rows


REVERSED: dict[str, Callable[[pl.DataFrame], Any]] = {
    "all": lambda df: df.reverse(),
    "one column": lambda df: df.select("list").reverse(),
    "filter": lambda df: df.reverse().filter(pl.col("x") > 0),
    "filter before": lambda df: df.filter(pl.col("x") > 0).reverse(),
    "only one block has rows": lambda df: df.reverse().filter(
        pl.col("i").is_between(1200, 1210)
    ),
    "no rows": lambda df: df.reverse().filter(pl.col("i") < 0),
    "head": lambda df: df.reverse().head(10),
    "tail": lambda df: df.reverse().tail(1700),
    "slice": lambda df: df.reverse()[650:1900],
    "twice": lambda df: df.reverse().reverse(),
    "row index": lambda df: df.reverse().with_row_index("n"),
    "two side by side": lambda df: (
        df.select("i", "x").reverse().hstack(df.select("text", "key").reverse())
    ),
    "with other rows": lambda df: pl.concat([df.reverse(), df, df.reverse()]),
    "group_by": lambda df: (
        df.reverse()
        .group_by("key", maintain_order=True)
        .agg(pl.col("i").first(), last=pl.col("x").last())
    ),
    "select": lambda df: df.select(
        pl.col("i").reverse().alias("x"), pl.col("x").reverse().alias("i")
    ),
    "select the same column twice": lambda df: df.select(
        pl.col("i").reverse(), pl.col("i").reverse().alias("j")
    ),
    "select with others": lambda df: df.select(
        pl.col("i"), pl.col("x").reverse(), pl.col("text").reverse()
    ),
}


@pytest.mark.parametrize("name", REVERSED)
@pytest.mark.parametrize("rows", [100, 1400, 10_000])
def test_reverse_in_blocks(
    df: pl.DataFrame,
    name: str,
    rows: int,
    tmp_path: Path,
    plmonkeypatch: pytest.MonkeyPatch,
) -> None:
    plmonkeypatch.setattr(_deferred, "REVERSED_ROWS", rows)
    check(REVERSED[name], df, path=tmp_path)


@pytest.mark.parametrize("keep", ["any", "first", "last", "none"])
@pytest.mark.parametrize("maintain_order", [False, True])
@pytest.mark.parametrize("n_keys", [10, 50_000, 300_000, 5_000_000])
def test_unique_rows_of_a_large_file(
    keep: Any, maintain_order: bool, n_keys: int, tmp_path: Path
) -> None:
    n = 400_000
    keys = np.random.default_rng(1).integers(0, n_keys, n)
    df = pl.DataFrame({"key": keys, "text": (keys % 7).astype(str)})
    df = df.with_columns(pl.when(pl.col("key") % 5 > 0).then("text").alias("text"))

    def f(df: pl.DataFrame) -> pl.DataFrame:
        df = df.unique(keep=keep, maintain_order=maintain_order)
        return df if maintain_order else df.sort("key", "text")

    check(f, df, path=tmp_path)
    check(f, df.sort("key", "text"), path=tmp_path)


# Merging sorted rows


MERGED: dict[str, Callable[[pl.DataFrame, pl.DataFrame], Any]] = {
    "one key": lambda a, b: a.merge_sorted(b, key="i"),
    "equal keys": lambda a, b: a.sort("key", "i").merge_sorted(
        b.sort("key", "i"), key="key"
    ),
    "maintain_order": lambda a, b: a.merge_sorted(b, key="i", maintain_order=True),
    "two keys": lambda a, b: a.sort("key", "i").merge_sorted(
        b.sort("key", "i"), key=["key", "i"]
    ),
    "nulls first": lambda a, b: a.sort("x_null").merge_sorted(
        b.sort("x_null"), key="x_null"
    ),
    "nan": lambda a, b: a.sort("x_nan", "i").merge_sorted(
        b.sort("x_nan", "i"), key="x_nan"
    ),
    "nan, function": lambda a, b: pl.merge_sorted(
        [a.sort("x_nan", "i"), b.sort("x_nan", "i"), a.sort("x_nan")[:9]], key="x_nan"
    ),
    "floats": lambda a, b: a.sort("x").merge_sorted(b.sort("x"), key="x"),
    "text": lambda a, b: a.sort("text", "i").merge_sorted(
        b.sort("text", "i"), key="text"
    ),
    "itself": lambda a, _: a.merge_sorted(a, key="i"),
    "its rows": lambda a, _: a.merge_sorted(a.gather_every(3), key="i"),
    "functions": lambda a, b: pl.merge_sorted([a, b], key="i"),
    "functions, three": lambda a, b: pl.merge_sorted([a, b, a.head(100)], key="i"),
    "filter": lambda a, b: a.merge_sorted(b, key="i").filter(pl.col("x") > 0),
    "slice": lambda a, b: a.merge_sorted(b, key="i")[2000:3000],
    "aggregate": lambda a, b: a.merge_sorted(b, key="i").select(
        pl.len(), pl.col("i").sum(), is_sorted=pl.col("i").is_sorted()
    ),
    "twice": lambda a, b: a.merge_sorted(b, key="i").merge_sorted(
        b.filter(pl.col("x") > 0), key="i"
    ),
}


@pytest.mark.parametrize("name", MERGED)
def test_merge_sorted(df: pl.DataFrame, name: str, tmp_path: Path) -> None:
    check(MERGED[name], df[::2], df[500:2500:3], path=tmp_path)


def test_merge_sorted_by_nan_in_memory(
    df: pl.DataFrame, plmonkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = (x.sort("x_nan", "i") for x in (df[::2], df[500:2500:3]))
    expected = a.lazy().merge_sorted(b.lazy(), key="x_nan").collect(engine="in-memory")
    # The engine may now read these in parts, as it does with large DataFrames.
    plmonkeypatch.undo()
    plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", "0")
    plmonkeypatch.setenv("PEREG_COMPRESS_MIN_MB", "0")
    assert_frame_equal(a.merge_sorted(b, key="x_nan"), expected)
    assert_frame_equal(pl.merge_sorted([a, b], key="x_nan"), expected)


# Operations that could fail


CAN_FAIL: dict[str, Callable[[pl.DataFrame], Any]] = {
    "from_code_point": lambda df: df.select(pl.col("code").str.from_code_point()),
    "from_code_point, filter": lambda df: df.with_columns(
        c=pl.col("code").str.from_code_point()
    ).filter(pl.col("c") == "a"),
    "hex": lambda df: df.select(
        pl.col("text").str.encode("hex").alias("h")
    ).with_columns(pl.col("h").str.decode("hex")),
    "base64": lambda df: df.select(
        pl.col("text").str.encode("base64").alias("h")
    ).with_columns(pl.col("h").str.decode("base64")),
    "bin hex": lambda df: df.select(
        pl.col("text").cast(pl.Binary).bin.encode("hex").alias("h")
    ).with_columns(pl.col("h").cast(pl.Binary).bin.decode("hex")),
    "to_array": lambda df: df.select("i", pl.col("list").list.to_array(2)),
    "strict cast": lambda df: df.select(pl.col("i").cast(pl.Int16), "x"),
    "strict cast, filter": lambda df: df.with_columns(
        z=pl.col("i").cast(pl.Int16)
    ).filter(pl.col("z") < 50),
}


@pytest.mark.parametrize("name", CAN_FAIL)
def test_operations_that_could_fail(
    df: pl.DataFrame, name: str, tmp_path: Path
) -> None:
    check(CAN_FAIL[name], df, path=tmp_path)


@pytest.mark.parametrize(
    "f",
    [
        lambda df: df.select((pl.col("i") * 1000).str.from_code_point()),
        lambda df: df.select((pl.col("text") + "x").str.decode("hex")),
        lambda df: df.select((pl.col("text") + "=x").str.decode("base64")),
        lambda df: df.select(pl.col("list").list.to_array(3)),
        lambda df: df.select(pl.col("i").cast(pl.Int8)),
        lambda df: df.select(pl.date_ranges("day", pl.col("day"), interval="-1d")),
        lambda df: df.select(pl.int_ranges(0, "small", step=0)),
        lambda df: df.select(pl.concat_arr("x", "i")),
        lambda df: df.select(pl.col("x").reshape((-1, 7))),
        lambda df: df.select(pl.col("x").reshape((10, 10))),
        lambda df: df.select(
            pl.col("x").reshape((-1, 2)), pl.col("y").reshape((-1, 3))
        ),
        lambda df: df.select("x", pl.col("y").reshape((-1, 3)).alias("z")),
        lambda df: df.select(pl.col("x").bin_intervals([3, 1, 2], labels=False)),
        lambda df: df.select(pl.rolling_corr("x", "y", window_size=3, min_samples=5)),
        lambda df: df.select(pl.col("x").ewm_mean_by("i", half_life="-3i")),
        lambda df: df.select(pl.col("text").repeat_by(pl.col("small") - 1)),
    ],
)
def test_operations_that_fail(
    df: pl.DataFrame, f: Callable[[pl.DataFrame], Any], tmp_path: Path
) -> None:
    with pytest.raises(Exception) as expected:
        f(df)
    deferred = stored(df, tmp_path)
    # At once, and not when the result is used.
    with pytest.raises(type(expected.value)) as actual:
        f(deferred)
    assert str(actual.value).split("\n")[0] == str(expected.value).split("\n")[0]


CANNOT_FAIL: dict[str, Callable[[pl.DataFrame], Any]] = {
    "repeat_by": lambda df: df.select(pl.col("x_null").repeat_by(3)),
    "repeat_by 0": lambda df: df.select(pl.col("text").repeat_by(0)),
    "repeat_by column": lambda df: df.select(pl.col("text").repeat_by("small")),
    "int_ranges": lambda df: df.select(pl.int_ranges(0, pl.col("small"))),
    "int_ranges step": lambda df: df.select(
        pl.int_ranges(pl.col("i"), pl.col("i") + 9, step=2, dtype=pl.Int32)
    ),
    "int_ranges columns": lambda df: df.select(pl.int_ranges("small", "key")),
    "int_ranges constant": lambda df: df.select(pl.int_ranges(0, 3)),
    "linear_spaces": lambda df: df.select(pl.linear_spaces("x", "y", 4)),
    "linear_spaces as_array": lambda df: df.select(
        pl.linear_spaces("x", "y", 4, as_array=True)
    ),
    "date_ranges": lambda df: df.select(
        pl.date_ranges("day", pl.col("day") + timedelta(days=3))
    ),
    "date_ranges months": lambda df: df.select(
        pl.date_ranges("day", date(2024, 5, 1), interval="1mo")
    ),
    "datetime_ranges": lambda df: df.select(
        pl.datetime_ranges(
            pl.col("day").cast(pl.Datetime),
            pl.col("day").cast(pl.Datetime) + timedelta(hours=3),
            interval="1h",
        )
    ),
    "datetime_ranges zone": lambda df: df.select(
        pl.datetime_ranges(
            pl.col("day").cast(pl.Datetime),
            datetime(2024, 3, 4),
            interval="1w",
            time_zone="Europe/Paris",
        )
    ),
    "time_ranges": lambda df: df.select(
        pl.time_ranges(
            (pl.col("day").cast(pl.Datetime) + pl.duration(hours="small")).dt.time(),
            time(6),
            interval="1h",
        )
    ),
    "concat_arr": lambda df: df.select(pl.concat_arr("x", "y")),
    "concat_arr nulls": lambda df: df.select(pl.concat_arr("x", "x_null")),
    "concat_list": lambda df: df.select(pl.concat_list("x", "i")),
    "concat_list of lists": lambda df: df.select(pl.concat_list("list", "x_null")),
    "concat_list text": lambda df: df.select(pl.concat_list("text", "i")),
    "pl.list": lambda df: df.select(pl.list("x", "i")),
    "bin_intervals": lambda df: df.select(
        pl.col("x_nan").bin_intervals([-1.0, 0.0, 0.5], labels=False)
    ),
    "bin_intervals of integers": lambda df: df.select(
        pl.col("i").bin_intervals([10, 20, 500], labels=["a", "b", "c", "d"])
    ),
    "bin_intervals number": lambda df: df.select(
        pl.col("x").bin_intervals(7, labels=False)
    ),
    "rolling_corr": lambda df: df.select(pl.rolling_corr("x", "i", window_size=10)),
    "rolling_cov": lambda df: df.select(
        pl.rolling_cov("x", "x_null", window_size=10, min_samples=3)
    ),
    "rolling_corr, slice": lambda df: df.select(
        "i", z=pl.rolling_corr("x", "y", window_size=10)
    ).slice(1000, 500),
    "rolling_corr, filter": lambda df: df.select(
        "i", z=pl.rolling_corr("x", "y", window_size=10)
    ).filter(pl.col("i") % 5 == 0),
    "ewm_mean_by": lambda df: df.select(pl.col("x").ewm_mean_by("i", half_life="3i")),
    "ewm_mean_by, slice": lambda df: df.select(
        pl.col("x_null").ewm_mean_by("i", half_life="3i")
    ).slice(1000, 500),
    "ewm_sum_by without order": lambda df: df.select(
        "i", pl.col("x").ewm_sum_by("key", half_life="2i")
    ).filter(pl.col("i") % 5 == 0),
    "ewm_sum_by days": lambda df: df.select(
        pl.col("x").ewm_sum_by(pl.col("day").cast(pl.Datetime), half_life="1d")
    ),
    "reshape": lambda df: df.select(pl.col("i").reshape((-1, 4))),
    "reshape three": lambda df: df.select(pl.col("x_null").reshape((1000, 3, 1))),
    "reshape two": lambda df: df.select(
        pl.col("x").reshape((-1, 2)), pl.col("text").reshape((-1, 2))
    ),
    "reshape and slice": lambda df: df.select(pl.col("x").reshape((-1, 2)))[700:800],
    "reshape and count": lambda df: df.select(
        pl.col("x").reshape((-1, 3)).alias("z")
    ).with_row_index(),
    "reshape and explode": lambda df: df.select(
        pl.col("x").reshape((-1, 3)).alias("z")
    ).explode("z"),
    "reshape to one": lambda df: df.select(pl.col("x").reshape((-1,))),
    "cast to binary": lambda df: df.select(pl.col("text").cast(pl.Binary)),
    "then": lambda df: (
        df.with_columns(r=pl.int_ranges(0, pl.col("small")))
        .filter(pl.col("r").list.len() > 2)
        .select("i", pl.col("r").list.sum())
    ),
}


@pytest.mark.parametrize("name", CANNOT_FAIL)
def test_operations_that_cannot_fail(
    df: pl.DataFrame, name: str, tmp_path: Path
) -> None:
    check(CANNOT_FAIL[name], df, path=tmp_path)


# Aggregations of groups


AGGREGATIONS = {
    "cov": lambda a, b: pl.cov(a, b),
    "cov ddof": lambda a, b: pl.cov(a, b, ddof=0),
    "cov ddof 3": lambda a, b: pl.cov(a, b, ddof=3),
    "corr": lambda a, b: pl.corr(a, b),
    "entropy": lambda a, b: pl.col(a).abs().entropy(),
    "entropy base": lambda a, b: pl.col(a).abs().entropy(base=2, normalize=False),
    "approx_n_unique": lambda a, b: pl.col(a).approx_n_unique(),
}


@pytest.mark.parametrize("name", AGGREGATIONS)
@pytest.mark.parametrize("n_groups", [1, 7, 900, 2900])
def test_aggregations_of_groups(name: str, n_groups: int) -> None:
    rng = np.random.default_rng(5)
    df = pl.DataFrame(
        {
            "key": rng.integers(0, n_groups, N),
            "x": rng.normal(size=N),
            "y": rng.normal(size=N).round(1),
            "n": rng.integers(-5, 50, N),
            "zero": np.zeros(N),
        }
    ).with_columns(
        x_null=pl.when(pl.col("n") > 5).then("x"),
        y_nan=pl.when(pl.col("n") == 3).then(float("nan")).otherwise("y"),
        none=pl.lit(None, dtype=pl.Float64),
        f32=pl.col("x").cast(pl.Float32),
        g32=pl.col("y").cast(pl.Float32),
        m=pl.col("n") * 3 % 7,
    )
    f = AGGREGATIONS[name]
    pairs = [
        ("x", "y"),
        ("x_null", "y"),
        ("x", "x_null"),
        ("y_nan", "x"),
        ("none", "x"),
        ("f32", "g32"),
        ("n", "m"),
        ("n", "x"),
        ("zero", "x"),
    ]
    aggregations = [f(a, b).alias(f"{a} {b}") for a, b in pairs]
    # One group at a time, by the function of a Series.
    expected = pl.concat(
        group.select(pl.col("key").first(), *aggregations)
        for group in df.partition_by("key", maintain_order=True)
    )
    for by in (df, df.sort("key")):
        actual = by.group_by("key", maintain_order=True).agg(aggregations)
        assert_frame_equal(
            actual, expected if by is df else expected.sort("key"), check_exact=True
        )


# Rows of groups


MOVED = [
    *(lambda e, n=n: e.shift(n) for n in (0, 1, -1, 3, -400, 10**12)),
    *(lambda e, n=n: e.diff(n) for n in (0, 1, -1, 3, 400, -(10**12))),
    lambda e: e.diff(null_behavior="drop").sum(),
    lambda e: e.shift(1, fill_value=None),
    lambda e: e.shift(1) + e,
    lambda e: e.diff().cum_sum(),
    lambda e: e.sort().diff(),
    lambda e: e.head(3).diff().sum(),
    lambda e: e.filter(pl.col("i") % 2 == 0).diff().sum(),
    lambda e: e.gather([0, 0, 0]).shift(1).sum(),
    lambda e: e.gather([0, 0, 0]).diff().sum(),
    lambda e: e.shift(pl.col("i").min() % 3),
    lambda e: e.sum().shift(1),
]


@pytest.mark.parametrize("f", MOVED)
@pytest.mark.parametrize("key", ["key", "i", "small"])
def test_shift_and_diff_of_groups(
    df: pl.DataFrame, f: Callable[[pl.Expr], pl.Expr], key: str, tmp_path: Path
) -> None:
    df = df.head(300 if key == "i" else N).with_columns(
        u8=pl.col("code").cast(pl.UInt8),
        u64=pl.col("i").cast(pl.UInt64),
        f32=pl.col("x").cast(pl.Float32),
    )
    names = ["i", "x_null", "x_nan", "u8", "u64", "f32", "day"]
    exprs = {}
    for name in names:
        try:
            df.head(9).select(f(pl.col(name)))
        except PolarsError:
            # Dates have no sum.
            continue
        exprs[name] = f(pl.col(name))
    assert "x_null" in exprs

    def aggregate(df: pl.DataFrame) -> pl.DataFrame:
        return df.group_by(key, maintain_order=True).agg(
            **{f"{name}_": expr for name, expr in exprs.items()}
        )

    def window(df: pl.DataFrame) -> pl.DataFrame:
        return df.select(
            "i", **{f"{name}_": expr.over(key) for name, expr in exprs.items()}
        )

    expected = pl.concat(
        group.select(
            pl.col(key).first(),
            **{f"{name}_": expr.implode() for name, expr in exprs.items()},
        )
        for group in df.partition_by(key, maintain_order=True)
    )
    actual = check(aggregate, df, path=tmp_path)
    if isinstance(actual.schema["x_null_"], pl.List):
        assert_frame_equal(actual, expected, check_exact=True)
    else:
        assert_frame_equal(actual, expected.explode(pl.exclude(key)), check_exact=True)
    check(window, df, path=tmp_path)
    # Groups that are next to each other.
    check(lambda df: window(df.sort(key, "i")), df, path=tmp_path)


@pytest.mark.parametrize("n", [0, 1, -1, 2, 5, -5])
def test_shift_and_diff_of_lists(df: pl.DataFrame, n: int, tmp_path: Path) -> None:
    lists = df.select(
        "i",
        list=pl.int_ranges(
            pl.col("i") % 7, pl.col("i") % 7 + pl.col("small")
        ).list.eval(pl.element() * 3 % 5),
    ).with_columns(
        null=pl.when(pl.col("i") % 5 != 0).then("list"),
        u8=pl.col("list").cast(pl.List(pl.UInt8)),
        days=pl.col("list").cast(pl.List(pl.Date)),
        array=pl.concat_arr(
            pl.col("i"), pl.col("i") + 1, pl.lit(None, pl.Int64), pl.col("i") * 2
        ),
    )
    lists = lists.with_columns(texts=pl.col("array").cast(pl.Array(pl.String, 4)))

    def f(df: pl.DataFrame) -> pl.DataFrame:
        return df.select(
            "i",
            pl.col("list", "null", "u8", "days").list.diff(n),
            pl.col("array", "texts").arr.shift(n),
        )

    actual = check(f, lists, path=tmp_path)
    assert_frame_equal(f(lists.slice(7, 90)), actual.slice(7, 90))
    for i, row in enumerate(lists.head(60).iter_rows(named=True)):
        for name in ("list", "null", "u8"):
            values = row[name]
            expected = (
                None if values is None else pl.Series(values, dtype=pl.Int64).diff(n)
            )
            value = actual[name][i]
            assert (value is None) == (expected is None)
            if value is not None:
                assert value.to_list() == expected.to_list()
        for name in ("array", "texts"):
            expected = pl.Series(row[name]).shift(n).to_list()
            assert actual[name][i].to_list() == expected


# Small files


def test_small_files_are_read_when_they_are_used(
    tmp_path: Path, plmonkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(7)
    df = pl.DataFrame({"a": rng.normal(size=20_000), "b": np.arange(20_000)})
    path = tmp_path / "small.parquet"
    df.write_parquet(path)
    size = path.stat().st_size
    plmonkeypatch.setattr(_deferred, "MIN_SMALL_SIZE", size // 2)
    plmonkeypatch.setattr(_deferred, "_small_files_size", 0)
    plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", str(10 * size / 1024 / 1024))

    small = pl.read_parquet(path)
    assert small._deferred is not None
    assert small._deferred._contents is None
    assert small["a"].sum() == pytest.approx(df["a"].sum())
    # Then it is read as a whole.
    assert_frame_equal(small.filter(pl.col("b") > 5), df.filter(pl.col("b") > 5))
    assert small["b"].sum() == df["b"].sum()
    assert_frame_equal(small.sort("a"), df.sort("a"))
    assert_frame_equal(small, df)

    for a, b in itertools.product([pl.read_parquet(path), df], repeat=2):
        assert_frame_equal(a.join(b, on="b"), df.join(df, on="b"))
