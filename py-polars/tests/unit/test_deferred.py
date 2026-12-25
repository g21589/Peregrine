"""Tests of `read_parquet` results that are read from the file when they are needed."""

from __future__ import annotations

import copy
import os
import pickle
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import polars as pl
from polars.exceptions import (
    ColumnNotFoundError,
    ComputeError,
    InvalidOperationError,
)
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from polars._typing import JoinStrategy

N = 1000


@pytest.fixture(autouse=True)
def _defer_all_files(plmonkeypatch: pytest.MonkeyPatch) -> None:
    plmonkeypatch.setenv("PEREGRINE_DEFER_MIN_MB", "0")


@pytest.fixture
def df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "a": np.arange(N),
            "b": np.arange(N) * 7 % 10,
            "c": [None if i % 5 == 0 else f"text {i % 13}" for i in range(N)],
            "d": np.arange(N) / 4,
        }
    )


@pytest.fixture
def path(df: pl.DataFrame, tmp_path: Path) -> Path:
    path = tmp_path / "data.parquet"
    df.write_parquet(path, row_group_size=100)
    return path


def is_deferred(df: pl.DataFrame) -> bool:
    return df._deferred is not None


def test_small_and_unsupported_sources_are_read_at_once(
    path: Path, plmonkeypatch: pytest.MonkeyPatch
) -> None:
    assert is_deferred(pl.read_parquet(path))
    assert is_deferred(pl.read_parquet(str(path)))
    assert not is_deferred(pl.read_parquet(path, n_rows=3))
    assert not is_deferred(pl.read_parquet(path.read_bytes()))
    assert not is_deferred(pl.read_parquet(path.parent / "*.parquet"))
    plmonkeypatch.setenv("PEREGRINE_DEFER_MIN_MB", "1")
    assert not is_deferred(pl.read_parquet(path))
    plmonkeypatch.setenv("PEREGRINE_DEFER_MIN_MB", "inf")
    assert not is_deferred(pl.read_parquet(path))


def test_metadata_does_not_read(path: Path, df: pl.DataFrame) -> None:
    deferred = pl.read_parquet(path)
    assert deferred.shape == df.shape
    assert len(deferred) == len(df)
    assert deferred.columns == df.columns
    assert deferred.dtypes == df.dtypes
    assert deferred.schema == df.schema
    assert not deferred.is_empty()
    assert "a" in deferred
    assert deferred.get_column_index("b") == 1
    assert is_deferred(deferred)


def test_columns_argument(path: Path, df: pl.DataFrame) -> None:
    deferred = pl.read_parquet(path, columns=["d", "a"])
    assert is_deferred(deferred)
    assert_frame_equal(deferred, df.select("d", "a"))
    assert_frame_equal(pl.read_parquet(path, columns=[2, 0]), df.select("c", "a"))
    with pytest.raises(ColumnNotFoundError):
        pl.read_parquet(path, columns=["x"])


OPERATIONS: list[Callable[[pl.DataFrame], Any]] = [
    lambda df: df,
    lambda df: df.clone(),
    lambda df: df.select("c", "a"),
    lambda df: df.select(pl.col("a").alias("x"), y="b"),
    lambda df: df[["c", "a"]],
    lambda df: df["c"],
    lambda df: df[3],
    lambda df: df[-7:],
    lambda df: df[::-3],
    lambda df: df[5, "a"],
    lambda df: df[[3, 1], ["a", "b"]],
    lambda df: df.head(3),
    lambda df: df.head(-3),
    lambda df: df.tail(3),
    lambda df: df.tail(0),
    lambda df: df.slice(-5, 3),
    lambda df: df.slice(5, -3),
    lambda df: df.row(4),
    lambda df: df.rows(),
    lambda df: df.drop("b"),
    lambda df: df.rename({"a": "x"}),
    lambda df: df.with_row_index(),
    lambda df: df.with_row_index("i", 5).select("i", "a"),
    lambda df: df.with_columns(x=pl.col("a") * 2, b=pl.col("c").str.len_bytes()),
    lambda df: df.with_columns(x=pl.lit(1)),
    # Both have the same order.
    lambda df: df.select(x=pl.col("b").unique() * 2, y=pl.col("b").unique()),
    lambda df: df.select(
        pl.col("b").replace(
            pl.col("b").value_counts().struct[0], pl.col("b").value_counts().struct[1]
        )
    ),
    lambda df: df.with_columns(x=pl.col("a").sum()),
    lambda df: df.with_columns(x=pl.col("a").sum().over("b")),
    lambda df: df.with_columns(pl.Series("x", range(N))),
    lambda df: df.with_columns(x=pl.col("a").map_elements(str, return_dtype=pl.String)),
    lambda df: df.cast({"a": pl.Float64}),
    lambda df: df.fill_null("x"),
    lambda df: df.filter(pl.col("a") > 500),
    lambda df: df.filter(pl.col("a") > 500, b=3),
    lambda df: df.filter(pl.col("a") > pl.col("a").mean()),
    lambda df: df.filter(a=-1),
    lambda df: df.sort("b", "a", descending=[True, False]),
    lambda df: df.sort("c", "a", nulls_last=True).head(10),
    lambda df: df.group_by("b", maintain_order=True).agg(pl.all().first()),
    lambda df: df.group_by("b").agg(pl.col("d").sum().round(6)).sort("b"),
    lambda df: df.group_by("b").len().sort("b"),
    lambda df: (
        df.sort("d", descending=True)
        .group_by("b", maintain_order=True)
        .agg(pl.col("a").first())
    ),
    lambda df: [(k, g) for k, g in df.group_by("b", maintain_order=True)],
    lambda df: df.partition_by("b"),
    lambda df: df.unique("b", keep="first", maintain_order=True),
    lambda df: df.unpivot(index="a", on=["b", "d"]),
    lambda df: df.pivot("b", index="c", values="a", aggregate_function="sum"),
    lambda df: df.null_count(),
    lambda df: df.sum(),
    lambda df: df.describe(),
    lambda df: df.estimated_size() > 0,
    lambda df: df.to_dict(as_series=False),
    lambda df: df.to_pandas().shape,
    lambda df: df.lazy().filter(pl.col("a") < 5).collect(),
    lambda df: pl.concat([df, df]),
    lambda df: pl.concat([df, df.rename(str.upper)], how="horizontal"),
    lambda df: df.vstack(df.head(3)),
    lambda df: df.hstack([pl.Series("x", range(N))]),
    lambda df: df.equals(df.clone()),
    lambda df: df.sample(10, seed=1),
    lambda df: df.glimpse(return_type="string"),
    lambda df: df.to_init_repr(),
    lambda df: str(df),
    lambda df: df._repr_html_(),
    lambda df: pickle.loads(pickle.dumps(df)),
    lambda df: copy.deepcopy(df),
    lambda df: df.sql("SELECT b, COUNT(*) AS n FROM self GROUP BY b ORDER BY b"),
    lambda df: df.with_columns(x=pl.col("a") + 1).filter(pl.col("x") > 9).height,
    lambda df: df.join(df.head(20), on="b", how="inner"),
    lambda df: df.head(20).join(df, on="b", how="inner"),
    lambda df: df.join(df.select("a", x="d"), on="a", how="left"),
    lambda df: df.join(df, how="cross", on=None).height,
    lambda df: df.head(30).join(df.head(20), how="cross"),
    # Rows with equal keys.
    lambda df: df.sort("b"),
    lambda df: df.sort("c", descending=True, nulls_last=True),
    lambda df: df.sort("c", "b"),
    lambda df: df.sort("b").head(20),
    lambda df: df.sort("c", "b").head(20),
    lambda df: df.sort("c", "b", descending=[True, False])[300:400],
    lambda df: df.sort("c", "b").sort("b"),
    lambda df: df.sort("c", "b").group_by("b", maintain_order=True).agg("a"),
    lambda df: df.sort("c", "b", multithreaded=False),
    lambda df: df.sort(pl.col("c").str.len_chars(), "c"),
    lambda df: df.sort(pl.col("c").cast(pl.Categorical), "b"),
    lambda df: df.sort(pl.concat_list("b"), "c"),
    lambda df: df.sort(pl.when(pl.col("c").is_null()).then(1).otherwise(0), "b"),
    lambda df: df.select(pl.col("a").sort_by("b")),
    lambda df: df.select(pl.col("a").sort_by("c", "b")),
    lambda df: df.with_columns(x=pl.col("a").sort_by("c", "b", descending=True)),
    lambda df: df.sort("c").sort("c", descending=True),
    lambda df: df.sort("c").sort("c", descending=True, nulls_last=True).head(50),
    lambda df: df.sort("b").with_columns(b=-pl.col("b")).sort("b").head(300),
    lambda df: df.sort("b", descending=True).filter(pl.col("a") > 3).sort("b"),
    lambda df: df.with_columns(x=1).sort("x", descending=True),
    lambda df: df.select(pl.col("a").sort_by("b", descending=True)),
    lambda df: df.top_k(20, by="b"),
    lambda df: df.bottom_k(20, by="b"),
    lambda df: df.top_k(20, by=["b", "a"]),
    # Operations that depend on the order of all rows.
    lambda df: df.group_by_dynamic("a", every="100i").agg(pl.col("b").sum()),
    lambda df: df.group_by_dynamic("b", every="2i").agg(pl.col("a").sum()),
    lambda df: df.group_by_dynamic("c", every="2i").agg(pl.len()),
    lambda df: df.group_by_dynamic("a", every="7i", include_boundaries=True).agg(
        pl.col("b"),
        (pl.col("d") / 3).sum(),
        x=pl.col("d").first(),
        y=(pl.col("d") / 3).std(),
    ),
    lambda df: df.group_by_dynamic("a", every="9i", period="18i").agg(
        pl.col("b").sum(), pl.col("d").max()
    ),
    lambda df: df.group_by_dynamic("a", every="9i", period="18i").agg(
        (pl.col("d") / 3).sum()
    ),
    lambda df: df.group_by_dynamic("a", every="9i", group_by="b").agg(pl.len()),
    lambda df: (
        df.with_columns(x=pl.when(pl.col("a") > 5).then("a"))
        .group_by_dynamic("x", every="9i")
        .agg(pl.len())
    ),
    lambda df: df.rolling("a", period="9i").agg((pl.col("d") / 3).sum()),
    lambda df: df.rolling("a", period="9i").agg(pl.col("d").max(), n=pl.len()),
    lambda df: df.rolling("a", period="9i").agg(pl.col("b").sum()),
    lambda df: df.rolling("b", period="2i").agg(pl.col("a").sum()),
    lambda df: df.upsample("a", every="1i"),
    lambda df: df.join_asof(df.select("a", x="d").head(50), on="a"),
    lambda df: df.with_columns(x=pl.col("a").cum_sum().over("b")),
    # User functions get whole columns.
    lambda df: df.select(pl.col("a").map_batches(lambda s: s.head(1))),
    lambda df: df.with_columns(pl.col("a").map_batches(lambda s: s.head(1))),
    lambda df: df.with_columns(x=pl.col("a").map_batches(lambda s: s.max())),
    lambda df: df.map_rows(lambda row: (row[0], row[1])),
    lambda df: df.group_by("b", maintain_order=True).map_groups(lambda g: g.head(2)),
    # Operations that fail.
    lambda df: df.select(pl.col("a").unique(), pl.col("b").unique()),
    lambda df: df.with_columns(pl.col("b").unique()),
    lambda df: df.with_columns(x=pl.col("a") + pl.col("c")),
    lambda df: df.with_columns(x=pl.col("a") == pl.col("c")),
    lambda df: df.filter(pl.col("a")),
    lambda df: df.filter(pl.col("a") > "x"),
    lambda df: df.sort("x"),
    lambda df: df.to_series(9),
    lambda df: df.to_series("a"),  # type: ignore[arg-type]
]


def assert_same(actual: Any, expected: Any) -> None:
    if isinstance(expected, (pl.DataFrame, pl.Series)):
        if isinstance(expected, pl.DataFrame):
            assert actual.shape == expected.shape
            assert actual.schema == expected.schema
        assert str(actual) == str(expected)
        assert actual.equals(expected)
    elif isinstance(expected, list) and expected and isinstance(expected[0], tuple):
        for a, e in zip(actual, expected, strict=True):
            for x, y in zip(a, e, strict=True):
                assert_same(x, y)
    elif isinstance(expected, list):
        for a, e in zip(actual, expected, strict=True):
            assert_same(a, e)
    else:
        assert actual == expected


@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize(
    "prepare",
    [
        lambda df: df,
        lambda df: df.select(pl.all()),
        lambda df: df.with_columns(b=pl.col("b") % 7),
        lambda df: df.with_columns(b=pl.col("a").shift(1).over("b")),
        lambda df: df.filter(pl.col("d") > 1),
        lambda df: df.sort("c", "d"),
        lambda df: df.join(
            pl.DataFrame({"b": [3, 4, 3]}), on="b", how="semi", maintain_order="left"
        ),
    ],
)
def test_same_results(
    path: Path,
    df: pl.DataFrame,
    prepare: Callable[[pl.DataFrame], pl.DataFrame],
    operation: Callable[[pl.DataFrame], Any],
    compress: bool,
    plmonkeypatch: pytest.MonkeyPatch,
) -> None:
    if compress:
        plmonkeypatch.setenv("PEREGRINE_COMPRESS_MIN_MB", "0")

    def run(df: pl.DataFrame) -> Any:
        try:
            return operation(df)
        except Exception as exc:
            return type(exc), str(exc)

    expected = prepare(df)
    deferred = prepare(pl.read_parquet(path))
    assert is_deferred(deferred)
    # The first use, the second use and use after the contents were read differ inside.
    for _ in range(3):
        assert_same(run(deferred), run(expected))
    assert_same(deferred.clone(), expected)
    assert_same(deferred, expected)
    assert_same(run(deferred), run(expected))


@pytest.mark.parametrize("how", ["inner", "left", "right", "semi", "anti"])
@pytest.mark.parametrize("n_other", [10, 3 * N])
@pytest.mark.parametrize("defer_left", [True, False])
def test_join_order(
    path: Path,
    tmp_path: Path,
    df: pl.DataFrame,
    how: JoinStrategy,
    n_other: int,
    defer_left: bool,
) -> None:
    other = pl.DataFrame({"b": np.arange(n_other) * 3 % 12, "x": np.arange(n_other)})
    other.write_parquet(tmp_path / "other.parquet")
    left = pl.read_parquet(path) if defer_left else df
    right = other if defer_left else pl.read_parquet(tmp_path / "other.parquet")

    expected = df.join(other, on="b", how=how)
    joined = left.join(right, on="b", how=how)
    assert is_deferred(joined)
    assert_frame_equal(joined, expected)


def test_operations_that_can_fail_run_at_once(path: Path) -> None:
    df = pl.read_parquet(path)
    with pytest.raises(InvalidOperationError):
        df.with_columns(pl.col("c").cast(pl.Int64))
    with pytest.raises(InvalidOperationError):
        df.filter(pl.col("a").cast(pl.Int8) > 3)
    with pytest.raises(ColumnNotFoundError):
        df.filter(pl.col("x") > 3)
    with pytest.raises(ColumnNotFoundError):
        df["x"]
    with pytest.raises(ComputeError):
        df.join(df, on="b", how="left", validate="1:1")


@pytest.mark.parametrize(
    "predicate",
    [
        pl.col("a") >= 1,
        pl.col("a") > 0.5,
        pl.col("a") > 300,
        pl.col("f") * 2 + 1 > pl.col("a"),
        pl.col("a").is_between(1, 2),
        pl.col("s") == "x",
        pl.col("s").str.starts_with("x") | pl.col("s").is_null(),
        ~pl.col("b"),
        pl.col("date") > date(2020, 1, 1),
        pl.col("time") >= datetime(2020, 1, 1),
        pl.col("time").dt.year() == 2021,
        pl.col("time").is_between(datetime(2020, 1, 1), datetime(2021, 1, 1)),
        pl.col("duration") > timedelta(hours=1),
    ],
)
def test_common_filters_are_deferred(tmp_path: Path, predicate: pl.Expr) -> None:
    df = pl.DataFrame(
        {
            "a": pl.Series([1, 2, None], dtype=pl.Int8),
            "f": [1.0, None, float("nan")],
            "s": ["x", None, "y"],
            "b": [True, None, False],
            "date": [date(2020, 1, 1), None, date(2021, 1, 1)],
            "time": [datetime(2020, 1, 1), None, datetime(2021, 1, 1)],
            "duration": [timedelta(hours=1), None, timedelta(hours=2)],
        }
    )
    path = tmp_path / "data.parquet"
    df.write_parquet(path)
    filtered = pl.read_parquet(path).filter(predicate)
    assert is_deferred(filtered)
    assert_frame_equal(filtered, df.filter(predicate))


def test_unsupported_operations_fail_at_once(tmp_path: Path) -> None:
    path = tmp_path / "data.parquet"
    pl.DataFrame({"duration": [timedelta(hours=2)], "s": ["1h"]}).write_parquet(path)
    df = pl.read_parquet(path)
    with pytest.raises(InvalidOperationError):
        df.filter(pl.col("duration") > "1h")
    with pytest.raises(InvalidOperationError):
        df.select(pl.col("s").cast(pl.Boolean, strict=False))


def test_functions_run_once(path: Path) -> None:
    calls = []

    def function(s: pl.Series) -> pl.Series:
        calls.append(len(s))
        return s + 1

    df = pl.read_parquet(path)
    df = df.with_columns(x=pl.col("a").map_batches(function, return_dtype=pl.Int64))
    assert sum(calls) == N
    assert df["x"].sum() == sum(range(N)) + N
    assert df.filter(pl.col("x") > 5).height == N - 5
    assert sum(calls) == N
    # The other columns are still in the file.
    assert is_deferred(df)


def test_only_new_columns_are_computed(path: Path) -> None:
    df = pl.read_parquet(path)
    for i in range(100):
        df = df.with_columns((pl.col("a") + i).alias(f"x{i % 3}"))
    assert is_deferred(df)
    assert df.columns == ["a", "b", "c", "d", "x0", "x1", "x2"]
    expected = 3 * sum(range(N)) + N * (99 + 97 + 98)
    assert df.select(pl.sum_horizontal(pl.sum("x0", "x1", "x2"))).item() == expected
    assert df.group_by("b").agg(pl.col("x1").sum()).height == 10
    assert is_deferred(df)


def test_only_used_columns_of_results_are_kept(path: Path, df: pl.DataFrame) -> None:
    condition = pl.col("d") > 100
    expected = df.filter(condition)
    result = pl.read_parquet(path).filter(condition)
    assert result.select(pl.sum("a")).equals(expected.select(pl.sum("a")))
    for _ in range(3):
        # New columns are based on those that are kept.
        new = result.with_columns(e=pl.col("a").cum_sum().over("b"), a=pl.col("b"))
        new_expected = expected.with_columns(
            e=pl.col("a").cum_sum().over("b"), a=pl.col("b")
        )
        for _ in range(3):
            assert result["a"].sum() == expected["a"].sum()
            assert result.select(pl.sum("a", "b")).equals(
                expected.select(pl.sum("a", "b"))
            )
            assert result.filter(pl.col("a") > 900).height == 99
            assert (
                new.group_by("b")
                .agg(pl.sum("e"))
                .sort("b")
                .equals(new_expected.group_by("b").agg(pl.sum("e")).sort("b"))
            )
            assert result.height == len(expected)
        assert is_deferred(result)
        assert is_deferred(new)
        assert_frame_equal(new, new_expected)
    lf = result.lazy().select("c", "a")
    assert_frame_equal(
        pickle.loads(pickle.dumps(lf)).collect(), expected.select("c", "a")
    )
    assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    "prepare",
    [
        lambda df: df,
        lambda df: df.filter(pl.col("d") > 1),
        lambda df: df.with_columns(b=pl.col("b") * 2),
        lambda df: df.sort("c"),
    ],
)
def test_many_slices(
    path: Path, df: pl.DataFrame, prepare: Callable[[pl.DataFrame], pl.DataFrame]
) -> None:
    deferred = prepare(pl.read_parquet(path))
    expected = prepare(df)
    for offset in (0, 10, -15, 90, 700, 995, 2000):
        assert_frame_equal(deferred.slice(offset, 20), expected.slice(offset, 20))
        assert_frame_equal(deferred.slice(offset), expected.slice(offset))
        assert_frame_equal(
            deferred.select("b", "a").tail(3), expected.select("b", "a").tail(3)
        )
    for actual, part in zip(
        deferred.iter_slices(7), expected.iter_slices(7), strict=True
    ):
        assert_frame_equal(actual, part)


def test_compressed_results(tmp_path: Path) -> None:
    # Several compressed blocks, the last one not full.
    n = 250_000
    i = pl.int_range(n, eager=True)
    df = pl.DataFrame({"i": i}).with_columns(
        string=pl.when(i % 7 > 0).then(pl.format("value {}", i * 7919 % 1000)),
        long=pl.format("a string that is not stored inline {}", i),
        binary=pl.format("{}", i % 50).cast(pl.Binary),
        float=(i * 7919 % 1000) / 7,
        boolean=pl.when(i % 11 > 0).then(i % 3 == 0),
        date=pl.date(2020, 1, 1) + pl.duration(days=i % 1000),
        time=pl.datetime(2020, 1, 1, time_zone="Asia/Taipei") + pl.duration(minutes=i),
        decimal=(i % 1000).cast(pl.Decimal(10, 2)),
        category=pl.format("{}", i % 20).cast(pl.Categorical),
        enum=pl.format("{}", i % 3).cast(pl.Enum(["2", "1", "0"])),
        list=pl.concat_list(i % 5, i % 3),
        array=pl.concat_arr(i % 5, i % 3),
        struct=pl.struct(x=i % 5, y=pl.format("{}", i % 3)),
        null=pl.lit(None),
    )
    path = tmp_path / "data.parquet"
    df.write_parquet(path, row_group_size=60_000)

    expected = df.filter(pl.col("i") != 5)
    actual = pl.read_parquet(path).filter(pl.col("i") != 5)
    assert is_deferred(actual)
    assert is_deferred(actual.sort("float"))
    # A column at a time, so that they are not computed together.
    for name in ["string", "category", "list", "struct"]:
        assert_frame_equal(
            actual.group_by(name).len().sort("len", name),
            expected.group_by(name).len().sort("len", name),
        )
    for offset, length in [
        (0, 1),
        (98_300, 10),
        (98_303, 98_306),
        (196_607, 3),
        (-5, 3),
    ]:
        assert_frame_equal(
            actual.slice(offset, length).select("i", "long"),
            expected.slice(offset, length).select("i", "long"),
        )
    assert_frame_equal(
        actual.sort("float", descending=True), expected.sort("float", descending=True)
    )
    assert_frame_equal(actual, expected)


def test_in_place_changes(path: Path, df: pl.DataFrame) -> None:
    deferred = pl.read_parquet(path)
    other = deferred.clone()
    deferred.columns = ["w", "x", "y", "z"]
    deferred.insert_column(0, pl.Series("v", range(N)))
    assert deferred.columns == ["v", "w", "x", "y", "z"]
    assert_frame_equal(other, df)

    deferred = pl.read_parquet(path)
    other = deferred.select(pl.all())
    deferred[0, "a"] = -1
    assert deferred["a"][0] == -1
    assert_frame_equal(other, df)

    deferred = pl.read_parquet(path)
    deferred.insert_column(1, pl.col("a").alias("x") + 1)
    assert deferred.columns == ["a", "x", "b", "c", "d"]
    assert deferred["x"].to_list() == list(range(1, N + 1))

    deferred = pl.read_parquet(path)
    deferred[["a", "b"]] = np.zeros((N, 2))
    assert deferred.select("a", "b").sum().row(0) == (0, 0)
    assert_frame_equal(deferred.select("c", "d"), df.select("c", "d"))


def test_file_is_replaced_or_deleted(path: Path, df: pl.DataFrame) -> None:
    deferred = pl.read_parquet(path)
    # Overwrite the file that the data comes from.
    deferred.filter(pl.col("a") < 10).write_parquet(path)
    assert_frame_equal(pl.read_parquet(path), df.head(10))
    assert_frame_equal(deferred, df)

    deferred = pl.read_parquet(path)
    pl.LazyFrame({"x": [1]}).sink_parquet(path)
    assert pl.read_parquet(path).columns == ["x"]
    assert_frame_equal(deferred, df.head(10))

    deferred = pl.read_parquet(path)
    path.unlink()
    assert deferred["x"].to_list() == [1]


@pytest.mark.skipif(os.name == "nt", reason="Windows does not allow this write")
def test_file_is_changed_by_another_program(path: Path) -> None:
    df = pl.read_parquet(path)
    content = path.read_bytes()
    os.utime(path, ns=(1, 1))
    path.write_bytes(b"x" * len(content))
    with pytest.raises(ComputeError, match="a file was changed while a DataFrame"):
        df.filter(pl.col("a") > 5).select("d").sum()


def test_columns_that_are_read_often_stay_in_memory(path: Path) -> None:
    df = pl.read_parquet(path)
    expected = sum(range(N))
    for _ in range(20):
        assert df.select(pl.col("a").sum()).item() == expected
    # The engine does not go back to the file, so it does not notice this.
    os.utime(path, ns=(1, 1))
    assert df.select(pl.col("a").sum()).item() == expected
    assert df.filter(pl.col("a") > 500).select("a").height == N - 501
    with pytest.raises(ComputeError, match="a file was changed while a DataFrame"):
        df.select(pl.col("a").sum(), pl.col("d").sum())


def test_serialize_plan(path: Path, df: pl.DataFrame) -> None:
    lf = pl.read_parquet(path).lazy().filter(pl.col("a") > 5)
    path.unlink()
    assert_frame_equal(
        pickle.loads(pickle.dumps(lf)).collect(), df.filter(pl.col("a") > 5)
    )
