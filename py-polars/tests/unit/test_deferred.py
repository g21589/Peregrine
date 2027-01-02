"""Tests of `read_parquet` results that are read from the file when they are needed."""

from __future__ import annotations

import copy
import gc
import io
import json
import math
import os
import pickle
import shutil
import weakref
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import pereg as pl
import pereg._plr as plr
from pereg import _deferred
from pereg import selectors as cs
from pereg._utils.environment import set_option
from pereg.datatypes.group import (
    FLOAT_DTYPES,
    INTEGER_DTYPES,
    SIGNED_INTEGER_DTYPES,
)
from pereg.exceptions import (
    ColumnNotFoundError,
    ComputeError,
    InvalidOperationError,
    PolarsError,
    ShapeError,
)
from pereg.testing import assert_frame_equal, assert_series_equal

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from pereg._typing import (
        ConcatMethod,
        EngineType,
        JoinStrategy,
        MaintainOrderJoin,
        MemoryCompression,
    )
    from pereg.config import ConfigParameters

N = 1000

IS_LARGE_OPERATION, IS_LARGE = _deferred._is_large_operation, _deferred._is_large


@pytest.fixture(autouse=True)
def _defer_all_files(plmonkeypatch: pytest.MonkeyPatch) -> None:
    plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", "0")
    # The expected results come from DataFrames in memory.
    plmonkeypatch.setattr(_deferred, "_is_large_operation", lambda plan: False)
    plmonkeypatch.setattr(_deferred, "_is_large", lambda df: False)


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


@pytest.fixture(params=["parquet", "arrow"])
def any_path(df: pl.DataFrame, path: Path, request: pytest.FixtureRequest) -> Path:
    if request.param == "parquet":
        return path
    path = path.with_name("data.arrow")
    df.write_ipc(path, record_batch_size=100)
    return path


def read_any(path: Path) -> pl.DataFrame:
    return pl.read_ipc(path) if path.suffix == ".arrow" else pl.read_parquet(path)


def is_deferred(df: pl.DataFrame) -> bool:
    return df._deferred is not None


def test_small_sources_are_read_at_once(
    path: Path, df: pl.DataFrame, plmonkeypatch: pytest.MonkeyPatch
) -> None:
    def read() -> list[pl.DataFrame]:
        return [
            pl.read_parquet(path),
            pl.read_parquet(str(path)),
            # These are read at once, and their contents are kept compressed.
            pl.read_parquet(path, n_rows=3),
            pl.read_parquet(path.read_bytes()),
        ]

    expected = [df, df, df.head(3), df]
    for min_size, deferred in [("0", True), ("1", False), ("inf", False)]:
        plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", min_size)
        frames = read()
        assert [is_deferred(frame) for frame in frames] == [deferred] * 4
        for frame, expected_frame in zip(frames, expected, strict=True):
            assert_frame_equal(frame, expected_frame)


@pytest.mark.parametrize("threshold", ["0", "1", "inf"])
@pytest.mark.parametrize("policy", ["auto", "always", "never"])
def test_memory_compression_on_read(
    path: Path,
    df: pl.DataFrame,
    plmonkeypatch: pytest.MonkeyPatch,
    threshold: str,
    policy: MemoryCompression,
) -> None:
    plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", threshold)
    # A row limit and a byte buffer both require an immediate read. A deferred
    # result here can only be a compressed table, not a plan over the file.
    compressed = policy == "always" or (policy == "auto" and threshold == "0")
    data = path.read_bytes()
    other = "never" if policy == "always" else "always"
    with pl.Config(memory_compression=other):
        rows = pl.read_parquet(path, memory_compression=policy, n_rows=100)
        cols = pl.read_parquet(data, memory_compression=policy, columns=["d", "a"])
        local = pl.read_parquet(path, memory_compression=policy)
        assert is_deferred(rows) == compressed
        assert is_deferred(cols) == compressed
        assert is_deferred(local) == (threshold == "0" or compressed)
        assert is_deferred(pl.read_parquet(data)) == (other == "always")
    assert_frame_equal(rows, df.head(100))
    assert_frame_equal(cols, df.select("d", "a"))
    assert_frame_equal(local, df)


def test_memory_compression_config(
    path: Path, plmonkeypatch: pytest.MonkeyPatch
) -> None:
    plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", "inf")
    with pl.Config(restore_defaults=True):
        assert pl.Config.set_memory_compression("always") is pl.Config
        saved = pl.Config.save()
        with pl.Config(memory_compression="never"):
            assert not is_deferred(pl.read_parquet(path))
            assert not is_deferred(pl.scan_parquet(path).collect(engine="streaming"))
        assert is_deferred(pl.read_parquet(path))
        assert is_deferred(pl.scan_parquet(path).collect(engine="streaming"))
        pl.Config.set_memory_compression(None)
        assert not is_deferred(pl.read_parquet(path))
        pl.Config.load(saved)
        assert is_deferred(pl.read_parquet(path))


def test_invalid_memory_compression(path: Path) -> None:
    with pl.Config(memory_compression="never"):
        with pytest.raises(ValueError, match="memory_compression"):
            pl.Config.set_memory_compression("sometimes")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="memory_compression"):
            pl.read_parquet(path, memory_compression="")  # type: ignore[arg-type]
        assert not is_deferred(pl.read_parquet(path, n_rows=100))


FORMATS: list[ConfigParameters] = [
    {"memory_compression_format": "native"},
    {"memory_compression_format": "parquet"},
    {"memory_compression_algorithm": "uncompressed"},
    {"memory_compression_algorithm": "snappy"},
    {"memory_compression_algorithm": "lz4"},
    {"memory_compression_algorithm": "zstd"},
    {"memory_compression_algorithm": "gzip"},
    {"memory_compression_algorithm": "brotli"},
]


@pytest.mark.parametrize("options", FORMATS, ids=lambda x: "-".join(x.values()))
def test_memory_compression_formats(options: ConfigParameters) -> None:
    n = 20_000
    i = np.arange(n)
    random = np.random.default_rng(0)
    df = pl.DataFrame(
        {
            "row": i,
            "key": i * 7919 % 1009,
            "random": random.integers(-(2**63), 2**63, n, dtype=np.int64),
            "small": (i % 100).astype(np.uint8),
            "price": np.round(random.random(n) * 1000, 2),
            "noise": random.normal(size=n).astype(np.float32),
            "text": [None if j % 11 == 0 else f"text {j % 1013}" for j in range(n)],
            "url": [f"https://example.com/{j * 7919 % 65537}/é" for j in range(n)],
            "flag": [None if j % 7 == 0 else j % 3 == 0 for j in range(n)],
            "constant": [1.5] * n,
            "nulls": pl.Series([None] * n, dtype=pl.Int16),
        }
    ).with_columns(
        pl.col("random").cast(pl.Int128) * 1000 + pl.col("row"),
        special=pl.when(pl.col("row") % 2 == 0).then(-0.0).otherwise(math.nan),
        time=pl.from_epoch(pl.col("row") * 3_600_000_123, time_unit="ns"),
        date=pl.from_epoch(pl.col("key"), time_unit="d"),
        decimal=pl.col("price").cast(pl.Decimal(20, 2)),
        category=pl.col("text").cast(pl.Categorical),
        enum=(pl.col("key") % 3).cast(pl.String).cast(pl.Enum(["0", "1", "2"])),
        list=pl.when(pl.col("row") % 13 > 0).then(pl.concat_list("key", "small")),
        array=pl.concat_arr("noise", "noise"),
        struct=pl.struct("row", "text"),
        binary=pl.col("url").cast(pl.Binary),
    )

    def results(df: pl.DataFrame) -> list[pl.DataFrame]:
        return [
            df,
            df[5_000:5_010],
            df.filter(pl.col("key") == 7),
            df.sort("key", "random"),
            df.group_by("text").agg(pl.len(), pl.all().last()).sort("text"),
            df.join(df.select("row", x="url"), on="row", maintain_order="left"),
            df.with_columns(pl.col("random").cum_max().over("key")),
        ]

    expected = results(df)
    with pl.Config(memory_compression="always", **options):
        kept = pl.read_parquet(_write(df))
        assert is_deferred(kept)
        for result, expected_result in zip(results(kept), expected, strict=True):
            assert_frame_equal(result, expected_result, check_exact=True)
    # A DataFrame keeps its format.
    assert_frame_equal(kept, df, check_exact=True)


def _write(df: pl.DataFrame) -> io.BytesIO:
    file = io.BytesIO()
    df.write_parquet(file)
    file.seek(0)
    return file


def test_memory_compression_format_config() -> None:
    def options() -> tuple[str | None, str | None]:
        state = pl.Config.state()
        return tuple(  # type: ignore[return-value]
            state[f"POLARS_MEMORY_COMPRESSION_{name}"]
            for name in ("FORMAT", "ALGORITHM")
        )

    with pl.Config(restore_defaults=True):
        assert options() == (None, None)
        assert pl.Config.set_memory_compression_format("parquet") is pl.Config
        assert pl.Config.set_memory_compression_algorithm("zstd", level=3) is pl.Config
        assert options() == ("parquet", "zstd:3")
        saved = pl.Config.save()
        with pl.Config(
            memory_compression_format="native", memory_compression_algorithm="snappy"
        ):
            assert options() == ("native", "snappy")
        assert options() == ("parquet", "zstd:3")
        pl.Config.set_memory_compression_format()
        pl.Config.set_memory_compression_algorithm(None)
        assert options() == (None, None)
        pl.Config.load(saved)
        assert options() == ("parquet", "zstd:3")


def test_invalid_memory_compression_format(plmonkeypatch: pytest.MonkeyPatch) -> None:
    set_algorithm: Any = pl.Config.set_memory_compression_algorithm
    with pl.Config():
        with pytest.raises(ValueError, match="must be 'native' or 'parquet'"):
            pl.Config.set_memory_compression_format("arrow")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="must be one of 'uncompressed', 'snappy'"):
            set_algorithm("lzo")
        with pytest.raises(ValueError, match="'zstd' must be from 1 to 22, got 23"):
            set_algorithm("zstd", 23)
        with pytest.raises(ValueError, match="'lz4' has no levels"):
            set_algorithm("lz4", 1)
        with pytest.raises(ValueError, match="needs an algorithm"):
            set_algorithm(None, 1)
        options = json.loads(pl.Config.save())
        for value in ("zstd:0", "zstd:fast", "zstd:", "lzo"):
            options["environment"]["POLARS_MEMORY_COMPRESSION_ALGORITHM"] = value
            with pytest.raises(ValueError, match=r"zstd|algorithm|invalid literal"):
                pl.Config.load(json.dumps(options))
    # The engine reads the variables too, and ignores values that it does not know.
    for name, value in (("FORMAT", "arrow"), ("ALGORITHM", "zstd:23")):
        name = f"POLARS_MEMORY_COMPRESSION_{name}"
        with pl.Config():
            set_option(name, value)
            with pytest.warns(UserWarning, match=name):
                plr.config_reload_env_var(name)


def test_memory_compression_pyarrow(path: Path, df: pl.DataFrame) -> None:
    pytest.importorskip("pyarrow")
    for policy in ("always", "never"):
        result = pl.read_parquet(path, use_pyarrow=True, memory_compression=policy)
        assert is_deferred(result) == (policy == "always")
        assert_frame_equal(result, df)


def test_memory_compression_on_pinned_columns(path: Path) -> None:
    with pl.Config(memory_compression="never"):
        plain = pl.read_parquet(path)
        cached = pl.read_parquet(path, memory_compression="always")
    assert is_deferred(plain)
    assert is_deferred(cached)
    # Each file keeps the policy of its own read, even after leaving the context.
    expected = sum(range(N))
    for _ in range(20):
        for result in (plain, cached):
            assert result.select(pl.col("a").sum()).item() == expected
    os.utime(path, ns=(1, 1))
    assert cached.select(pl.col("a").sum()).item() == expected
    with pytest.raises(ComputeError, match="a file was changed while a DataFrame"):
        plain.select(pl.col("a").sum())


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
    lambda df: df[5:].filter(pl.col("a") % 3 > 0),
    lambda df: df.tail(-3).head(-4).select(pl.col("a", "d").sum(), pl.len()),
    lambda df: df[2:].group_by("b", maintain_order=True).first(),
    lambda df: df[1:].sort("c", "a")[:-1],
    lambda df: pl.concat([df[3:], df[:-3]])[5:-5],
    lambda df: df.shift(2).with_columns(x=pl.col("a").shift(-3)),
    lambda df: df[1:].equals(df.shift(-1)[:-1]),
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
    lambda df: df.with_columns(x=pl.Series(range(N)).sort(descending=True)),
    lambda df: df.with_columns(pl.Series("x", range(N)), y=pl.col("a") + 1),
    lambda df: df.with_columns(pl.Series("x", ["p", None, "q", "p"] * (N // 4))),
    lambda df: df.select(
        "a", x=pl.Series(range(N)).cast(pl.String).cast(pl.Categorical)
    ),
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
    lambda df: df.unique("b", keep="last", maintain_order=True),
    lambda df: df.unique(["b", "c"], keep="none"),
    lambda df: df.unique(pl.col("a") % 3, maintain_order=True),
    lambda df: df.unique([]).height,
    lambda df: df.shift(3),
    lambda df: df.shift(-3),
    lambda df: df.shift(2 * N),
    lambda df: df.shift(1, fill_value=0),
    lambda df: df.reverse(),
    lambda df: df.equals(df.clone()),
    lambda df: df.equals(df.with_columns(pl.col("d") + 1)),
    lambda df: df.equals(df, null_equal=False),
    lambda df: pl.concat([df, df.select(x="a", y="c")], how="horizontal"),
    lambda df: pl.concat([df.select("a"), df.select(x="a").head(3)], how="horizontal"),
    lambda df: pl.concat([df, df], how="horizontal"),
    lambda df: pl.concat([df, df])[N - 3 : N + 3],
    lambda df: pl.concat([df, df, df])[-N - 3 :],
    lambda df: df.group_by("b", maintain_order=True).map_groups(lambda g: g.head(2)),
    lambda df: df.group_by("b", maintain_order=True).map_groups(lambda g: 1 / 0),
    lambda df: df.group_by("b", maintain_order=True).map_groups(
        lambda g: g.select(pl.col("a", "d").sum()) if g["b"][0] else g.select("a")
    ),
    # Compared with aggregates of whole columns.
    lambda df: df.filter(pl.col("a") > pl.col("a").mean()),
    lambda df: df.filter(pl.col("a") >= pl.col("a").max(), pl.col("b") > 1),
    lambda df: df.filter(pl.col("a").max() > 3),
    lambda df: df.filter(pl.col("a") > pl.col("a").mean().over("b")),
    lambda df: df.filter(pl.col("a") == pl.col("a").max().over("c")).head(3),
    lambda df: df.filter(pl.col("a").shift(1).over("b") > 9, pl.col("d") < 3),
    lambda df: df.filter(pl.col("d").rank("dense").over("b") == 2, d=1.0),
    lambda df: df.filter(pl.col("d").rank("ordinal") <= 20).sort("a"),
    lambda df: df.filter(pl.len().over("c") > 2).join(df, on="a", how="semi"),
    lambda df: df.filter(pl.col("a") % 3 == 0).filter(
        pl.col("d").cum_max().over("c") == pl.col("d")
    ),
    lambda df: (
        df.group_by("b", maintain_order=True)
        .agg("d")
        .filter(pl.col("b") == pl.col("b").sort())
    ),
    lambda df: df.filter(pl.col("a") > pl.col("a").max() / 2 - pl.len() / 7),
    lambda df: df.select(pl.col("a").approx_quantile(pl.col("d").mean() / 1000)),
    # Polars does not always add up the parts of `std` in the same order.
    lambda df: df.with_columns(
        ((pl.col("a").mean() - pl.col("a")) / pl.col("a").std()).round(9),
        x=pl.col("a").max(),
    ),
    lambda df: df.with_columns(pl.col("a").clip(pl.col("a").quantile(0.1), 500)),
    lambda df: df.with_columns(pl.col("c").fill_null(pl.col("c").max())),
    lambda df: df.select(((pl.col("a") - pl.col("a").mean()) ** 2).mean().round(6)),
    lambda df: df.select(pl.col("a").max() - pl.col("b"), "c"),
    lambda df: df.with_columns(pl.col("a") - pl.col("x").mean()),
    # Which rows have the same values as others.
    lambda df: df.filter(pl.col("c").is_duplicated()),
    lambda df: df.filter(pl.col("c").is_first_distinct()),
    lambda df: df.filter(~pl.col("a").is_unique()),
    lambda df: df.filter(pl.struct("b", "c").is_last_distinct(), pl.col("a") > 9),
    lambda df: df.with_columns(pl.col("b").is_unique(), x=pl.col("a").is_duplicated()),
    lambda df: df.with_columns(x=pl.col("a").is_first_distinct().sum().over("b")),
    lambda df: df.with_columns(x=pl.col("a").head(3).is_unique().sum()),
    lambda df: df.select((pl.col("a") % 7).is_first_distinct(), pl.col("c")),
    lambda df: df.select(pl.col("c").is_first_distinct().sum()),
    lambda df: df["c"].is_duplicated(),
    lambda df: df.unique("x", maintain_order=True),
    lambda df: df.unpivot(index="a", on=["b", "d"]),
    lambda df: df.pivot("b", index="c", values="a", aggregate_function="sum"),
    lambda df: df.null_count(),
    lambda df: df.sum(),
    # The last digits of floats depend on how the data is split.
    lambda df: df.describe().with_columns(pl.selectors.float().round(9)),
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
    lambda df: df.join(df.filter(pl.col("b") > 4), on="a", how="left"),
    lambda df: df.join(df.group_by("b").agg(x=pl.len()), on="b", how="left").filter(
        pl.col("x") > pl.col("a").min()
    ),
    lambda df: df.join(
        df.select(x="a", y="d", z="c")[::2], left_on="a", right_on="x", how="left"
    ).with_columns(y=pl.col("y").rank(), b=pl.col("b") + 1),
    lambda df: df.join(
        df.select("b", x="d").head(30), on="b", how="left", coalesce=False
    ).with_columns(y=pl.col("x").rank()),
    lambda df: df.join(df.head(7), on=["a", "c"], how="left", nulls_equal=True)[1:],
    lambda df: df.update(df.select("a", d=pl.col("d") + 1).head(40), on="a"),
    lambda df: df.update(df.select("b", d=pl.col("d") + 1).head(3), on="b"),
    lambda df: df.update(df.select("a", "c").head(40), on="a", include_nulls=True),
    lambda df: df.join(df, how="cross", on=None).height,
    lambda df: df.head(30).join(df.head(20), how="cross"),
    # Operations that take rows, columns or groups out of a DataFrame.
    lambda df: df[[3, 1, 1, -1]],
    lambda df: df[pl.Series([3, None, 1])],
    lambda df: df[[3, N]],
    lambda df: df.gather([7, 2]),
    lambda df: df.sample(fraction=0.3, seed=2, shuffle=True),
    lambda df: df.sample(fraction=2.5, seed=3, with_replacement=True),
    lambda df: df.sample(2 * N, seed=1),
    lambda df: [df.row(i) for i in (0, -1, 5)],
    lambda df: df.row(3, named=True),
    lambda df: df.row(5 * N),
    lambda df: [df.item(2, "c"), df.item(-1, 0)],
    lambda df: df.item(1, "x"),
    lambda df: df.item(5 * N, "a"),
    lambda df: list(df.iter_slices(150)),
    lambda df: list(df.iter_rows(buffer_size=40)),
    lambda df: [df["a"][i] for i in range(20)],
    lambda df: df.clone().insert_column(1, pl.Series("x", range(df.height))),
    lambda df: df.clone().insert_column(-1, pl.Series("x", range(df.height))),
    lambda df: df.clone().insert_column(0, pl.Series("a", range(df.height))),
    lambda df: df.clone().insert_column(0, pl.Series("x", [1, 2])),
    lambda df: df.clone().replace_column(1, pl.Series("new", range(df.height))),
    lambda df: df.clone().replace_column(0, pl.Series("x", [1, 2])),
    lambda df: df.hstack([pl.Series("x", range(df.height))] * 2),
    lambda df: df.hstack(df.select(x="a", y="c")),
    lambda df: df.clone().hstack([pl.Series("x", range(df.height))], in_place=True),
    lambda df: [(new := df.clone()).drop_in_place("b"), new],
    lambda df: df.clone().drop_in_place("x"),
    lambda df: df.n_unique(),
    lambda df: df.n_unique("b"),
    lambda df: df.n_unique(["b", "c"]),
    lambda df: df.n_unique([pl.col("a") % 3, "c"]),
    lambda df: df.n_unique([]),
    lambda df: df.is_duplicated(),
    lambda df: df.select("b", "c").is_duplicated(),
    lambda df: df.select("b", "c").is_unique(),
    lambda df: df.unpivot(index="c", variable_name="v", value_name="w"),
    lambda df: df.unpivot(on=["a", "d"]),
    lambda df: df.unpivot(on=[], index="a"),
    lambda df: df.unpivot(on=["a", "c"], index="b"),
    lambda df: df.unpivot(on="x"),
    lambda df: df.to_dummies("b"),
    lambda df: df.to_dummies(["b", "c"], separator="-", drop_first=True),
    lambda df: df.to_dummies("c", drop_nulls=True),
    lambda df: df.select(pl.col("d").round(-1)).to_dummies(),
    lambda df: list(df.partition_by("b", "c", as_dict=True).items()),
    lambda df: df.partition_by("c", include_key=False),
    lambda df: df.partition_by("x"),
    lambda df: list(df.group_by("c", pl.col("a") % 3, maintain_order=True)),
    lambda df: list(df.group_by(x=pl.col("d") > 100, maintain_order=True)),
    lambda df: list(df.group_by(pl.col("b", "c"), maintain_order=True)),
    lambda df: list(df.group_by("none")),
    # Values that need whole columns.
    lambda df: df.select(pl.all().n_unique()),
    lambda df: df.select(
        pl.col("a").median(),
        pl.col("b").sum(),
        pl.col("c").n_unique(),
        x=pl.col("a").quantile(0.3),
        y=pl.col("a").max() - pl.col("d").median(),
        z=pl.col("d").implode().list.len(),
        n=pl.len(),
    ),
    lambda df: df.select(pl.col("a").median(), pl.col("b").n_unique(), pl.col("c")),
    lambda df: df.select(pl.col("a").median(), pl.col("c").n_unique() + pl.col("c")),
    lambda df: df.lazy().select(pl.col("a", "b", "d").median()).collect(),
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
    lambda df: df.sort("d", "a").join_asof(
        df.select("d", "b", x="a")[5::3], on="d", by="b", strategy="nearest"
    ),
    lambda df: df.with_columns(x=pl.col("a").cum_sum()).join_asof(
        df.select("a", x="d"), on="a", tolerance=3
    ),
    lambda df: df.with_columns(x=pl.col("a").cum_sum().over("b")),
    lambda df: df.with_columns(x=pl.col("a").cum_sum().over("c"), b="a"),
    lambda df: df.with_columns(
        x=pl.col("a").shift(1).over("c", order_by="d"), y=pl.col("d").rank().over("b")
    ),
    lambda df: df.select("c", x=pl.col("c").shift(1).over("b"), y=pl.col("a").diff()),
    lambda df: df.select(pl.col("a").rank().over("c") + pl.col("a"), "d"),
    lambda df: df.select(pl.col("d").rolling_mean(2).over("b", "c")).sum(),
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
        lambda df: df.with_columns(e="a").join(
            pl.DataFrame({"e": range(500), "x": range(500)}), on="e", how="left"
        ),
        lambda df: df.join(
            pl.DataFrame({"b": [3, 4, 3]}), on="b", how="semi", maintain_order="left"
        ),
        lambda df: pl.concat([df, df.filter(pl.col("d") > 1), df]),
        lambda df: pl.concat(
            [
                pl.DataFrame({"a": [5], "b": [6], "c": ["x"], "d": [1.5]}),
                df.with_columns(pl.col("b") % 7),
                df.clear(),
            ]
        ),
        # These run at once, and keep a compressed result.
        lambda df: df.filter(pl.col("c").str.contains("1") | pl.col("b").is_in([2, 5])),
        lambda df: (
            df.filter(pl.col("a") % 3 > 0)
            .with_columns(x=pl.col("a").shift(1), b=pl.col("b").rank().cast(pl.Int64))
            .rename({"x": "a", "a": "x"})
            .with_columns(y=pl.col("c").str.slice(2), d=pl.col("d").round(1))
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
        plmonkeypatch.setenv("PEREG_COMPRESS_MIN_MB", "0")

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


@pytest.mark.parametrize(
    "operation",
    [
        lambda df: df.sample(fraction=0.5),
        lambda df: df[[5, 3]],
        lambda df: [df.row(5), df.item(3, "a")],
        lambda df: df.insert_column(1, pl.Series("x", range(N))),
        lambda df: df.replace_column(1, pl.Series("x", range(N))),
        lambda df: df.hstack([pl.Series("x", range(N))]),
        lambda df: df.drop_in_place("a"),
        lambda df: df.estimated_size(),
        lambda df: df.n_unique("b"),
        lambda df: df.is_duplicated(),
        lambda df: df.unique("b"),
        lambda df: df.unique(),
        lambda df: df.unpivot(on=["a", "b"], index="c"),
        lambda df: df.to_dummies("c"),
        lambda df: df.partition_by("b"),
        lambda df: list(df.group_by("b")),
        lambda df: list(df.iter_slices(10)),
        lambda df: list(df.iter_rows()),
        lambda df: df.describe(),
        lambda df: df.equals(df.with_columns(pl.col("a") + 0)),
        lambda df: df.shift(1)["a"],
        lambda df: df[1:]["a"],
        lambda df: df.group_by("b").map_groups(lambda group: group.head(1)),
    ],
)
def test_contents_are_not_kept(
    path: Path,
    operation: Callable[[pl.DataFrame], Any],
    plmonkeypatch: pytest.MonkeyPatch,
) -> None:
    plmonkeypatch.setattr(_deferred, "WINDOW_SIZE", 3000)
    df = pl.read_parquet(path)
    operation(df)
    assert df._deferred is not None
    assert df._deferred._contents is None


def test_windows(
    path: Path, df: pl.DataFrame, plmonkeypatch: pytest.MonkeyPatch
) -> None:
    # About a hundred rows.
    plmonkeypatch.setattr(_deferred, "WINDOW_SIZE", 4000)
    offsets = [*range(0, N + 30, 7), *range(N, -N - 30, -11), -3 * N, 3 * N]
    deferred = pl.read_parquet(path)
    for offset in offsets:
        assert_frame_equal(deferred.slice(offset, 20), df.slice(offset, 20))
    assert deferred._deferred is not None
    assert deferred._deferred._contents is None

    # Slices from anywhere.
    for offset in np.random.default_rng(1).integers(-N, N, size=200).tolist():
        assert_frame_equal(deferred.slice(offset, 20), df.slice(offset, 20))
    assert deferred._deferred._contents is not None


@pytest.mark.parametrize("max_part_size", [0, 3000, 10_000])
def test_parts(
    path: Path,
    df: pl.DataFrame,
    plmonkeypatch: pytest.MonkeyPatch,
    max_part_size: int,
) -> None:
    plmonkeypatch.setattr(_deferred, "WINDOW_SIZE", 3000)
    plmonkeypatch.setattr(_deferred, "MAX_PART_SIZE", max_part_size)
    operations = [
        lambda part: part,
        lambda part: part["a"],
        lambda part: part["a"].sum(),
        lambda part: part.filter(pl.col("a") > 3),
        lambda part: part.group_by("a", maintain_order=True).agg(pl.all()),
        lambda part: part.slice(1, 2),
        lambda part: part.rechunk().n_chunks("all"),
        lambda part: part.with_columns(x=pl.col("a").cum_sum()),
        lambda part: part.is_unique(),
        lambda part: part.select(pl.col("a") % 2).is_duplicated(),
        lambda part: part.rows(),
        lambda part: part.columns,
        lambda part: (part.estimated_size() > 0) == (part.height > 0),
    ]
    for by, include_key in [("b", True), ("c", False)]:
        expected = df.partition_by(by, include_key=include_key)
        parts = pl.read_parquet(path).partition_by(by, include_key=include_key)
        assert all(is_deferred(part) for part in parts)
        assert [part.height for part in parts] == [part.height for part in expected]
        order = np.random.default_rng(1).integers(0, len(parts), size=100).tolist()
        for i in [*range(len(parts)), *order]:
            for operation in operations:
                actual = operation(parts[i])
                if isinstance(actual, pl.DataFrame):
                    assert_frame_equal(actual, operation(expected[i]))
                elif isinstance(actual, pl.Series):
                    assert_series_equal(actual, operation(expected[i]))
                else:
                    assert actual == operation(expected[i])

    as_dict = pl.read_parquet(path).partition_by("b", "c", as_dict=True)
    assert list(as_dict) == list(df.partition_by("b", "c", as_dict=True))
    with pytest.raises(ValueError, match="cannot use `partition_by`"):
        pl.read_parquet(path).partition_by(
            "b", maintain_order=False, include_key=False, as_dict=True
        )


@pytest.fixture(params=[1000, 250_000])
def groups_df(request: pytest.FixtureRequest) -> pl.DataFrame:
    # The larger one has several blocks when it is compressed.
    n = request.param
    i = pl.int_range(n, eager=True).alias("id")
    text = pl.format("a longer text with number {}", i * 17 % 1000).alias("text")
    x = pl.Series("x", np.random.default_rng(3).normal(size=n))
    return (
        i.to_frame()
        .with_columns(
            x,
            pl.when(i % 9 > 0).then(text),
            k=(i * 7919 % 13).cast(pl.Int32),
            price=(x.abs() * 1000).round(2),
            short=pl.when(i % 7 > 0).then(pl.format("key {}", i % 5)),
            f=pl.when(i % 11 == 0)
            .then(math.nan)
            .when(i % 3 == 0)
            .then(-0.0)
            .otherwise((i % 4) / 2),
            flag=pl.when(i % 10 < 9).then(i % 3 == 0),
            small=(i % 200).cast(pl.UInt8),
            time=i.cast(pl.Datetime("us")),
            decimal=(i % 1000).cast(pl.Decimal(10, 2)),
            wide=(i.cast(pl.String) + "0" * 25).cast(pl.Int128),
            half=(x * 100).cast(pl.Float16),
            unsigned=i.cast(pl.UInt64) * (7 * 10**13),
            zoned=i.cast(pl.Datetime("ms", "Asia/Taipei")),
            enum=pl.when(i % 3 < 2)
            .then((i % 2).cast(pl.String).replace_strict({"0": "u", "1": "v"}))
            .cast(pl.Enum(["u", "v"])),
            category=pl.format("c{}", i % 17).cast(pl.Categorical),
            binary=(i % 50).cast(pl.String).cast(pl.Binary),
            list=pl.when(i % 5 > 0).then(pl.int_ranges(0, i % 4)),
            struct=pl.struct(p=i, q=(i % 3).cast(pl.String)),
            null=pl.lit(None),
        )
        .with_columns(
            # These names have a meaning in expressions.
            i.alias("^x$"),
            (i % 2).alias("*"),
        )
    )


GROUP_OPERATIONS: dict[str, Callable[[pl.DataFrame], Any]] = {
    "clone": lambda g: g.clone(),
    "schema": lambda g: (g.schema, g.shape, len(g)),
    "series": lambda g: [g[name] for name in g.columns],
    "get_columns": lambda g: g.get_columns(),
    "slices": lambda g: [g.head(3), g.tail(2), g[1:4], g[::2], g.slice(-2, 1), g[N:]],
    "rows": lambda g: (g.head(20).rows(), g.row(-1)),
    "sums": lambda g: (g["x"].sum(), g["price"].mean(), g["x"].std()),
    "filter": lambda g: g.filter(pl.col("x") > 0),
    "filter by series": lambda g: g.filter(g["x"] > 0),
    # The last digit of a sum of floats would vary from run to run in Polars too.
    "select": lambda g: g.select(
        pl.col("x").max(), pl.col("id").sum(), pl.col("text").first(), pl.len()
    ),
    "select all": lambda g: g.select(pl.all().last()),
    "with_columns": lambda g: g.with_columns(y=pl.col("x").cum_sum()),
    "sort": lambda g: g.sort("x", descending=True),
    "group_by": lambda g: g.group_by("small", maintain_order=True).agg(
        pl.col("x").sum(), pl.col("text").n_unique()
    ),
    "groups": lambda g: [
        value
        for _, h in g.head(500).group_by("small", maintain_order=True)
        for value in (h["x"].sum(), h.head(1))
    ],
    "join": lambda g: g.select("id", "x").join(
        g.select("id", "price"), on="id", maintain_order="left"
    ),
    "lazy": lambda g: g.lazy().filter(pl.col("x") > 0).select("id", "text").collect(),
    "in place": lambda g: (
        g.clone()
        .insert_column(0, g["x"].alias("new"))
        .extend(g.with_columns(pl.col("x").alias("new")).select("new", *g.columns))
    ),
    "vstack": lambda g: g.vstack(g),
    "partition_by": lambda g: g.partition_by("flag", maintain_order=True),
    "pickle": lambda g: pickle.loads(pickle.dumps(g)),
    "arrow": lambda g: pl.from_arrow(g.select("x", "text", "list").to_arrow()),
    "missing column": lambda g: g.select("missing"),
    "missing series": lambda g: g["missing"],
}


GROUP_KEYS: dict[str, list[Any]] = {
    "integer": ["k"],
    "string": ["short"],
    "two": ["k", "short"],
    "float": ["f"],
    "expression": [pl.col("id") % 3],
    "expression and boolean": [pl.col("id") // 400, "flag"],
    "categorical": ["category"],
    "enum": ["enum"],
    "binary": ["binary"],
    "null": ["null"],
    "small integer": ["small"],
    "list": ["list"],
    "struct": [pl.struct("k", "flag")],
}


def result_or_error(operation: Callable[[pl.DataFrame], Any], df: pl.DataFrame) -> Any:
    try:
        return operation(df)
    except PolarsError as error:
        return type(error), str(error)


def assert_same_result(actual: Any, expected: Any) -> None:
    if isinstance(expected, pl.DataFrame):
        assert_frame_equal(actual, expected, check_exact=True)
    elif isinstance(expected, pl.Series):
        assert_series_equal(actual, expected, check_exact=True)
        assert actual.flags == expected.flags
        assert expected.dtype == pl.Null or actual.n_chunks() == expected.n_chunks()
    elif isinstance(expected, list):
        for value, other in zip(actual, expected, strict=True):
            assert_same_result(value, other)
    else:
        assert str(actual) == str(expected)


@pytest.mark.parametrize("min_compressed", ["0", "16"])
@pytest.mark.parametrize("keys", GROUP_KEYS)
def test_groups(
    tmp_path: Path,
    groups_df: pl.DataFrame,
    plmonkeypatch: pytest.MonkeyPatch,
    keys: str,
    min_compressed: str,
) -> None:
    by = GROUP_KEYS[keys]
    # Sums of larger groups add up in another order.
    plmonkeypatch.setattr(_deferred, "MAX_PART_SIZE", 2**30)
    plmonkeypatch.setenv("PEREG_COMPRESS_MIN_MB", min_compressed)
    path = tmp_path / "data.parquet"
    groups_df.write_parquet(path, row_group_size=len(groups_df) // 5)
    actual = list(pl.read_parquet(path).group_by(by, maintain_order=True))
    expected = list(groups_df.group_by(by, maintain_order=True))
    assert str([key for key, _ in actual]) == str([key for key, _ in expected])
    assert all(is_deferred(group) for _, group in actual)

    # In any order, with several uses of the same group.
    n = len(expected)
    for operation in GROUP_OPERATIONS.values():
        for i in dict.fromkeys([0, 1 % n, 2 % n, n - 1, n // 2, 0]):
            # Some operations read all columns into memory.
            group = actual[i][1].clone()
            assert is_deferred(group)
            result = result_or_error(operation, group)
            assert_same_result(result, result_or_error(operation, expected[i][1]))

    # One group after another.
    deferred = pl.read_parquet(path).group_by(by, maintain_order=True)
    for (_, group), (_, other) in zip(deferred, expected, strict=True):
        assert_same_result(
            GROUP_OPERATIONS["sums"](group), GROUP_OPERATIONS["sums"](other)
        )
        assert_same_result(group.filter(pl.col("x") > 1), other.filter(pl.col("x") > 1))

    for step in (1, 2, -1):
        result = pl.concat([group for _, group in actual[::step]])
        df = pl.concat([group for _, group in expected[::step]])
        assert_same_result(result["x"].sum(), df["x"].sum())
        for name in df.columns:
            assert_same_result(result[name], df[name])


def test_groups_in_parquet_format(
    tmp_path: Path, groups_df: pl.DataFrame, plmonkeypatch: pytest.MonkeyPatch
) -> None:
    # Rows of this format cannot be read one by one, so groups get a copy of theirs.
    with pl.Config(memory_compression_format="parquet"):
        test_groups(tmp_path, groups_df, plmonkeypatch, "expression", "0")


def test_groups_do_not_take_memory(tmp_path: Path) -> None:
    # Reading a column of all groups at once would need 8 MB.
    path = tmp_path / "data.parquet"
    i = pl.int_range(1_000_000, eager=True)
    df = pl.DataFrame({"k": i % 10, "x": i.shuffle(1), "y": i.shuffle(2)})
    df.write_parquet(path)
    groups = [group for _, group in pl.read_parquet(path).group_by("k")]
    results = [group.head(1) for group in groups]
    for group in groups:
        assert group["x"].sum() > 0
        assert group.filter(pl.col("y") > 5).height > 0
        assert group.get_columns()[1].len() == 100_000
        assert is_deferred(group)
    # A few rows do not keep the others.
    assert sum(result.estimated_size() for result in results) == 10 * 3 * 8


def test_groups_in_threads(tmp_path: Path, groups_df: pl.DataFrame) -> None:
    path = tmp_path / "data.parquet"
    groups_df.write_parquet(path)
    groups = pl.read_parquet(path).partition_by("k", "short")
    expected = groups_df.partition_by("k", "short")

    def check(i: int) -> None:
        group, other = groups[i % len(groups)], expected[i % len(groups)]
        assert group["x"].sum() == other["x"].sum()
        assert_frame_equal(group.filter(pl.col("x") > 1), other.filter(pl.col("x") > 1))

    with ThreadPoolExecutor(8) as executor:
        list(executor.map(check, range(400)))


def test_groups_of_changed_frames(path: Path, df: pl.DataFrame) -> None:
    def results(df: pl.DataFrame) -> list[Any]:
        frames = [
            df,
            df.filter(pl.col("a") % 3 > 0),
            df.with_columns(a=pl.col("d") + 1, new=pl.col("c")),
            df.sort("b", "c"),
            df[100:900],
            pl.concat([df, df[:10]]),
            df.rename({"b": "a", "a": "b"}).with_columns(b=pl.col("a") % 4),
        ]
        output = []
        for frame in frames:
            for key, group in frame.group_by("b", maintain_order=True):
                output += [str(key), group["a"].sum(), group.sort("d", "a"), group["c"]]
        return output

    assert_same_result(results(pl.read_parquet(path)), results(df))


@pytest.mark.parametrize("n_groups", [255, 256, 65_536])
def test_numbers_of_groups(tmp_path: Path, n_groups: int) -> None:
    i = pl.int_range(200_000, eager=True)
    df = pl.DataFrame({"k": i * 7919 % n_groups, "x": i})
    df.write_parquet(tmp_path / "data.parquet")
    deferred = pl.read_parquet(tmp_path / "data.parquet")
    heights = {}
    for (key,), group in deferred.group_by("k", maintain_order=True):
        heights[key] = group.height
        if key % 5000 == 0:
            assert_frame_equal(group, df.filter(pl.col("k") == key))
    assert len(heights) == n_groups
    lengths = df.group_by("k", maintain_order=True).len()
    assert list(heights.items()) == lengths.rows()


@pytest.mark.parametrize("max_part_size", [0, 2**30])
@pytest.mark.parametrize("by", [["k"], ["t"], ["flag"], ["m"], ["k", "flag"]])
@pytest.mark.parametrize("sort_by", ["i", "k", "t", "flag", "m", "enum", None])
@pytest.mark.parametrize("descending", [True, False])
def test_flags_of_groups(
    tmp_path: Path,
    plmonkeypatch: pytest.MonkeyPatch,
    max_part_size: int,
    by: list[str],
    sort_by: str | None,
    descending: bool,
) -> None:
    plmonkeypatch.setattr(_deferred, "MAX_PART_SIZE", max_part_size)
    i = pl.int_range(2000, eager=True).alias("i")
    keys = i.to_frame().select(
        "i",
        k=i * 7 % 13,
        t=(i * 7 % 11 + 100).cast(pl.String),
        flag=i % 3 == 0,
        m=pl.when(i % 3 > 0).then(i % 7),
        enum=(i % 2).cast(pl.String).cast(pl.Enum(["0", "1"])),
    )
    keys.write_parquet(tmp_path / "data.parquet")
    # Files are read without flags.
    keys = pl.DataFrame(keys.to_dict(as_series=False), schema=keys.schema)

    def flags(group: pl.DataFrame) -> list[Any]:
        rows = [group, group[2:9]]
        # An operation of the engine, and one that reads a column.
        rows.append(group.filter(pl.col("i") > 500))
        flags = [[(s.name, s.flags) for s in df.get_columns()] for df in rows]
        last = group.select(pl.all().arg_max()).row(0)
        return [group["i"].to_list(), flags, group["k"].flags, last]

    def flags_of_groups(df: pl.DataFrame) -> dict[str, Any]:
        if sort_by is not None:
            df = df.sort(sort_by, descending=descending, maintain_order=True)
        mapped = []

        def add(group: pl.DataFrame) -> pl.DataFrame:
            mapped.append(flags(group))
            return group

        df.group_by(by, maintain_order=True).map_groups(add)
        return {
            "partition_by": [flags(group) for group in df.partition_by(by)],
            "loop": [flags(g) for _, g in df.group_by(by, maintain_order=True)],
            "map_groups": mapped,
        }

    actual = flags_of_groups(pl.read_parquet(tmp_path / "data.parquet"))
    expected = flags_of_groups(keys)
    for way, groups in expected.items():
        assert actual[way] == groups, way


@pytest.mark.parametrize("max_part_size", [0, 2**30])
def test_flags_of_groups_that_are_set(
    tmp_path: Path, plmonkeypatch: pytest.MonkeyPatch, max_part_size: int
) -> None:
    # Whether these columns are flagged is only known once they are read.
    plmonkeypatch.setattr(_deferred, "MAX_PART_SIZE", max_part_size)
    i = pl.int_range(200_000, eager=True)
    df = pl.DataFrame({"i": i, "k": i * 7 % 13, "x": -i // 9, "y": i % 1000})
    df.write_parquet(tmp_path / "data.parquet", row_group_size=30_000)
    deferred = pl.read_parquet(tmp_path / "data.parquet").with_columns(
        pl.col("i").set_sorted(), pl.col("x").set_sorted(descending=True)
    )
    for group in deferred.partition_by("k"):
        assert group["i"].flags["SORTED_ASC"]
        assert group["x"].flags["SORTED_DESC"]
        assert not any(group["y"].flags.values())
        assert group["x"].arg_min() == group.height - 1
    for _, group in deferred.group_by("k"):
        assert not any(group["i"].flags.values())


def test_zeros_as_keys_of_parts(tmp_path: Path) -> None:
    df = pl.DataFrame({"f": [-0.0, 1.0, 0.0, 1.0]})
    df.write_parquet(tmp_path / "data.parquet")
    deferred = pl.read_parquet(tmp_path / "data.parquet")
    for include_key in [True, False]:
        parts = deferred.partition_by("f", as_dict=True, include_key=include_key)
        expected = df.partition_by("f", as_dict=True, include_key=include_key)
        assert str(list(parts)) == str(list(expected))


@pytest.mark.parametrize("n_rows", [3, 100_000, 1_500_000])
@pytest.mark.parametrize("with_replacement", [True, False])
def test_gathering_many_rows(
    tmp_path: Path,
    plmonkeypatch: pytest.MonkeyPatch,
    n_rows: int,
    with_replacement: bool,
) -> None:
    # The rows are divided into parts of about 600,000 rows.
    n = 1_600_000
    row = pl.int_range(n, eager=True)
    df = pl.DataFrame(
        {
            "i": row,
            "text": "a longer text " + (row % 1000).cast(pl.String),
            "null": pl.select(pl.when(row % 3 > 0).then(row % 7 == 0)).to_series(),
            "list": pl.select(pl.concat_list(row, row + 1)).to_series(),
        }
    )
    df.write_parquet(tmp_path / "data.parquet")
    deferred = pl.read_parquet(tmp_path / "data.parquet")
    rows = row.sample(n_rows, with_replacement=with_replacement, seed=1, shuffle=True)
    actual = deferred[rows]
    assert_frame_equal(actual, df[rows])
    assert_frame_equal(deferred.filter(pl.col("i") > 5)[rows[:2]], df[6:][rows[:2]])

    # Results that are not small are kept compressed.
    plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", "1")
    actual = pl.read_parquet(tmp_path / "data.parquet")[rows]
    assert is_deferred(actual) == (n_rows > 3)
    assert_frame_equal(actual, df[rows])


def test_changing_a_column_that_is_kept(path: Path, df: pl.DataFrame) -> None:
    deferred = pl.read_parquet(path)
    for _ in range(3 * _deferred.MAX_COLUMN_READS):
        s = deferred["a"]
        s[0] = 7
        s.append(s)
        s.rename("x")
    assert_series_equal(deferred["a"], df["a"])


def test_group_keys(tmp_path: Path) -> None:
    df = pl.DataFrame(
        {
            "f": [0.0, None, float("nan"), -0.0, 1.0, float("nan"), None],
            "l": [[1], [], None, [1], [None], [], None],
            "n": [None] * 7,
            "i": range(7),
        }
    )
    df.write_parquet(tmp_path / "data.parquet")
    for keys in ["f", "l", "n", ["f", "l"]]:
        deferred = pl.read_parquet(tmp_path / "data.parquet")
        actual = [g["i"].to_list() for g in deferred.partition_by(keys)]
        assert actual == [g["i"].to_list() for g in df.partition_by(keys)]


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


@pytest.mark.parametrize(
    "join",
    [
        lambda df, other: df.join(other, on="a", how="left"),
        # Some rows appear twice.
        lambda df, other: df.join(other, left_on="b", right_on="x", how="left"),
        lambda df, other: other.join(df, on="a", how="left").with_columns(y="d"),
        lambda df, other: df.join(other, on="a", how="left").join(
            other, left_on="d", right_on="y", how="left"
        ),
        lambda df, other: df.update(other.rename({"y": "d"}), on="a"),
        # Polars returns the rows of a full join in any order.
        lambda df, other: df.update(other.rename({"y": "d"}), on="a", how="full").sort(
            "a", "b"
        ),
        lambda df, other: df.update(other.rename({"y": "d"})),
        lambda df, other: df.join_asof(other, on="a"),
        lambda df, other: other.join_asof(df, on="a", strategy="nearest"),
        lambda df, other: df.sort("d", "a", descending=[True, False])[::-1].join_asof(
            other, left_on="d", right_on="y", strategy="forward"
        ),
        lambda df, other: df.filter(pl.col("b") > 2).join_asof(
            other, on="a", by_left="b", by_right="x", coalesce=False
        ),
    ],
)
@pytest.mark.parametrize("n_deferred", [1, 2])
def test_joins_that_keep_the_left_side(
    path: Path,
    tmp_path: Path,
    df: pl.DataFrame,
    join: Callable[[pl.DataFrame, pl.DataFrame], pl.DataFrame],
    n_deferred: int,
) -> None:
    n = 3 * N
    other = pl.DataFrame(
        {"a": np.arange(n)[::3], "x": np.arange(n // 3) % 8, "y": np.arange(n // 3)}
    )
    other = other.with_columns(pl.col("y").cast(pl.Float64))
    other.write_parquet(tmp_path / "other.parquet")
    expected = join(df, other)

    def read() -> tuple[pl.DataFrame, pl.DataFrame]:
        right = pl.read_parquet(tmp_path / "other.parquet") if n_deferred > 1 else other
        return pl.read_parquet(path), right

    assert_frame_equal(join(*read()), expected)
    # Now the result is used several times.
    joined = join(*read())
    for _ in range(3):
        assert_frame_equal(joined.head(5), expected.head(5))
        assert_frame_equal(joined.select(pl.last()), expected.select(pl.last()))
        assert_frame_equal(
            joined.with_columns(z=pl.col("a").rank()),
            expected.with_columns(z=pl.col("a").rank()),
        )
    assert_frame_equal(joined, expected)


@pytest.mark.parametrize(
    "maintain_order", [None, "left", "right", "left_right", "right_left"]
)
@pytest.mark.parametrize("how", ["inner", "left", "right"])
@pytest.mark.parametrize("small_side", ["left", "right"])
def test_order_of_joins_with_a_small_input(
    tmp_path: Path,
    how: JoinStrategy,
    maintain_order: MaintainOrderJoin | None,
    small_side: str,
) -> None:
    # Keys without a match, keys that repeat, and nulls.
    small = pl.DataFrame({"k": [5, 900, 3, 5, None, 7, 3], "x": range(7), "z": "small"})
    large = pl.DataFrame(
        {"k": np.arange(20 * N) % 50, "y": range(20 * N), "z": "large"}
    )
    small.write_parquet(tmp_path / "small.parquet")
    large.write_parquet(tmp_path / "large.parquet")
    dfs = [small, large] if small_side == "left" else [large, small]
    paths = [
        tmp_path / ("small.parquet" if df is small else "large.parquet") for df in dfs
    ]

    left, right = (pl.read_parquet(path) for path in paths)
    actual = left.join(right, on="k", how=how, maintain_order=maintain_order)
    expected = dfs[0].join(dfs[1], on="k", how=how, maintain_order=maintain_order)
    if maintain_order in ("left", "right"):
        # The order of rows that match the same row is not defined.
        kept = "x" if maintain_order == small_side else "y"
        assert_series_equal(actual[kept], expected[kept])
        actual, expected = (df.sort(df.columns) for df in (actual, expected))
    assert_frame_equal(actual, expected)
    # A filter on the other side turns this into an inner join.
    joined = left.join(right, on="k", how=how)
    condition = pl.all_horizontal(pl.col("x", "y").is_not_null())
    assert_frame_equal(
        joined.filter(condition).select(pl.exclude("k")),
        dfs[0].join(dfs[1], on="k", how=how).filter(condition).select(pl.exclude("k")),
    )

    if maintain_order in ("left_right", "right_left") and how == small_side:
        plan = pl.scan_parquet(paths[0]).join(
            pl.scan_parquet(paths[1]), on="k", how=how, maintain_order=maintain_order
        )
        keeps_small = maintain_order.startswith(small_side)
        assert ("SORT BY" in plan.explain(engine="streaming")) == keeps_small


@pytest.mark.parametrize("n_deferred", [1, 2])
def test_cross_join(path: Path, df: pl.DataFrame, n_deferred: int) -> None:
    def join(left: pl.DataFrame, right: pl.DataFrame) -> pl.DataFrame:
        return left.head(300).join(right.select("a", "b", x="d")[5:25], how="cross")

    right = df if n_deferred == 1 else pl.read_parquet(path)
    joined, expected = join(pl.read_parquet(path), right), join(df, df)
    assert is_deferred(joined)
    assert joined.height == expected.height
    assert_frame_equal(joined, expected)
    for operation in [
        *SELECTIONS,
        # Conditions that make this an inner join, or that both sides are needed for.
        lambda df: df.filter(pl.col("a") == pl.col("a_right")),
        lambda df: df.filter(pl.col("a") > pl.col("a_right"), pl.col("b") < 3),
        lambda df: df.filter(pl.col("a") > pl.col("a_right")).tail(7),
        lambda df: df.group_by("b_right", maintain_order=True).agg(
            pl.all().first(), n=pl.len(), y=pl.col("a").last()
        ),
        lambda df: df.with_columns(pl.col("a", "a_right").cum_sum()),
        lambda df: df.head(10).join(df.tail(3), how="cross"),
        lambda df: df.clear().join(df, how="cross"),
    ]:
        joined = join(pl.read_parquet(path), right)
        try:
            result = operation(expected)
        except PolarsError as exc:
            # Some do not fit these columns.
            with pytest.raises(type(exc)):
                operation(joined)
        else:
            assert_frame_equal(operation(joined), result)


def test_large_cross_join_of_small_frames(plmonkeypatch: pytest.MonkeyPatch) -> None:
    plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", "0.5")
    df = pl.DataFrame({"a": range(500), "b": ["x", None, "yz", "x", ""] * 100})
    other = df.head(100).select("b", c=pl.col("a").cast(pl.String).cast(pl.Categorical))
    joined = df.join(other, how="cross", suffix="2")
    assert is_deferred(joined)
    assert not is_deferred(df.head(10).join(other, how="cross"))
    plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", "1000")
    expected = df.join(other, how="cross", suffix="2")
    assert not is_deferred(expected)
    assert_frame_equal(joined, expected)


def test_results_with_many_columns(tmp_path: Path) -> None:
    # Each step uses other columns of a join, and some can fail.
    names = [f"c{i}" for i in range(30)]
    df = pl.DataFrame({"k": np.arange(N) % 100} | {c: np.arange(N) for c in names})
    other = pl.DataFrame({"k": range(100), "x": [f"{i}" for i in range(100)]})
    df.write_parquet(tmp_path / "data.parquet")
    other.write_parquet(tmp_path / "other.parquet")

    def steps(df: pl.DataFrame, other: pl.DataFrame) -> list[pl.DataFrame]:
        joined = df.join(other, on="k").filter(pl.col("c1") > 5)
        added = joined.with_columns(y=pl.col("x").cast(pl.Int32) + pl.col("c2"))
        results = [added.group_by("x").agg(pl.sum("y", "c3")).sort("x")]
        results += [added.select(pl.col(c, "y").sum()) for c in names[4:20]]
        results += [
            added.filter(pl.col("y") > 100),
            added,
            joined.select(pl.col("x").cast(pl.Int32) + pl.col("c2"), "c5"),
            joined.select(pl.lit(1).alias("one"), "x"),
            joined.with_columns(one=pl.lit(1), z=pl.col("x").str.to_integer()),
        ]
        return results

    deferred = (
        pl.read_parquet(tmp_path / f"{name}.parquet") for name in ("data", "other")
    )
    for actual, expected in zip(steps(*deferred), steps(df, other), strict=True):
        assert_frame_equal(actual, expected)


# These stand for other columns if some are left out, or if they are in another order.
SELECTIONS: list[Callable[[pl.DataFrame], pl.DataFrame]] = [
    lambda df: df.select(pl.nth(1).alias("second"), "c"),
    lambda df: df.select(pl.nth(-1).alias("x"), pl.nth(0, 2)),
    lambda df: df.select(pl.last().alias("x"), "b"),
    lambda df: df.select(pl.first().alias("x"), "b"),
    lambda df: df.select(pl.col("c").alias("x"), pl.all()),
    lambda df: df.select(pl.col("d").alias("x"), pl.exclude("a", "d")),
    lambda df: df.select(pl.col("c").alias("x"), pl.col("^[bc]$")),
    lambda df: df.select(pl.col("d").alias("x"), cs.integer()),
    lambda df: df.select(cs.by_index(1, 2).name.suffix("_"), "a"),
    lambda df: df.select((cs.last() | cs.by_name("b")).name.suffix("_"), "a"),
    lambda df: df.select(pl.col("d").alias("x"), pl.struct(pl.all()).alias("y")),
    lambda df: df.select(x="d", y=pl.concat_str(pl.all().cast(pl.String))),
    lambda df: df.select(x=pl.col("d").sum().over("b"), y=pl.nth(1)),
    lambda df: df.select(pl.col("d").rank("ordinal").over("b"), cs.integer()),
    lambda df: df.select(pl.when(pl.lit(value=True)).then("b").otherwise("c"), "a"),
    lambda df: df.drop("b"),
    lambda df: df.drop(cs.first()),
    lambda df: df.drop("x", strict=False).drop("d"),
    lambda df: df.with_columns(pl.col("d") + pl.col("b")).drop("b"),
    lambda df: df.with_columns(pl.nth(1).alias("x")),
    lambda df: df.with_columns(pl.col("d").sum().over("b")).select(pl.nth(3), "a"),
    lambda df: df.with_columns(pl.nth(0).cum_sum().alias("x")),
    lambda df: df.rename({"a": "b", "b": "a"}).select(pl.nth(1).alias("x"), "c"),
    lambda df: df.select("d", "c", "b", "a").select(pl.nth(1).alias("x"), "a"),
    lambda df: df.group_by(pl.nth(1), maintain_order=True).agg(pl.last().sum()),
    lambda df: df.sort(pl.nth(1), maintain_order=True).select(pl.nth(3)),
]


# A result is computed once it would take more than 32 operations.
@pytest.mark.parametrize("n_operations", [1, 29, 30, 31, 32, 63])
@pytest.mark.parametrize("compress", [False, True])
def test_selections_after_many_operations(
    path: Path,
    df: pl.DataFrame,
    n_operations: int,
    compress: bool,
    plmonkeypatch: pytest.MonkeyPatch,
) -> None:
    if compress:
        plmonkeypatch.setenv("PEREG_COMPRESS_MIN_MB", "0")
    deferred = pl.read_parquet(path)
    for _ in range(n_operations):
        deferred = deferred.filter(pl.col("a") > 5)
    df = df.filter(pl.col("a") > 5)
    for operation in SELECTIONS:
        assert_frame_equal(operation(deferred.clone()), operation(df))


def test_selections_from_joins_and_windows(path: Path, df: pl.DataFrame) -> None:
    other = df.select("a", e=pl.col("d") + 1, f="b").filter(pl.col("a") % 3 > 0)
    for prepare in [
        lambda df: df.filter(pl.col("a") > 5).join(
            other, on="a", how="left", maintain_order="left"
        ),
        lambda df: df.join(other, on="a", maintain_order="left").select(
            "e", *df.columns
        ),
        lambda df: df.filter(pl.col("a") > 5).select(
            "c", "a", e=pl.col("d").sum().over("b"), b="d", d=pl.nth(1).cum_sum()
        ),
        lambda df: df.group_by("b", maintain_order=True).agg(pl.all().last()),
    ]:
        expected = prepare(df)
        for operation in SELECTIONS:
            deferred = prepare(pl.read_parquet(path))
            try:
                result = operation(expected)
            except PolarsError as exc:
                # Some do not fit these columns.
                with pytest.raises(type(exc)):
                    operation(deferred)
            else:
                assert_frame_equal(operation(deferred), result)


@pytest.mark.parametrize("how", ["left", "inner"])
def test_join_and_drop_in_a_loop(
    tmp_path: Path, how: JoinStrategy, plmonkeypatch: pytest.MonkeyPatch
) -> None:
    plmonkeypatch.setenv("PEREG_COMPRESS_MIN_MB", "0")
    n = 101
    path = tmp_path / "data.parquet"
    pl.DataFrame({"i": range(n), "k": range(n), "v": [0] * n}).write_parquet(path)
    right = pl.DataFrame({"k": range(n), "w": range(n)})
    df = pl.read_parquet(path)
    for _ in range(40):
        df = (
            df.join(right, on="k", how=how, maintain_order="left")
            .filter(pl.col("i") >= 0)
            .with_columns(pl.col("v") + pl.col("w"))
            .drop("w")
        )
    expected = {"i": range(n), "k": range(n), "v": range(0, 40 * n, 40)}
    assert_frame_equal(df, pl.DataFrame(expected))


@pytest.mark.parametrize("how", ["left", "inner", "semi"])
def test_joins_with_large_tables_do_not_add_up(path: Path, how: JoinStrategy) -> None:
    def n_joins(n_rows: int) -> list[int]:
        right = pl.DataFrame({"a": range(n_rows)})
        df = pl.read_parquet(path)
        counts = []
        for i in range(8):
            other = (
                right if how == "semi" else right.with_columns(pl.lit(i).alias(f"x{i}"))
            )
            df = df.join(other, on="a", how=how, maintain_order="left")
            deferred = df._deferred
            assert deferred is not None
            plan = deferred._plan.explain(optimized=False)
            counts.append(plan.count(f"END {how.upper()} JOIN"))
        assert df.height == (N if how == "left" else n_rows)
        return counts

    # Each join holds the table on the right in memory while it runs.
    assert max(n_joins(N)) == 2
    assert max(n_joins(N // 2)) == 2
    assert max(n_joins(N // 10)) == 8


@pytest.mark.parametrize(
    "operation",
    [
        lambda df: df.filter(pl.col("a") > 5),
        lambda df: df.filter(df["a"] > 5),
        lambda df: df.with_columns(x=pl.col("a") + 1),
        lambda df: df.with_columns([df["a"].alias("x"), df["d"] * 2]),
        lambda df: df.select(pl.col("a").shift(1), (df["b"] + df["a"]).alias("x")),
        lambda df: df.join(df.select("a", x="b"), on="a", how="left"),
        lambda df: df.join(df.head(5), on="a", how="semi"),
        lambda df: df.drop("c").rename({"a": "x"}).sort("d"),
        lambda df: df.group_by("b").agg(pl.col("a").sum()),
        lambda df: [group for _, group in df.group_by("b", maintain_order=True)],
        lambda df: df.partition_by("b"),
        lambda df: pl.concat([df, df.head(5)]),
        lambda df: (df["a"].sum(), df["c"].value_counts(), df["b"].unique()),
    ],
)
@pytest.mark.parametrize("compress_min_mb", ["0", "1000"])
def test_results_are_freed_at_once(
    path: Path,
    operation: Callable[[pl.DataFrame], Any],
    compress_min_mb: str,
    plmonkeypatch: pytest.MonkeyPatch,
) -> None:
    # A result in a reference cycle stays in memory until the garbage collector runs,
    # which can take many operations on large DataFrames.
    plmonkeypatch.setenv("PEREG_COMPRESS_MIN_MB", compress_min_mb)
    results = []
    init = _deferred.Deferred.__init__

    def recording_init(self: _deferred.Deferred, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        results.append(weakref.ref(self))

    plmonkeypatch.setattr(_deferred.Deferred, "__init__", recording_init)
    gc.collect()
    gc.disable()
    try:
        df = pl.read_parquet(path)
        for _ in range(3):
            result = operation(df)
        del df, result
        assert len(results) > 0
        assert [ref for ref in results if ref() is not None] == []
    finally:
        gc.enable()


@pytest.mark.parametrize("seed", range(40))
def test_random_operations(path: Path, df: pl.DataFrame, seed: int) -> None:
    rng = np.random.default_rng(seed)

    def pick(names: list[str]) -> str:
        return names[rng.integers(len(names))]

    def value(df: pl.DataFrame) -> pl.Expr:
        name, other = pick(df.columns), pick(df.columns)
        numbers = pick(df.select(cs.numeric()).columns or [name])
        exprs = [
            pl.nth(int(rng.integers(df.width))),
            pl.nth(-int(rng.integers(1, df.width + 1))),
            pl.first(),
            pl.last(),
            pl.col(name).is_null(),
            pl.col(name).is_duplicated(),
            pl.col(name).shift(1),
            pl.col(numbers).max().over(other),
            pl.col(numbers) == pl.col(numbers).max(),
            pl.sum_horizontal(cs.integer()),
            pl.concat_str(pl.all().cast(pl.String)),
        ]
        return exprs[rng.integers(len(exprs))]

    def selection(df: pl.DataFrame) -> pl.Expr:
        name = pick(df.columns)
        exprs = [
            pl.all(),
            pl.exclude(name),
            cs.numeric() | cs.by_name(name),
            cs.first() | cs.last(),
            pl.col("^[a-c].*$"),
        ]
        return exprs[rng.integers(len(exprs))]

    def operation(df: pl.DataFrame) -> Callable[[pl.DataFrame], pl.DataFrame]:
        name = pick(df.columns)
        kind = rng.integers(14)
        if kind < 6 or df.width > 12:
            return lambda df: df.filter(pl.col(name).is_not_null())
        if kind == 6:
            new, expr = pick(["a", "b", "c", "x", "y"]), value(df)
            return lambda df: df.with_columns(expr.alias(new))
        if kind == 7:
            exprs = [value(df).alias("v0"), selection(df), value(df).alias("v1")]
            order = rng.permutation(3)[: rng.integers(1, 4)]
            names = {"v0": f"b{rng.integers(99)}", "v1": f"d{rng.integers(99)}"}
            return lambda df: df.select(exprs[i] for i in order).rename(
                names, strict=False
            )
        if kind == 8 and df.width > 2:
            return lambda df: df.drop(name)
        if kind == 9:
            other = pick(df.columns)
            return lambda df: df.rename({name: other, other: name})
        if kind == 10:
            columns = rng.permutation(df.columns).tolist()
            return lambda df: df.select(columns)
        if kind == 11:
            n = int(rng.integers(N // 2, N))
            return lambda df: df.head(n)
        if kind == 12:
            return lambda df: df.sort(name, maintain_order=True)
        return lambda df: df.with_columns(
            df.select(pl.nth(0)).to_series().alias("series")
        )

    actual, expected = [pl.read_parquet(path)], [df]
    for _ in range(50):
        i = len(actual) - 1 if rng.random() < 0.9 else int(rng.integers(len(actual)))
        run = operation(expected[i])
        try:
            result = run(expected[i])
        except PolarsError as exc:
            with pytest.raises(type(exc)):
                run(actual[i])
        else:
            expected.append(result)
            actual.append(run(actual[i]))
            assert actual[-1].schema == result.schema
    for i in rng.permutation(len(actual)):
        assert_frame_equal(actual[i], expected[i])


def test_types_without_rows(tmp_path: Path) -> None:
    df = pl.DataFrame(
        {"a": [1, 2], "f": [1.0, 2.0], "u": [1, 2], "b": [True, False]},
        schema={"a": pl.Int32, "f": pl.Float32, "u": pl.UInt8, "b": pl.Boolean},
    )
    df.write_parquet(tmp_path / "data.parquet")

    def prepare(df: pl.DataFrame) -> pl.DataFrame:
        # The second operation has to be computed, which finds that there are no rows.
        rows = df.filter(pl.col("a") > 5)
        return rows.with_columns(pl.col("a", "u").rank("ordinal").name.suffix("_rank"))

    for expr in [
        pl.col("f") * 2.5,
        pl.col("a") // 2,
        pl.col("u") + 3,
        pl.col("u_rank") + 3,
        pl.col("b") + pl.col("u"),
        pl.col("u") / 2,
        pl.when("b").then("u").otherwise(1),
        pl.col("u").sum().over("a") + 1,
        pl.col("f") > pl.col("a"),
    ]:
        for operation in [
            lambda df: df.select(x=expr),  # noqa: B023
            lambda df: df.with_columns(x=expr),  # noqa: B023
        ]:
            expected = operation(prepare(df))
            actual = operation(prepare(pl.read_parquet(tmp_path / "data.parquet")))
            assert actual.schema == expected.schema
            assert_frame_equal(actual.lazy().collect(), expected)
            assert_frame_equal(actual, expected)


# `pl.col` takes these for patterns.
@pytest.mark.parametrize("n_operations", [0, 30, 31, 32])
def test_names_like_patterns(tmp_path: Path, n_operations: int) -> None:
    data = {
        "a": [1, 2, 3, 3],
        "*": [10, 11, 13, 13],
        "^.*$": [20, 21, 22, 22],
        "^a$": [7, 7, 5, 5],
    }
    df = pl.DataFrame(data)
    df.write_parquet(tmp_path / "data.parquet")

    def column(name: str) -> pl.Expr:
        return cs.by_name(name).as_expr()

    for operation in [
        lambda df: df.select(column("*").sum().over("a").alias("x"), pl.nth(2)),
        lambda df: df.select(column("^a$").rank("ordinal"), "a"),
        lambda df: df.select(column("^.*$").alias("^x$")).with_columns(
            column("^x$") + 1
        ),
        lambda df: df.with_columns(column("^a$").is_duplicated().alias("*")),
        lambda df: df.filter(column("*").is_duplicated()),
        lambda df: df.filter(column("^a$") == column("^a$").max().over("a")),
        lambda df: df.drop(cs.by_name("*")),
        lambda df: df.select(pl.all().n_unique()),
        lambda df: df.unique(cs.by_name("^a$"), maintain_order=True),
        lambda df: df.unique(maintain_order=True),
        lambda df: df.is_unique().to_frame(),
        lambda df: df.is_duplicated().to_frame(),
        lambda df: df.shift(1),
        lambda df: df.reverse(),
        lambda df: df.to_dummies("a"),
        lambda df: df.to_dummies(cs.by_name("*")),
        lambda df: df.unpivot(index=cs.by_name("*")),
        lambda df: df.join(
            df.select("a", column("*").alias("^b$")).unique("a", maintain_order=True),
            on="a",
            how="left",
            maintain_order="left",
        ),
        lambda df: pl.concat(df.partition_by(cs.by_name("^a$"), maintain_order=True)),
    ]:
        deferred = pl.read_parquet(tmp_path / "data.parquet")
        for _ in range(n_operations):
            deferred = deferred.filter(pl.col("a") > 0)
        assert_frame_equal(operation(deferred), operation(df))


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
        pl.col("a").is_in([1, 5]),
        pl.col("s").is_in(["x", "z"]),
        pl.col("s").is_in(["x", None], nulls_equal=True),
        ~pl.col("date").is_in([date(2020, 1, 1)]),
        pl.col("s").str.contains("^[x-z]$"),
        pl.col("s").str.contains("[", literal=True),
        pl.col("f").is_nan() | pl.col("f").is_finite(),
        pl.col("f").round(1).fill_null(1.0) == 1.0,
        pl.col("a").cast(pl.Float64) > 1.5,
        pl.col("a").cast(pl.Int64).cast(pl.String) == "1",
        pl.col("decimal") > 1,
        pl.col("decimal") * 1.5 < pl.col("decimal").cast(pl.Float64) + 1,
        pl.col("decimal").is_between(1, 2),
    ],
)
def test_common_filters_are_deferred(
    tmp_path: Path, predicate: pl.Expr, dtypes: pl.DataFrame
) -> None:
    df = dtypes
    path = tmp_path / "data.parquet"
    df.write_parquet(path)
    filtered = pl.read_parquet(path).filter(predicate)
    assert filtered._deferred is not None
    # It has not run yet.
    assert filtered._deferred._height is None
    assert_frame_equal(filtered, df.filter(predicate))


@pytest.fixture
def dtypes() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "a": pl.Series([1, 2, None], dtype=pl.Int8),
            "f": [1.0, None, float("nan")],
            "s": ["x", None, "y"],
            "b": [True, None, False],
            "date": [date(2020, 1, 1), None, date(2021, 1, 1)],
            "time": [datetime(2020, 1, 1), None, datetime(2021, 1, 1)],
            "duration": [timedelta(hours=1), None, timedelta(hours=2)],
            "decimal": pl.Series(["1.50", None, "7.25"]).cast(pl.Decimal(5, 2)),
        }
    )


@pytest.mark.parametrize(
    "expr",
    [
        pl.col("a").fill_null(0),
        pl.col("s").fill_null("none"),
        pl.col("time").fill_null(datetime(1970, 1, 1)),
        pl.col("a").abs(),
        pl.col("f").round(2),
        (pl.col("f") / 3).ceil() + (pl.col("f") / 3).floor(),
        pl.col("s").str.replace("x", "$0$0"),
        pl.col("s").str.replace_all("X|x", "", literal=False),
        pl.col("s").str.strip_chars(),
        pl.col("s").str.strip_suffix("x"),
        pl.col("s").str.slice(-1),
        pl.col("s").str.slice(0, 1) + pl.col("s").str.head(1),
        pl.concat_str("s", "s", separator="-", ignore_nulls=True),
        pl.when(pl.col("s").str.contains("x")).then(1).otherwise("a"),
        pl.col("a").cast(pl.Float64),
        pl.col("a").cast(pl.Int16) * 1000,
    ],
)
def test_common_columns_are_deferred(
    tmp_path: Path, expr: pl.Expr, dtypes: pl.DataFrame
) -> None:
    path = tmp_path / "data.parquet"
    dtypes.write_parquet(path)
    actual = pl.read_parquet(path).with_columns(x=expr)
    assert actual._deferred is not None
    assert actual._deferred._computed_columns == ["x"]
    assert_frame_equal(actual, dtypes.with_columns(x=expr))


@pytest.mark.parametrize(
    "expr",
    [
        pl.col("s").str.contains("["),
        pl.col("s").str.replace("[", ""),
        pl.col("s").str.slice(0, -1),
        pl.col("s").str.to_integer(),
        pl.col("time").dt.truncate("x"),
        pl.col("a") + pl.Series([1, 2, 3, 4]),
        pl.col("a").cast(pl.Int16).cast(pl.UInt8) - pl.col("s").cast(pl.UInt8),
        pl.col("decimal").cast(pl.Decimal(3, 3)),
    ],
)
def test_expressions_that_fail_are_not_deferred(
    tmp_path: Path, expr: pl.Expr, dtypes: pl.DataFrame
) -> None:
    path = tmp_path / "data.parquet"
    dtypes.write_parquet(path)
    with pytest.raises(PolarsError) as expected:
        dtypes.with_columns(x=expr)
    with pytest.raises(PolarsError) as actual:
        pl.read_parquet(path).with_columns(x=expr)
    assert str(actual.value) == str(expected.value)


NUMBERS = sorted(FLOAT_DTYPES | INTEGER_DTYPES, key=str)


@pytest.mark.parametrize("to", [*NUMBERS, pl.Decimal(10, 2), pl.String])
@pytest.mark.parametrize("dtype", [*NUMBERS, pl.Boolean])
def test_casts_fail_at_once(
    tmp_path: Path, dtype: pl.DataType, to: pl.DataType
) -> None:
    limits = pl.select(pl.lit(True) if dtype == pl.Boolean else dtype.max())
    values = [None, 0, 1, limits.item()]
    if dtype in (*SIGNED_INTEGER_DTYPES, *FLOAT_DTYPES):
        values += [-1, pl.select(dtype.min()).item()]
    df = pl.DataFrame({"a": pl.Series(values, dtype=dtype, strict=False)})
    path = tmp_path / "data.parquet"
    df.write_parquet(path)
    predicate = pl.col("a").cast(to).is_not_null()
    expected = outcome(lambda: df.filter(predicate))
    # The error is not raised later, when the result is used.
    deferred = outcome(lambda: pl.read_parquet(path).filter(predicate))
    if isinstance(expected, pl.DataFrame):
        assert_frame_equal(deferred, expected)
    else:
        assert deferred == expected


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


@pytest.mark.parametrize("n_rows", [1, 30, 100, 250, 999, 1000, 5000])
@pytest.mark.parametrize(
    "prepare",
    [
        lambda df: df,
        lambda df: df.filter(pl.col("d") > 1),
        lambda df: df.with_columns(b=pl.col("b") * 2, x=pl.col("a").cum_sum()),
        lambda df: df.select("a", "b").sort("b"),
        lambda df: pl.concat([df, df.head(150)]),
        lambda df: df.head(10),
        lambda df: df.clear(),
    ],
)
def test_iter_slices(
    any_path: Path,
    df: pl.DataFrame,
    prepare: Callable[[pl.DataFrame], pl.DataFrame],
    n_rows: int,
) -> None:
    deferred, expected = prepare(read_any(any_path)), prepare(df)
    slices = expected.iter_slices(n_rows)
    for actual, part in zip(deferred.iter_slices(n_rows), slices, strict=True):
        # The columns are read one by one.
        assert actual["b"].equals(part["b"])
        assert actual["a"].sum() == part["a"].sum()
        assert_frame_equal(actual, part)

    # All of them at once, and in any order.
    parts, expected_parts = (
        list(df.iter_slices(n_rows)) for df in (deferred, expected)
    )
    for i in np.random.default_rng(0).permutation(len(parts))[:200]:
        assert_frame_equal(parts[i], expected_parts[i])
    if parts:
        assert_frame_equal(pl.concat(parts), expected)
        some, expected_some = (
            pl.concat([part.filter(pl.col("b") > 3) for part in some[::3]])
            for some in (parts, expected_parts)
        )
        assert_frame_equal(some, expected_some)


def test_iter_slices_of_a_dataframe_that_changes(path: Path, df: pl.DataFrame) -> None:
    results = []
    for frame in (pl.read_parquet(path), df.clone()):
        slices = []
        for i, part in enumerate(frame.iter_slices(300)):
            if i == 1:
                frame.insert_column(0, (pl.col("a") * 2).alias("new"))
            slices.append(part)
        results.append(slices)
    for actual, expected in zip(*results, strict=True):
        assert_frame_equal(actual, expected)


def test_iter_slices_with_invalid_size(path: Path, df: pl.DataFrame) -> None:
    for n_rows in (0, 1.5, None):
        for frame in (df, pl.read_parquet(path)):
            with pytest.raises((TypeError, ValueError)):
                list(frame.iter_slices(n_rows))  # type: ignore[arg-type]
    assert list(pl.read_parquet(path).iter_slices(-5)) == list(df.iter_slices(-5))


@pytest.mark.parametrize("n", [1, 2, 7, 100, 1000, 5000])
@pytest.mark.parametrize("offset", [0, 1, 99, 100, 999, 1000, 5000])
def test_gather_every(any_path: Path, df: pl.DataFrame, n: int, offset: int) -> None:
    deferred, expected = (df.gather_every(n, offset) for df in (read_any(any_path), df))
    assert deferred.height == expected.height
    for _ in range(3):
        actual = deferred.select("b", x=pl.col("a") * 2)
        assert_frame_equal(actual, expected.select("b", x=pl.col("a") * 2))
    assert_frame_equal(deferred, expected)
    filtered = read_any(any_path).filter(pl.col("b") > 3).gather_every(n, offset)
    assert_frame_equal(filtered, df.filter(pl.col("b") > 3).gather_every(n, offset))


@pytest.mark.parametrize(("n", "offset"), [(1, 0), (1, 5), (1, 1000), (2, 0), (7, 3)])
def test_gather_every_of_a_column(
    any_path: Path, df: pl.DataFrame, n: int, offset: int
) -> None:
    operations: list[Callable[[pl.DataFrame], pl.Series]] = [
        lambda df: df["d"].gather_every(n, offset),
        lambda df: (df["d"] * 3).gather_every(n, offset),
        lambda df: df.select(pl.col("a", "d").gather_every(n, offset))["d"],
        lambda df: df.select(pl.col("d").gather_every(n, offset))["d"] * 2,
        lambda df: df.filter(pl.col("b") > 3)["d"].gather_every(n, offset),
    ]
    for operation in operations:
        actual, expected = operation(read_any(any_path)), operation(df)
        assert len(actual) == len(expected)
        assert actual.sum() == expected.sum()
        assert actual.to_list() == expected.to_list()
        assert_series_equal(operation(read_any(any_path)), expected)
        assert_series_equal(actual[:10], expected[:10])


def test_gather_every_is_deferred(path: Path, df: pl.DataFrame) -> None:
    deferred = pl.read_parquet(path).gather_every(3, 5)
    assert deferred._deferred is not None
    assert "Parquet" in deferred._deferred._plan.explain()
    with pytest.raises(InvalidOperationError, match="should be positive"):
        pl.read_parquet(path).gather_every(0)


def test_rows_are_not_counted_to_keep_a_result(
    path: Path, df: pl.DataFrame, plmonkeypatch: pytest.MonkeyPatch
) -> None:
    def query(df: pl.DataFrame) -> list[pl.DataFrame]:
        rows = df.filter(pl.col("c").str.contains("[1-9]"))
        return [
            rows.group_by("b", maintain_order=True).agg(pl.sum(name))
            for name in ("a", "d", "a", "d")
        ]

    expected = query(df)

    def height(self: _deferred.Deferred) -> int:
        # This would take as long as the operation.
        assert self._height is not None, "counted the rows"
        return self._height

    with plmonkeypatch.context() as patch:
        patch.setattr(_deferred.Deferred, "height", property(height))
        results = query(pl.read_parquet(path))
    for actual, expected_result in zip(results, expected, strict=True):
        assert_frame_equal(actual, expected_result)


@pytest.mark.parametrize("read", [pl.read_parquet, pl.read_csv])
def test_large_results_stay_compressed(
    tmp_path: Path, df: pl.DataFrame, read: Callable[..., pl.DataFrame]
) -> None:
    path = tmp_path / "data"
    if read is pl.read_csv:
        df.write_csv(path)
    else:
        df.write_parquet(path)
    actual = read(path)
    expected = df

    steps: list[Callable[[pl.DataFrame], pl.DataFrame]] = [
        lambda df: df.head(900),
        lambda df: df.filter(pl.col("b").is_in([1, 2, 3, 4, 5])),
        lambda df: df.with_columns(
            pl.col("a").cast(pl.Int32), x=pl.col("d").cum_sum(), y=pl.col("b").rank()
        ),
        lambda df: df.with_columns(b="a", a="b", x="y", z=pl.col("x").shift(1)),
        lambda df: df.with_columns(y=pl.col("z") + pl.col("a").max()),
        lambda df: df.filter(pl.col("z") > 5),
        lambda df: df.with_columns(pl.col("c").str.replace("text", "x"), v=pl.lit(1)),
        lambda df: df.drop("a").with_row_index("a"),
        lambda df: df.with_columns(w=pl.col("b").sum().over("c", "a")),
        lambda df: df.unique("b", keep="first", maintain_order=True),
        lambda df: df.slice(5),
        lambda df: df.group_by("b", maintain_order=True).agg(pl.all().last()),
    ]
    for step in steps:
        actual = step(actual)
        expected = step(expected)
        assert is_deferred(actual)
        assert actual.shape == expected.shape
        assert actual.schema == expected.schema
        assert str(actual) == str(expected)
        assert actual["b"].equals(expected["b"])
        assert_frame_equal(actual.select("c", "b"), expected.select("c", "b"))
        # Displaying it and using some columns did not read all of them into memory.
        assert actual._deferred is not None
        assert actual._deferred._contents is None
        assert_frame_equal(actual.select(pl.all()), expected)
    assert_frame_equal(actual, expected)


@pytest.mark.parametrize(
    "columns",
    [
        ["int"],
        ["float"],
        ["string"],
        ["bool", "category"],
        ["int", "float", "string", "date"],
        ["list"],
        ["struct", "null"],
        None,
    ],
)
@pytest.mark.parametrize("n_rows", [0, 1, 500])
def test_distinct_rows(tmp_path: Path, columns: list[str] | None, n_rows: int) -> None:
    rng = np.random.default_rng(1)

    def pick(values: list[Any], n: int = 6) -> list[Any]:
        # Some of these are rare, so that some rows have no duplicate.
        p = np.arange(1, len(values) + 1) ** 3
        return [values[i] for i in rng.choice(len(values), n_rows, p=p / p.sum())]

    df = pl.DataFrame(
        {
            "row": range(n_rows),
            "int": pick([*range(20), None]),
            "float": pick([1.5, -math.nan, None, -0.0, 0.0, math.nan]),
            "string": pick([None, "", "a", "b", "longer than twelve bytes"]),
            "bool": pick([True, None, False]),
            "category": pick(["x", None, "y"]),
            "date": pick([None, date(2020, 1, 1), date(2020, 1, 2)]),
            "list": pick([[1], [2, 3], [], None, [2, None], [2]]),
            "struct": pick([{"a": 1, "b": "x"}, {"a": 1, "b": None}, None]),
            "null": [None] * n_rows,
        },
        schema={
            "row": pl.Int64,
            "int": pl.Int32,
            "float": pl.Float64,
            "string": pl.String,
            "bool": pl.Boolean,
            "category": pl.Categorical,
            "date": pl.Date,
            "list": pl.List(pl.Int64),
            "struct": pl.Struct({"a": pl.Int64, "b": pl.String}),
            "null": pl.Null,
        },
    )
    path = tmp_path / "data.parquet"
    df.write_parquet(path, row_group_size=70)
    keep: Any
    for change in (
        lambda df: df,
        # Such a row has no duplicate if all columns are compared.
        lambda df: df.drop("row"),
        lambda df: df.filter(pl.col("row") % 3 > 0),
        lambda df: df.sort("int", maintain_order=True),
    ):
        expected = change(df)
        actual = change(pl.read_parquet(path))
        for keep in ("first", "last", "none", "any"):
            # Of several rows, Polars keeps the first for `any` too.
            rows = expected.unique(
                columns, keep="first" if keep == "any" else keep, maintain_order=True
            )
            for maintain_order in (True, False):
                result = actual.unique(
                    columns, keep=keep, maintain_order=maintain_order
                )
                assert is_deferred(result)
                assert result.height == rows.height
                assert_frame_equal(result, rows)
        assert actual.n_unique(columns) == expected.n_unique(columns)
        if columns is None:
            assert_series_equal(actual.is_unique(), expected.is_unique())
            assert_series_equal(actual.is_duplicated(), expected.is_duplicated())
        assert actual._deferred is not None
        assert actual._deferred._contents is None


@pytest.mark.parametrize("n_keys", [100, 600_000, 1 << 60])
def test_distinct_rows_of_many(tmp_path: Path, n_keys: int) -> None:
    # Whether rows have duplicates is estimated from the first million.
    keys = np.random.default_rng(1).integers(0, n_keys, 1_100_000)
    df = pl.DataFrame({"key": keys}).with_row_index()
    path = tmp_path / "data.parquet"
    df.write_parquet(path)
    actual = pl.read_parquet(path)
    for keep in ("first", "last", "none"):
        expected = df.unique("key", keep=keep, maintain_order=True)
        assert_frame_equal(actual.unique("key", keep=keep), expected)
    assert actual.n_unique("key") == df.n_unique("key")


@pytest.mark.parametrize("n_rows", [0, 1, N])
def test_kept_results_have_the_types_that_were_computed(
    path: Path, df: pl.DataFrame, n_rows: int, plmonkeypatch: pytest.MonkeyPatch
) -> None:
    plmonkeypatch.setenv("PEREG_COMPRESS_MIN_MB", "0")

    def compute(df: pl.DataFrame) -> pl.DataFrame:
        # Polars plans a column of integers, but computes floats.
        weighted = pl.col("a").rolling_sum(3, weights=[0.25, 0.5, 0.25])
        df = df.filter(pl.col("a") < n_rows).with_columns(x=weighted)
        return df.with_columns(y=pl.col("x").shift(1), z=pl.col("c").reverse())

    actual, expected = compute(pl.read_parquet(path)), compute(df)
    assert is_deferred(actual)
    assert actual.schema == expected.schema
    assert_frame_equal(actual.select(pl.all()), expected)
    assert_frame_equal(actual.unpivot(index="a"), expected.unpivot(index="a"))


def test_results_that_are_cheap_to_compute_are_not_kept(
    path: Path, df: pl.DataFrame
) -> None:
    def is_kept(condition: pl.Expr, **computed: pl.Expr) -> bool:
        actual = pl.read_parquet(path).filter(condition).with_columns(**computed)
        expected = df.filter(condition).with_columns(**computed)
        for _ in range(3):
            assert actual.select(pl.sum("a")).equals(expected.select(pl.sum("a")))
            assert actual.group_by("b").len().height == expected["b"].n_unique()
        deferred = actual._deferred
        assert deferred is not None
        plan = deferred._plan.explain()
        assert_frame_equal(actual, expected)
        return "Parquet" not in plan

    most, few = pl.col("a") > 100, pl.col("a") > 900
    assert not is_kept(most)
    assert not is_kept(most, x=pl.col("a") * pl.col("d"))
    assert is_kept(few)
    assert is_kept(most, x=pl.col("c").str.to_uppercase())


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


@pytest.mark.parametrize(
    "change",
    [
        lambda path, new: new.replace(path),
        lambda path, new: path.rename(path.with_suffix(".old")),
        lambda path, new: (path.unlink(), new.rename(path)),
        lambda path, new: (path.unlink(), path.write_bytes(b"other data")),
        lambda path, new: shutil.rmtree(path.parent),
        lambda path, new: path.parent.rename(path.parent.with_name("renamed")),
    ],
)
@pytest.mark.parametrize("is_used_before", [False, True])
def test_program_replaces_or_moves_the_file(
    any_path: Path,
    df: pl.DataFrame,
    tmp_path: Path,
    change: Callable[[Path, Path], Any],
    is_used_before: bool,
) -> None:
    directory = tmp_path / "directory"
    directory.mkdir()
    path = any_path.rename(directory / any_path.name)
    new = tmp_path / "new.parquet"
    df.head(10).write_parquet(new)

    deferred = read_any(path)
    assert is_deferred(deferred)
    if is_used_before:
        # Texts can refer to memory that is mapped to the file.
        text = deferred.filter(pl.col("a") > 500)["c"]
        assert_series_equal(text, df["c"][501:])
    change(path, new)
    assert_frame_equal(deferred, df)


def test_file_is_changed_by_another_program(any_path: Path) -> None:
    path = any_path
    df = read_any(path)
    content = path.read_bytes()
    os.utime(path, ns=(1, 1))
    path.write_bytes(b"x" * len(content))
    with pytest.raises(ComputeError, match="a file was changed while a DataFrame"):
        df.filter(pl.col("a") > 5).select("d").sum()


def test_columns_that_are_read_often_stay_in_memory(any_path: Path) -> None:
    path = any_path
    df = read_any(path)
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


@pytest.fixture
def paths(df: pl.DataFrame, tmp_path: Path) -> list[Path]:
    """Files with the rows of `df`, one after another."""
    directory = tmp_path / "parts"
    directory.mkdir()
    paths = []
    for i, (offset, length) in enumerate([(0, 300), (300, 1), (301, 0), (301, 699)]):
        paths.append(directory / f"{i}.parquet")
        df.slice(offset, length).write_parquet(paths[-1], row_group_size=100)
    return paths


@pytest.mark.parametrize(
    "source",
    [
        lambda paths: paths,
        lambda paths: [str(path) for path in paths],
        lambda paths: paths[0].parent,
        lambda paths: str(paths[0].parent) + "/*.parquet",
        lambda paths: [paths[0].parent / "[01].parquet", paths[2], paths[3]],
    ],
)
def test_several_files(
    paths: list[Path], df: pl.DataFrame, source: Callable[[list[Path]], Any]
) -> None:
    deferred = pl.read_parquet(source(paths))
    selected = pl.read_parquet(source(paths), columns=["c", "a"])
    assert is_deferred(deferred)
    assert is_deferred(selected)
    # They were opened, so the contents stay the same.
    for path in paths:
        path.unlink()
    assert deferred.shape == df.shape
    assert deferred.schema == df.schema
    condition = pl.col("a").is_between(250, 350)
    for _ in range(20):
        assert_frame_equal(deferred.filter(condition), df.filter(condition))
        assert_frame_equal(deferred.slice(290, 20), df.slice(290, 20))
        assert_frame_equal(deferred.tail(3), df.tail(3))
        assert_frame_equal(deferred.sort("b", "c"), df.sort("b", "c"))
        assert_series_equal(deferred["d"], df["d"])
    assert is_deferred(deferred)
    assert_frame_equal(deferred, df)
    assert_frame_equal(selected, df.select("c", "a"))


def outcome(function: Callable[[], Any]) -> Any:
    try:
        return function()
    except Exception as exc:
        return type(exc), str(exc)


@pytest.mark.parametrize(
    "other",
    [
        lambda df: df.with_columns(e=1),
        lambda df: df.drop("b"),
        lambda df: df.select("b", "a", "c", "d"),
        lambda df: df.with_columns(pl.col("b").cast(pl.Int32)),
        lambda df: df.rename({"b": "e"}),
    ],
)
def test_files_with_different_columns(
    paths: list[Path],
    df: pl.DataFrame,
    other: Callable[[pl.DataFrame], pl.DataFrame],
    plmonkeypatch: pytest.MonkeyPatch,
) -> None:
    other(df).write_parquet(paths[1])
    # The files are read at once, and errors are raised at once.
    actual = outcome(lambda: pl.read_parquet(paths))
    dfs = [pl.read_parquet(path) for path in paths]
    actual_concat = outcome(lambda: pl.concat(dfs))
    actual_relaxed = outcome(lambda: pl.concat(dfs, how="diagonal_relaxed"))

    plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", "inf")
    assert_same(actual, outcome(lambda: pl.read_parquet(paths)))
    dfs = [pl.read_parquet(path) for path in paths]
    assert_same(actual_concat, outcome(lambda: pl.concat(dfs)))
    expected_relaxed = outcome(lambda: pl.concat(dfs, how="diagonal_relaxed"))
    assert_same(actual_relaxed, expected_relaxed)


def test_directories_with_columns_in_their_names(tmp_path: Path) -> None:
    df = pl.DataFrame(
        {"a": range(6), "year": [2020] * 3 + [2021] * 3, "b": ["x", "x", "y"] * 2}
    )
    stored = pl.DataFrame({"a": range(6), "year": [0] * 6})
    for (year, b), part in df.group_by("year", "b", maintain_order=True):
        (tmp_path / f"year={year}" / f"b={b}").mkdir(parents=True)
        # The names of the directories win.
        part = stored.join(part, on="a", how="semi")
        part.write_parquet(tmp_path / f"year={year}" / f"b={b}" / "0.parquet")

    pattern = str(tmp_path / "*" / "*" / "*.parquet")
    schema = {"year": pl.Int16, "b": pl.Categorical}
    for actual, expected in [
        (pl.read_parquet(tmp_path), df),
        (pl.read_parquet(tmp_path, columns=["b", "a"]), df.select("b", "a")),
        (pl.read_parquet(tmp_path, hive_partitioning=False), stored),
        # A glob pattern does not read the names by default.
        (pl.read_parquet(pattern), stored),
        (pl.read_parquet(pattern, hive_partitioning=True), df),
        (pl.read_parquet(tmp_path, hive_schema=schema), df.cast(schema)),  # type: ignore[arg-type]
    ]:
        assert is_deferred(actual)
        name = expected.columns[-1]
        for _ in range(10):
            assert_series_equal(actual[name], expected[name])
            assert_frame_equal(
                actual.sort(name, descending=True), expected.sort(name, descending=True)
            )
            assert_frame_equal(
                actual.filter(pl.col("a") > 2), expected.filter(pl.col("a") > 2)
            )
            assert_frame_equal(
                actual.select(name).unique(maintain_order=True),
                expected.select(name).unique(maintain_order=True),
            )
        assert_frame_equal(
            pickle.loads(pickle.dumps(actual.lazy())).collect(), expected
        )
        assert is_deferred(actual)
        assert_frame_equal(actual, expected)


def test_missing_files(paths: list[Path], plmonkeypatch: pytest.MonkeyPatch) -> None:
    empty = paths[0].parent / "empty"
    empty.mkdir()
    sources: list[Any] = [
        [],
        [*paths, empty / "x.parquet"],
        empty,
        empty / "*.parquet",
        empty / "x.parquet",
    ]
    actual = [outcome(lambda source=s: pl.read_parquet(source)) for s in sources]
    plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", "inf")
    expected = [outcome(lambda source=s: pl.read_parquet(source)) for s in sources]
    assert actual == expected


@pytest.mark.parametrize("how", ["vertical", "diagonal", "vertical_relaxed"])
@pytest.mark.parametrize("rechunk", [False, True])
def test_concat(
    paths: list[Path], df: pl.DataFrame, how: ConcatMethod, rechunk: bool
) -> None:
    dfs = [pl.read_parquet(path) for path in paths]
    result = pl.concat(dfs, how=how, rechunk=rechunk)
    assert is_deferred(result)
    assert all(is_deferred(part) for part in dfs)
    assert result.shape == df.shape
    for _ in range(3):
        assert_frame_equal(
            result.group_by("b").agg(pl.col("a").sum()).sort("b"),
            df.group_by("b").agg(pl.col("a").sum()).sort("b"),
        )
        assert is_deferred(result)
    if rechunk:
        assert result["a"].n_chunks() == 1
        assert result.n_chunks() == 1
    assert_frame_equal(result, df)

    # The parts can still be used, also in other results.
    assert_frame_equal(dfs[0], df.head(300))
    twice = pl.concat([dfs[0].filter(pl.col("a") > 5), result, dfs[0]])
    expected = pl.concat([df.slice(6, 294), df, df.head(300)])
    assert_frame_equal(twice, expected)


def test_vstack(paths: list[Path], df: pl.DataFrame) -> None:
    parts = [pl.read_parquet(path) for path in paths]
    result = parts[0]
    for part in parts[1:]:
        result = result.vstack(part)
    assert is_deferred(result)
    assert_frame_equal(result, df)
    with pytest.raises(ShapeError):
        parts[0].vstack(parts[1].drop("a"))

    result = parts[0].clone()
    for part in parts[1:]:
        assert result.vstack(part, in_place=True) is result
    assert is_deferred(result)
    assert_frame_equal(result, df)
    assert_frame_equal(parts[0], df.head(300))


def test_concat_many(path: Path, df: pl.DataFrame) -> None:
    # One at a time.
    result = pl.read_parquet(path)
    for _ in range(100):
        result = pl.concat([result, pl.read_parquet(path)])
    assert is_deferred(result)
    assert result.height == 101 * N
    assert result["a"].sum() == 101 * sum(range(N))
    assert_frame_equal(result, pl.concat([df] * 101))

    # The plan of each part has several operations.
    def prepare(df: pl.DataFrame, i: int) -> pl.DataFrame:
        return df.filter(pl.col("a") % 100 == i).with_columns(i=pl.col("a") + i)

    result = pl.concat([prepare(pl.read_parquet(path), i) for i in range(100)])
    expected = pl.concat([prepare(df, i) for i in range(100)])
    assert is_deferred(result)
    assert_frame_equal(result.sort("d", "i"), expected.sort("d", "i"))
    assert_frame_equal(result, expected)


@pytest.mark.parametrize("n_rows", [1, 2])
@pytest.mark.parametrize("descending", [False, True])
def test_concat_of_single_rows_counts_as_sorted(
    tmp_path: Path, n_rows: int, descending: bool
) -> None:
    dfs = [
        pl.DataFrame({"i": range(i * n_rows, (i + 1) * n_rows), "a": [1] * n_rows})
        for i in range(4)
    ]
    for i, df in enumerate(dfs):
        df.write_parquet(tmp_path / f"{i}.parquet")
    expected = pl.concat(dfs).sort("a", descending=descending)
    for df in [
        pl.read_parquet(tmp_path),
        pl.concat([pl.read_parquet(tmp_path / f"{i}.parquet") for i in range(4)]),
    ]:
        assert is_deferred(df)
        assert_frame_equal(df.sort("a", descending=descending), expected)


def test_small_files_are_kept_in_memory_until_there_are_many(
    paths: list[Path], plmonkeypatch: pytest.MonkeyPatch
) -> None:
    size = 300 * (3 * 8 + 16)
    plmonkeypatch.setattr(_deferred, "MIN_SMALL_SIZE", size // 2)
    plmonkeypatch.setattr(_deferred, "_small_files_size", 0)
    plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", str(1.5 * size / 1024 / 1024))
    dfs = [pl.read_parquet(paths[0]) for _ in range(4)]
    assert all(is_deferred(df) for df in dfs)
    for df in dfs:
        for _ in range(3):
            assert df.select(pl.col("a").sum()).item() == sum(df["a"])
    are_read = [df._deferred._contents is not None for df in dfs]  # type: ignore[union-attr]
    assert are_read == [True, True, False, False]
    # This one is too small.
    assert not is_deferred(pl.read_parquet(paths[1]))


@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_lazy_plans_of_results(
    path: Path,
    df: pl.DataFrame,
    tmp_path: Path,
    engine: EngineType,
    compress: bool,
    plmonkeypatch: pytest.MonkeyPatch,
) -> None:
    if compress:
        plmonkeypatch.setenv("PEREG_COMPRESS_MIN_MB", "0")
    result = pl.read_parquet(path).filter(pl.col("a") > 10)
    lf = result.lazy()
    assert is_deferred(result)
    path.unlink()
    df = df.filter(pl.col("a") > 10)
    for query in [
        lambda lf: lf,
        lambda lf: lf.head(5),
        lambda lf: lf.slice(20, 5).select("d"),
        lambda lf: lf.tail(5),
        lambda lf: lf.select(pl.len()),
        lambda lf: lf.filter(pl.col("b") == 3).select("a"),
        lambda lf: lf.sort("d", descending=True).head(7),
        lambda lf: lf.join(lf.select("a", x="b"), on="a", maintain_order="left"),
        lambda lf: pl.concat([lf, lf.filter(pl.col("b") == 3)]),
        lambda lf: lf.with_row_index().select("index", "c"),
    ]:
        expected = query(df.lazy()).collect()
        assert_frame_equal(query(lf).collect(engine=engine), expected)
        for actual in pl.collect_all([query(lf), query(lf)], engine=engine):
            assert_frame_equal(actual, expected)
        query(lf).sink_parquet(tmp_path / "out.parquet", engine=engine)
        assert_frame_equal(pl.read_parquet(tmp_path / "out.parquet"), expected)
        assert query(lf).collect_schema() == expected.schema
        copy = pickle.loads(pickle.dumps(query(lf)))
        assert_frame_equal(copy.collect(engine=engine), expected)
    assert is_deferred(result)


def test_error_shows_the_plan(path: Path) -> None:
    lf = pl.read_parquet(path).lazy().select(pl.col("nope"))
    with pytest.raises(ColumnNotFoundError, match="Resolved plan until failure"):
        lf.collect()


ONE = pl.Series("one", [1])
TWO = pl.Series("two", [1, 2])


@pytest.mark.parametrize(
    "operation",
    [
        lambda df: df.with_columns(ONE),
        lambda df: df.with_columns(x=pl.lit(ONE) + 1),
        lambda df: df.with_columns(ONE, TWO),
        lambda df: df.with_columns(x=pl.col("a") + ONE),
        lambda df: df.with_columns(x=pl.col("a").gather(ONE)),
        lambda df: df.with_columns(x=pl.col("a").head(1)),
        lambda df: df.with_columns(x=pl.coalesce(ONE, 3)),
        lambda df: df.with_columns(x=pl.int_range(0, 1)),
        lambda df: df.with_columns(x=pl.int_range(pl.len())),
        lambda df: df.with_columns(x=pl.int_range(1, pl.len() + 1)),
        lambda df: df.with_columns(x=pl.int_range(pl.len() - 1, pl.len())),
        lambda df: df.with_columns(x=pl.date_range(date(2020, 1, 1), date(2020, 1, 1))),
        lambda df: df.head(1).with_columns(ONE),
        lambda df: df.filter(pl.col("a") < 0).with_columns(ONE),
        lambda df: df.filter(pl.col("a") < 0).select("a", ONE),
        lambda df: df.select(ONE, TWO),
        lambda df: df.select(ONE, pl.col("a").sum()),
        lambda df: df.select(pl.col("a").gather(ONE), pl.col("b").gather(TWO)),
        lambda df: df.select(pl.int_range(0, 1), x=pl.int_range(0, 5)),
        lambda df: df.sort(ONE),
        lambda df: df.sort("a", ONE),
        lambda df: df.sort(TWO),
        lambda df: df.sort(pl.lit(1)),
        lambda df: df.sort(pl.col("a").head(1)),
        lambda df: df.sort(pl.Series(range(N, 0, -1))),
        lambda df: df.top_k(3, by=["a", ONE]),
        lambda df: df.group_by(ONE).len(),
        lambda df: df.group_by(TWO).len(),
        lambda df: df.group_by(pl.lit(1)).len(),
        lambda df: df.group_by("b", ONE).len().sort("b"),
        lambda df: df.group_by(pl.col("a").head(1)).len(),
        lambda df: df.group_by(pl.col("a").sum()).len(),
        lambda df: df.group_by(pl.int_range(0, 1)).len(),
        lambda df: df.group_by(pl.Series([1, 2] * (N // 2))).agg("a").sort("literal"),
        lambda df: df.group_by("b").agg(ONE).sort("b"),
        lambda df: df.filter(pl.Series([True])),
        lambda df: df.filter((pl.col("a") > 0).head(1)),
    ],
)
@pytest.mark.parametrize("prepare", [lambda df: df, lambda df: df.sort("b")])
def test_columns_with_another_height(
    path: Path,
    df: pl.DataFrame,
    prepare: Callable[[pl.DataFrame], pl.DataFrame],
    operation: Callable[[pl.DataFrame], Any],
) -> None:
    deferred = prepare(pl.read_parquet(path))
    assert is_deferred(deferred)
    expected = prepare(df)
    assert_same(
        outcome(lambda: operation(deferred)), outcome(lambda: operation(expected))
    )


@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize("operation", OPERATIONS)
def test_same_results_in_memory(
    df: pl.DataFrame,
    operation: Callable[[pl.DataFrame], Any],
    compress: bool,
    plmonkeypatch: pytest.MonkeyPatch,
) -> None:
    """Operations on DataFrames that do not come from a file."""
    # The chunks matter for the last digits of float sums.
    df = pl.concat([df[:300], df[300:]], rechunk=False)
    others = [df, df.sort("d"), df.with_columns(pl.col("a").shuffle(seed=1))]
    expected = [outcome(lambda: operation(df)) for df in others]  # noqa: B023
    plmonkeypatch.setattr(_deferred, "_is_large_operation", IS_LARGE_OPERATION)
    plmonkeypatch.setattr(_deferred, "_is_large", IS_LARGE)
    if compress:
        plmonkeypatch.setenv("PEREG_COMPRESS_MIN_MB", "0")
    for other, expected_result in zip(others, expected, strict=True):
        assert_same(outcome(lambda: operation(other)), expected_result)  # noqa: B023


@pytest.mark.parametrize("operation", OPERATIONS)
def test_same_results_for_text(
    df: pl.DataFrame,
    tmp_path: Path,
    operation: Callable[[pl.DataFrame], Any],
) -> None:
    df.write_csv(tmp_path / "data.csv")
    actual = pl.read_csv(tmp_path / "data.csv")
    assert is_deferred(actual)
    # Later changes of the file do not matter.
    (tmp_path / "data.csv").write_text("a,b\n1,x\n")
    for _ in range(2):
        assert_same(outcome(lambda: operation(actual)), outcome(lambda: operation(df)))


@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize("compression", ["uncompressed", "lz4", "zstd"])
def test_same_results_for_ipc(
    df: pl.DataFrame,
    tmp_path: Path,
    compression: Any,
    operation: Callable[[pl.DataFrame], Any],
    plmonkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "data.arrow"
    df.write_ipc(path, compression=compression, record_batch_size=130)
    actual = pl.read_ipc(path)
    assert is_deferred(actual)
    plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", "inf")
    expected = pl.read_ipc(path)
    assert not is_deferred(expected)
    expected_result = outcome(lambda: operation(expected))
    plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", "0")
    for _ in range(2):
        assert_same(outcome(lambda: operation(actual)), expected_result)
    assert actual.n_chunks("all") == expected.n_chunks("all")


@pytest.mark.parametrize(
    "read",
    [
        lambda path: pl.read_parquet(path / "data.parquet", n_rows=750),
        lambda path: pl.read_parquet(path / "data.parquet").slice(150, 700),
        lambda path: pl.read_parquet(path / "data.parquet").rechunk(),
        lambda path: pl.read_ipc(path / "data.arrow", n_rows=750),
        lambda path: pl.read_ipc(path / "data.arrow", row_index_name="n"),
        lambda path: pl.read_ipc((path / "data.arrow").read_bytes()),
        lambda path: pl.read_ipc(path / "data.arrow").with_columns(z=pl.col("x") * 2),
        lambda path: pl.read_ipc(path / "data.arrow").rechunk(),
    ],
)
def test_contents_have_the_same_chunks(
    tmp_path: Path,
    read: Callable[[Path], pl.DataFrame],
    plmonkeypatch: pytest.MonkeyPatch,
) -> None:
    df = pl.select(x=1 / pl.int_range(1, 1001), c=pl.int_range(1000) % 7)
    df.write_parquet(tmp_path / "data.parquet", row_group_size=100)
    df.write_ipc(tmp_path / "data.arrow", record_batch_size=100)

    actual = read(tmp_path)
    assert is_deferred(actual)
    actual._df  # Reads everything.
    plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", "inf")
    expected = read(tmp_path)
    assert not is_deferred(expected)
    assert actual.n_chunks("all") == expected.n_chunks("all")
    assert actual.n_chunks() == expected.n_chunks()
    # Each chunk is added up on its own.
    assert actual.sum().equals(expected.sum())
    assert actual["x"].sum() == expected["x"].sum()


TEXT = "a,b,c,d\n" + "".join(
    f"{i},{i / 8},2020-01-{i % 28 + 1:02},{'x' * (i % 5)}\n" for i in range(5000)
)


@pytest.mark.parametrize(
    "read",
    [
        lambda path: pl.read_csv(path),
        lambda path: pl.read_csv(path, try_parse_dates=True),
        lambda path: pl.read_csv(path, columns=["d", "a"]),
        lambda path: pl.read_csv(path, columns=[2, 0]),
        lambda path: pl.read_csv(path, new_columns=["x", "y"]),
        lambda path: pl.read_csv(path, has_header=False),
        lambda path: pl.read_csv(path, n_rows=4000),
        lambda path: pl.read_csv(path, skip_rows=10, has_header=False),
        lambda path: pl.read_csv(path, row_index_name="n", row_index_offset=3),
        lambda path: pl.read_csv(path, schema_overrides={"a": pl.String}),
        lambda path: pl.read_csv(path, null_values=["7", "xx"]),
        lambda path: pl.read_csv(path, include_file_paths="path"),
        lambda path: pl.read_csv([path, path]),
        lambda path: pl.read_csv(path.parent / "*.csv"),
        lambda path: pl.read_csv(path.read_bytes()),
        lambda path: pl.read_csv(io.BytesIO(path.read_bytes())),
        lambda path: pl.read_csv(path, encoding="latin1"),
        # These fail.
        lambda path: pl.read_csv(path, schema_overrides={"b": pl.Int64}),
        lambda path: pl.read_csv(path, schema_overrides={"d": pl.Float64}),
        lambda path: pl.read_csv(path, columns=["e"]),
        lambda path: pl.read_csv(path.parent / "missing.csv"),
        # These start to fail or change late in the file.
        lambda path: pl.read_csv(path, separator=";", infer_schema_length=1),
        lambda path: pl.read_ndjson(path.with_suffix(".jsonl")),
        lambda path: pl.read_ndjson(path.with_suffix(".jsonl"), schema={"a": pl.Int8}),
        lambda path: pl.read_ndjson(path),
        lambda path: pl.read_lines(path),
    ],
)
def test_text_files(
    tmp_path: Path, read: Callable[[Path], Any], plmonkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "data.csv"
    path.write_text(TEXT)
    lines = (f'{{"a": {i}, "b": [{i}, null], "c": "{i % 9}"}}\n' for i in range(5000))
    path.with_suffix(".jsonl").write_text("".join(lines))

    actual = outcome(lambda: read(path))
    if isinstance(actual, pl.DataFrame):
        assert is_deferred(actual)
        first = [actual.head(3), actual.max(), actual.height]
    plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", "inf")
    expected = outcome(lambda: read(path))
    if isinstance(expected, pl.DataFrame):
        assert not is_deferred(expected)
        assert_same(first, [expected.head(3), expected.max(), expected.height])
    assert_same(actual, expected)


@pytest.fixture
def cells(tmp_path: Path, plmonkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any]:
    """The rows of a pivot in memory, and deferred."""
    n = pl.int_range(3000)
    order = (n * 7919) % 3001
    pl.select(
        text=pl.when(order % 6 != 0).then(pl.format("t {}", order % 6)),
        float=pl.Series([0.0, -0.0, math.nan, None, 1.5]).gather(order % 5),
        day=pl.lit(date(2020, 1, 1)) + pl.duration(days=order % 4),
        flag=order % 3 == 0,
        category=pl.format("c {}", order % 4).cast(pl.Categorical),
        a=pl.when(order % 11 != 0).then(order),
        b=(order % 100).cast(pl.Int8),
        c=(order / 7).cast(pl.Float32),
        d=pl.when(order % 5 > 0).then(order.cast(pl.Decimal(10, 2))),
        e=pl.format("text {}", order),
        f=order.cast(pl.Duration("ms")),
    ).write_parquet(tmp_path / "cells.parquet", row_group_size=700)
    deferred = pl.read_parquet(tmp_path / "cells.parquet")
    assert is_deferred(deferred)
    plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", "inf")
    return pl.read_parquet(tmp_path / "cells.parquet"), deferred


@pytest.mark.parametrize(
    ("pivot", "computes_cells"),
    [
        *(
            (
                lambda df, f=f: df.drop("float").pivot(
                    "text", index="day", aggregate_function=f
                ),
                True,
            )
            for f in ("first", "last", "min", "max", "len")
        ),
        *(
            (
                lambda df, f=f: df.pivot(
                    "text",
                    index="float",
                    values=["a", "b", "c", "d", "f", "flag"],
                    aggregate_function=f,
                ),
                True,
            )
            for f in ("sum", "mean", "median")
        ),
        (lambda df: df.pivot("float", index="text", values="a"), None),
        (lambda df: df.pivot(["text", "flag"], index=["day", "float"]), None),
        (
            lambda df: (
                df.unique("day", keep="first", maintain_order=True)
                .sort("a")
                .pivot("day", index="flag", values="a")
            ),
            False,
        ),
        (
            lambda df: df.pivot(
                ["day", "category"],
                index=["text", "float"],
                values="a",
                aggregate_function="sum",
            ),
            True,
        ),
        (
            lambda df: df.pivot(
                "category",
                index=cs.boolean(),
                values=["a", "c"],
                aggregate_function="len",
                sort_columns=True,
                separator=":",
            ),
            True,
        ),
        (
            lambda df: df.pivot(
                "text",
                on_columns=["t 5", "missing", None],
                index="day",
                values="b",
                aggregate_function="sum",
                column_naming="combine",
            ),
            True,
        ),
        (
            lambda df: df.select("text", "flag", "a").pivot(
                "text", values="a", aggregate_function="max"
            ),
            True,
        ),
        (
            lambda df: df.pivot(
                "text", index="day", values="a", aggregate_function=pl.element().max()
            ),
            False,
        ),
        # A column of values can be a key too.
        (
            lambda df: df.pivot(
                "text", index="day", values="text", aggregate_function="len"
            ),
            False,
        ),
        # There are as many cells as rows.
        (
            lambda df: df.pivot(
                "text", index="e", values="a", aggregate_function="first"
            ),
            False,
        ),
        # These fail.
        (
            lambda df: df.pivot(
                "text", index="day", values="e", aggregate_function="mean"
            ),
            None,
        ),
        (
            lambda df: df.pivot(
                "text", index="day", values="category", aggregate_function="sum"
            ),
            None,
        ),
        (lambda df: df.pivot("x", index="day", aggregate_function="sum"), None),
        (lambda df: df.pivot("text", aggregate_function="sum"), None),
        (
            lambda df: df.pivot(
                "text", index="day", values="a", aggregate_function="item"
            ),
            None,
        ),
        (
            lambda df: df.pivot(
                "text", index="day", values="a", aggregate_function="count"
            ),
            None,
        ),
    ],
)
def test_pivot(
    cells: tuple[pl.DataFrame, pl.DataFrame],
    pivot: Callable[[pl.DataFrame], Any],
    computes_cells: bool | None,
    plmonkeypatch: pytest.MonkeyPatch,
) -> None:
    computed = []

    def pivot_cells(*args: Any) -> Any:
        computed.append(original(*args))
        return computed[-1]

    original = _deferred.pivot_cells
    plmonkeypatch.setattr(_deferred, "pivot_cells", pivot_cells)
    df, deferred = cells
    expected = outcome(lambda: pivot(df))
    computed.clear()
    plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", "0")
    actual = outcome(lambda: pivot(deferred))
    if isinstance(expected, tuple):
        # Several cells are not valid, and any of them can raise the error.
        assert actual[0] == expected[0]
    else:
        # The order in which the rows of a cell are added is not the same.
        assert_frame_equal(actual, expected, rel_tol=1e-5)
        assert str(actual.select(cs.exclude(cs.float()))) == str(
            expected.select(cs.exclude(cs.float()))
        )
    assert any(cells is not None for cells in computed) == bool(computes_cells)
    assert isinstance(expected, tuple) == (computes_cells is None)


@pytest.mark.parametrize("compression", ["uncompressed", "lz4", "zstd"])
@pytest.mark.parametrize(
    "read",
    [
        lambda path: pl.read_ipc(path),
        lambda path: pl.read_ipc(str(path), columns=["d", "a"]),
        lambda path: pl.read_ipc(path, columns=[2, 0]),
        lambda path: pl.read_ipc(path, n_rows=4000),
        lambda path: pl.read_ipc(path, row_index_name="n", row_index_offset=3),
        lambda path: pl.read_ipc(path.parent / "*.arrow"),
        lambda path: pl.read_ipc(path.read_bytes()),
        lambda path: pl.read_ipc(io.BytesIO(path.read_bytes())),
        lambda path: pl.read_ipc(path).select("a", "sorted").tail(1700),
        lambda path: pl.read_ipc(path).filter(pl.col("a") % 1500 < 9),
        lambda path: pl.read_ipc(path).select("d").unnest("d")[900:1100],
        lambda path: pl.read_ipc(path, columns=["e", "f", "g"]),
        lambda path: pl.read_ipc(path)[["h", "i"]][990:1010],
        lambda path: pl.read_ipc(path).group_by("g").agg(pl.len()).sort("g"),
        lambda path: pl.read_ipc(path, columns=["a", "b", "g"]).n_chunks("all"),
        lambda path: pl.read_ipc(path, n_rows=2500)["a"].chunk_lengths(),
        lambda path: pl.read_ipc(path.read_bytes())["b"].chunk_lengths(),
        lambda path: pl.read_ipc(path, columns=["a"]).n_chunks(),
        lambda path: pl.read_ipc(path)["sorted"].flags,
        lambda path: pl.read_ipc(path).sort("sorted").head(3000),
        # These fail.
        lambda path: pl.read_ipc(path, columns=["x"]),
        lambda path: pl.read_ipc(path.parent / "missing.arrow"),
        lambda path: pl.read_ipc(path.read_bytes()[:-1000]),
        lambda path: pl.read_ipc(b"damaged" * 1000),
    ],
)
@pytest.mark.parametrize("has_dictionaries", [False, True])
def test_ipc_files(
    tmp_path: Path,
    has_dictionaries: bool,
    compression: Any,
    read: Callable[[Path], Any],
    plmonkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "data.arrow"
    n = pl.int_range(5000)
    pl.select(
        a=n,
        b=pl.when(n % 7 != 0).then(n / 8),
        # Files with dictionaries are read at once.
        c=pl.format("text {}", n % 9).cast(
            pl.Categorical if has_dictionaries else pl.String
        ),
        d=pl.struct(x=n, y=pl.concat_list(n, n)),
        e=pl.concat_list(pl.format("a longer text {}", n), pl.lit("")),
        f=pl.concat_arr(n, n + 1),
        g=pl.when(n % 5 != 0).then(pl.format("one more long text {}", n % 11)),
        h=pl.lit(None),
        i=pl.format("binary data {}", n).cast(pl.Binary),
        sorted=n.sort(descending=True),
        when=pl.lit(datetime(2020, 1, 1)) + pl.duration(minutes=n),
    ).write_ipc(path, compression=compression, record_batch_size=1000)

    actual = outcome(lambda: read(path))
    if isinstance(actual, pl.DataFrame):
        assert is_deferred(actual)
    plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", "inf")
    expected = outcome(lambda: read(path))
    if isinstance(expected, pl.DataFrame):
        assert not is_deferred(expected)
    assert_same(actual, expected)


def test_small_text_files(tmp_path: Path, plmonkeypatch: pytest.MonkeyPatch) -> None:
    plmonkeypatch.setattr(_deferred, "_small_files_size", 0)
    path = tmp_path / "data.csv"
    path.write_text(TEXT)
    n_bytes = pl.read_csv(path).estimated_size()
    plmonkeypatch.setattr(_deferred, "MIN_SMALL_SIZE", n_bytes // 4)
    plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", str(1.5 * n_bytes / 1024 / 1024))
    actual = [is_deferred(pl.read_csv(path)) for _ in range(4)]
    assert actual == [False, False, True, True]
    plmonkeypatch.setattr(_deferred, "MIN_SMALL_SIZE", 2 * len(TEXT))
    assert not is_deferred(pl.read_csv(path))


def test_wrapping_cast_of_sorted_column() -> None:
    df = pl.DataFrame({"a": [-1, 100, 200, 300]}, schema={"a": pl.Int16}).sort("a")
    wrapped = df["a"].cast(pl.Int8, wrap_numerical=True)
    assert wrapped.to_list() == [-1, 100, -56, 44]
    assert wrapped.sort().to_list() == [-56, -1, 44, 100]
    # The flag is kept if all values fit.
    assert df["a"].head(2).cast(pl.Int8, wrap_numerical=True).flags["SORTED_ASC"]
    assert df["a"].cast(pl.Int32, wrap_numerical=True).flags["SORTED_ASC"]
    floats = (
        pl.Series([1.5, 2.5, float("nan")]).sort().cast(pl.Int8, wrap_numerical=True)
    )
    assert floats.sort().to_list() == [0, 1, 2]


@pytest.mark.parametrize("length", [7, 16, 40])
@pytest.mark.parametrize("descending", [False, True])
def test_sort_long_strings(
    tmp_path: Path, length: int, descending: bool, plmonkeypatch: pytest.MonkeyPatch
) -> None:
    plmonkeypatch.setenv("PEREG_COMPRESS_MIN_MB", "0")
    # So many that they are divided into ranges, by as many bytes of the keys as fit.
    n = 1_200_000
    row = pl.int_range(n)
    df = pl.select(
        s=(row * 7919 % n).cast(pl.String).str.zfill(7) + "x" * (length - 7),
        row=row,
    )
    path = tmp_path / "strings.parquet"
    df.write_parquet(path)
    result = pl.read_parquet(path).sort("s", descending=descending)
    assert is_deferred(result)
    order = range(n - 1, -1, -1) if descending else range(n)
    assert result["s"].str.head(7).cast(pl.Int64).to_list() == list(order)
    assert_frame_equal(result, df.sort("s", descending=descending))


@pytest.fixture
def groups() -> pl.DataFrame:
    n = 4000
    rng = np.random.default_rng(5)
    row = pl.int_range(n)
    # Few different values, so that most of them are found in several rows of a group.
    few = pl.Series(rng.integers(0, 5, n))
    value = pl.Series(rng.normal(size=n))
    return pl.select(
        g=pl.Series(rng.integers(0, 30, n)),
        many=pl.Series(rng.integers(0, 3000, n)),
        row=row,
        few=few,
        null=pl.when(few != 1).then(few),
        f16=(few / 2).cast(pl.Float16),
        nan=pl.when(few != 2).then(value).otherwise(pl.lit(math.nan)),
        value=value,
        constant=pl.when(row % 7 != 0).then(1.5),
        # All values of the group 3 are missing.
        bool=pl.when(pl.Series(rng.integers(0, 30, n)) != 3).then(few > 0),
        text=few.cast(pl.String),
        category=few.cast(pl.String).cast(pl.Categorical),
        time=pl.lit(datetime(2024, 1, 1))
        + pl.duration(microseconds=few * 10**15 + row),
        duration=pl.duration(milliseconds=few * 10**11 + row),
    )


GROUP_BY_AGGREGATIONS: list[Callable[[], Any]] = [
    # Which of several rows with the same value is picked.
    lambda: [
        getattr(pl.col("row"), f"{f}_by")(by).alias(f"{f} {by}")
        for f in ["min", "max"]
        for by in ["few", "null", "f16", "bool", "text", "category", "time", "nan"]
    ],
    lambda: [cs.exclude("g", "many", "category").arg_min()],
    lambda: [cs.exclude("g", "many", "category").arg_max()],
    lambda: [pl.col("row").sort_by("few").last()],
    lambda: [pl.col("row").sort_by("text", descending=True).first()],
    lambda: [pl.col("row").top_k_by("few", 3), pl.col("few").arg_sort().last()],
    lambda: [pl.all().first().name.suffix("_first"), pl.all().last()],
    lambda: [
        pl.all().first(ignore_nulls=True),
        pl.col("few").mode(maintain_order=True).first().alias("mode"),
    ],
    # Estimates and combinations of bits.
    lambda: [pl.col("row", "text", "value").approx_n_unique()],
    lambda: [pl.col("value").approx_quantile(0.3)],
    lambda: [pl.col("bool", "few", "null").bitwise_and()],
    lambda: [pl.col("bool", "few", "null").bitwise_or()],
    lambda: [pl.col("bool", "few", "null").bitwise_xor()],
    # Special values.
    lambda: [
        f("value", by).alias(f"{f.__name__} {by}")
        for f in [pl.corr, pl.cov]
        for by in ["constant", "nan", "null", "value"]
    ],
    lambda: [cs.numeric().exclude("g", "many").skew()],
    lambda: [cs.numeric().exclude("g", "many").kurtosis(bias=False)],
    lambda: [cs.numeric().exclude("g", "many").std(ddof=3)],
    lambda: [cs.numeric().exclude("g", "many").quantile(0.3, "linear")],
    lambda: [cs.numeric().exclude("g", "many").median(), pl.len()],
    lambda: [cs.numeric().exclude("g", "many").n_unique()],
    lambda: [cs.numeric().exclude("g", "many").sum()],
    # The sums do not fit.
    lambda: [(pl.col("f16") * 5000 + 1).entropy().alias("large")],
    lambda: [(pl.col("few") * 1e38 + 1).cast(pl.Float32).entropy().alias("large")],
    lambda: [cs.exclude("g", "many").null_count(), pl.col("value").entropy()],
    # Only some of the first or last rows are needed.
    lambda: [pl.all().head(2)],
    lambda: [pl.all().tail(3)],
    lambda: [pl.col("row", "text").slice(1, 2), pl.col("value").slice(-3, 2)],
    lambda: [pl.first("row", "text"), pl.col("nan").tail(1), pl.col("null").head(0)],
    lambda: [pl.col("row").head(2).sum() + pl.last("row"), pl.lit(1).alias("one")],
    lambda: [pl.col("row").head(2), pl.len()],
    lambda: [pl.col("row").head(2), pl.last("text", ignore_nulls=True)],
    lambda: [pl.col("row").head(pl.len() // 2), pl.col("value").slice(2)],
    # Lists of all values, and the numbers of distinct ones.
    lambda: [pl.all()],
    lambda: [pl.all().n_unique()],
    lambda: [pl.struct("row", "text").alias("struct"), pl.col("bool").implode()],
    # The rows of a group do not matter.
    list,
    lambda: [pl.len()],
    lambda: [pl.lit(pl.Series("one", [1]))],
]


@pytest.mark.parametrize("sorted_by", [None, "few", "f16", "text", "g", "-few"])
@pytest.mark.parametrize("key", ["g", "many"])
@pytest.mark.parametrize(
    "variables",
    [
        {},
        {"PEREG_COMPRESS_MIN_MB": "0"},
        # The two ways to aggregate groups, in many small parts.
        {"POLARS_IDEAL_MORSEL_SIZE": "150", "POLARS_GROUP_BY_SAMPLE_ROWS": "0"},
        {
            "POLARS_IDEAL_MORSEL_SIZE": "150",
            "POLARS_PARTITIONED_GROUP_BY_MIN_BYTES": "0",
        },
    ],
    ids=["plain", "compressed", "streaming", "partitioned"],
)
def test_group_by_aggregations(
    tmp_path: Path,
    groups: pl.DataFrame,
    sorted_by: str | None,
    key: str,
    variables: dict[str, str],
    plmonkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "groups.parquet"
    groups.write_parquet(path, row_group_size=700)

    def compute(df: pl.DataFrame) -> list[Any]:
        if sorted_by is not None:
            by, descending = sorted_by.strip("-"), sorted_by.startswith("-")
            df = df.sort(by, descending=descending, maintain_order=True)
        return [
            outcome(lambda: df.group_by(key).agg(aggregation()).sort(key))  # noqa: B023
            for aggregation in GROUP_BY_AGGREGATIONS
        ]

    expected = compute(groups)
    for name, value in variables.items():
        plmonkeypatch.setenv(name, value)
    deferred = pl.read_parquet(path)
    assert is_deferred(deferred)
    for i, (a, e) in enumerate(zip(compute(deferred), expected, strict=True)):
        if isinstance(e, tuple):
            assert a == e, i
            continue
        # The order in which floats are added can differ.
        assert_frame_equal(a, e, rel_tol=1e-9, abs_tol=1e-11)
        exact = cs.exclude(cs.float())
        assert a.select(exact).equals(e.select(exact)), i


ORDERED_GROUP_BYS: list[Callable[[pl.DataFrame, str], Any]] = [
    lambda df, key: df.group_by(key).head(2),
    lambda df, key: df.group_by(key).tail(2),
    lambda df, key: df.group_by(key, maintain_order=True).tail(1),
    lambda df, key: df.group_by(key).agg(pl.len(), pl.first("row")),
    lambda df, key: df.group_by(key).agg("row"),
    lambda df, key: df.group_by(key).agg(pl.col("value").median()),
    lambda df, key: df.group_by(key).len(),
    lambda df, key: df.group_by(key).having(pl.len() > 2).first(),
    lambda df, key: [k for k, _ in df.group_by(key)],
    lambda df, key: df.unique(key).select(key),
    lambda df, key: df.unique(key).group_by(key).len(),
    lambda df, key: df.filter(pl.col("row") > 50).group_by(k=key).agg(pl.last("row")),
    # A group-by of groups
    lambda df, key: df.group_by(key).len().group_by(key).agg(pl.sum("len")),
    lambda df, key: (
        df.group_by(key, "bool", maintain_order=True).len().group_by(key).agg("len")
    ),
    # The streaming engine returns sorted groups in their order too.
    lambda df, key: df.lazy().group_by(key).agg(pl.first("row")).collect(),
    lambda df, key: (
        df.lazy().filter(pl.col("row") > 50).group_by(key).agg(pl.len()).collect()
    ),
]


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("nulls_last", [False, True])
@pytest.mark.parametrize("morsel_size", ["150", "100000"])
def test_group_by_keeps_order_of_sorted_keys(
    tmp_path: Path,
    groups: pl.DataFrame,
    descending: bool,
    nulls_last: bool,
    morsel_size: str,
    plmonkeypatch: pytest.MonkeyPatch,
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", morsel_size)
    path = tmp_path / "groups.parquet"
    groups.write_parquet(path, row_group_size=700)
    for key in ("g", "many", "few", "null", "time", "nan"):
        actual, expected = (
            df.sort(
                key, descending=descending, nulls_last=nulls_last, maintain_order=True
            )
            for df in (pl.read_parquet(path), groups)
        )
        assert is_deferred(actual)
        for i, function in enumerate(ORDERED_GROUP_BYS):
            a, e = function(actual, key), function(expected, key)
            if isinstance(e, pl.DataFrame):
                assert_frame_equal(a, e)
            else:
                assert str(a) == str(e), (key, i)


@pytest.mark.parametrize("first", [False, True])
def test_group_by_order_of_booleans(tmp_path: Path, first: bool) -> None:
    path = tmp_path / "data.parquet"
    row = pl.Series("row", range(5000))
    pl.DataFrame({"row": row, "b": (row % 3 == 0) == first}).write_parquet(path)
    df = pl.read_parquet(path)
    assert is_deferred(df)

    def groups(df: pl.DataFrame, aggregation: pl.Expr) -> list[bool]:
        return df.group_by("b").agg(aggregation)["b"].to_list()

    # Polars takes the streaming engine for this. For other aggregations, it divides the
    # rows by the value of the key.
    assert groups(df, pl.sum("row")) == [first, not first]
    assert groups(df, pl.median("row")) == [False, True]
    assert groups(df, pl.col("row")) == [False, True]
    by_key = df.sort("b", descending=True)
    assert groups(by_key, pl.sum("row")) == [False, True]
    assert groups(by_key, pl.median("row")) == [False, True]


@pytest.mark.parametrize("sorted_by", [None, "few", "-few", "null", "nan", "-time"])
def test_order_of_distinct_values(
    tmp_path: Path, groups: pl.DataFrame, sorted_by: str | None
) -> None:
    path = tmp_path / "groups.parquet"
    groups.write_parquet(path, row_group_size=700)

    def compute(df: pl.DataFrame) -> list[Any]:
        if sorted_by is not None:
            by, descending = sorted_by.strip("-"), sorted_by.startswith("-")
            df = df.sort(by, descending=descending, maintain_order=True)
        columns = ["few", "null", "nan", "time", "f16"]
        by_group = df.group_by("many", maintain_order=True)
        return [
            *(df.select(pl.col(name).unique()) for name in columns),
            *(df[name].unique() for name in columns),
            *(df.select(pl.col(name).value_counts(sort=True)) for name in columns),
            *(df[name].value_counts(sort=True) for name in columns),
            by_group.agg(pl.col(columns).unique()),
            by_group.agg(pl.col(columns).unique().first()),
            by_group.agg(pl.col(columns).value_counts(sort=True)),
            # Which of several rows with the same value are among the first
            *(df.select(pl.col("row").top_k_by(name, 9)) for name in columns),
            *(df.select(pl.col("row").bottom_k_by(name, 9)) for name in columns),
        ]

    actual = pl.read_parquet(path)
    assert is_deferred(actual)
    for a, e in zip(compute(actual), compute(groups), strict=True):
        if isinstance(e, pl.DataFrame):
            assert_frame_equal(a, e)
        else:
            assert_series_equal(a, e)


@pytest.mark.parametrize("sample_rows", ["0", "1000"])
def test_group_by_mean_of_times(
    tmp_path: Path,
    groups: pl.DataFrame,
    sample_rows: str,
    plmonkeypatch: pytest.MonkeyPatch,
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "150")
    plmonkeypatch.setenv("POLARS_GROUP_BY_SAMPLE_ROWS", sample_rows)
    path = tmp_path / "groups.parquet"
    groups.write_parquet(path, row_group_size=700)
    means = pl.col("time", "duration").mean().to_physical()
    actual = pl.read_parquet(path).group_by("g").agg(means).sort("g")
    for column in ("time", "duration"):
        for g, mean in actual.select("g", column).iter_rows():
            values = groups.filter(pl.col("g") == g)[column].to_physical().to_list()
            # Polars computes them with floats, which leaves an error of a microsecond.
            assert abs(mean - sum(values) / len(values)) <= 2


@pytest.mark.parametrize("n_groups", [10, 500_000])
def test_group_by_of_many_rows(tmp_path: Path, n_groups: int) -> None:
    # More than the sample, so the number of groups decides how they are aggregated.
    n = 1_200_000
    rng = np.random.default_rng(6)
    columns = {f"x{i}": pl.Series(rng.normal(size=n)) for i in range(7)}
    row = np.arange(n)
    g = rng.integers(0, n_groups, n)
    df = pl.DataFrame({"g": g, "row": row, "few": row * 7 % 5, **columns})
    path = tmp_path / "data.parquet"
    df.write_parquet(path)
    deferred = pl.read_parquet(path)
    assert is_deferred(deferred)
    aggregations = [
        pl.all().first().name.suffix("_first"),
        pl.all().last(),
        pl.col("row").min_by("few").alias("min_by"),
        cs.float().sum().name.suffix("_sum"),
        cs.float().std().name.suffix("_std"),
        pl.len(),
    ]
    actual, expected = (
        frame.group_by("g").agg(aggregations).sort("g") for frame in (deferred, df)
    )
    assert_frame_equal(actual, expected, rel_tol=1e-9, abs_tol=1e-9)
    exact = cs.exclude(cs.float() & cs.contains("_"))
    assert actual.select(exact).equals(expected.select(exact))
    # The keys can also be computed.
    keys = [(pl.col("g") // 2).alias("k"), pl.col("g") % 2]
    actual, expected = (
        frame.group_by(keys).agg(aggregations).sort("k", "g")
        for frame in (deferred, df)
    )
    assert_frame_equal(actual, expected, rel_tol=1e-9, abs_tol=1e-9)


@pytest.fixture
def ties() -> pl.DataFrame:
    n = 4000
    rng = np.random.default_rng(11)
    few = pl.Series(rng.integers(0, 5, n))
    names = pl.Enum(["low", "middle", "high"])
    return pl.select(
        row=pl.int_range(n),
        k=pl.Series(rng.integers(0, 40, n)),
        few=few,
        other=pl.Series(rng.integers(0, 3, n)),
        value=pl.Series(rng.integers(0, 10**6, n)),
        flag=few > 2,
        null=pl.when(few != 1).then(few > 2),
        date=few.cast(pl.Date),
        time=few.cast(pl.Datetime("ms", "Asia/Taipei")),
        price=few.cast(pl.Decimal(10, 2)),
        text=few.cast(pl.String),
        level=pl.Series(np.resize(names.categories.to_numpy(), n)[few], dtype=names),
        ordered=pl.Series(np.sort(rng.integers(0, 900, n))),
    )


def store(df: pl.DataFrame) -> pl.DataFrame:
    """Use a result twice, so that it is computed once and kept."""
    _ = df.height, df["row"].sum(), df["row"].max()
    return df


# Combinations of operations with other results in 0.0.3.
SAME_AS_IN_MEMORY: dict[str, Callable[[pl.DataFrame], Any]] = {
    # A second sort by something that depends on the order of the rows.
    **{
        f"sort {name}": lambda df, by=by: df.sort("k", maintain_order=True).sort(
            by, maintain_order=True
        )
        for name, by in {
            "cum_sum": pl.col("few").cum_sum(),
            "shift": pl.col("few").shift(1),
            "diff": pl.col("few").diff() * 2,
            "over": pl.col("few").cum_count().over("other"),
            "index": pl.int_range(pl.len()) % 7,
            "elementwise": pl.col("few") % 2,
        }.items()
    },
    # Values that were computed before, in several parts.
    "rle": lambda df: (
        df.with_columns(x=pl.when(pl.col("few") > 1).then(pl.col("few") + 1))
        .select(pl.col("x").rle())
        .unnest("x")
    ),
    "rle text": lambda df: df.sort("text").select(pl.col("text").rle()),
    "rle_id": lambda df: df.with_columns(pl.col("text", "price", "level").rle_id()),
    "peak_max": lambda df: df.select(cs.exclude("text", "flag", "null").peak_max()),
    "peak_min": lambda df: df.select(cs.exclude("text", "flag", "null").peak_min()),
    # Filters by an unknown category.
    **{
        f"enum {name}": lambda df, predicate=predicate: (
            df.lazy().filter(predicate(pl.col("level"))).collect()
        )
        for name, predicate in {
            "==": lambda level: level == "none",
            "!=": lambda level: level != "none",
            "reversed": lambda level: pl.lit("none") == level,
            "eq_missing": lambda level: level.eq_missing("none"),
            "is_in": lambda level: level.is_in(["none", "low"]),
            "known": lambda level: level == "high",
        }.items()
    },
    # Only the text of the error depends on where it is found.
    "enum >": lambda df: outcome(
        lambda: df.lazy().filter(pl.col("level") > "none").collect()
    )[0],
    # Types.
    "cum_prod": lambda df: df.with_columns(
        float=pl.lit(1.5).cum_prod(),
        int=pl.lit(2).cum_prod(),
        small=pl.lit(2, dtype=pl.Int8).cum_prod(),
        sum=pl.lit(1.5).cum_sum(),
    ),
    **{
        f"shift {n} {fill!r}": lambda df, n=n, fill=fill: [
            outcome(lambda: df.select(pl.col(name).shift(n, fill_value=fill)))  # noqa: B023
            for name in df.columns
        ]
        for n in [3, -3, 5000, -5000]
        for fill in [0, 1.5, "low", True, None, date(2024, 1, 1)]
    },
    "interpolate": lambda df: df.select(
        pl.col("flag", "null", "few", "date", "price").interpolate(),
        nearest=pl.col("few").interpolate("nearest"),
    ),
    # A single row next to several values.
    **{
        f"one row {name}": lambda df, column=column, n=n: [
            outcome(lambda: operation(df.filter(pl.col("row") < n)))  # noqa: B023
            for operation in [
                lambda df: df.select(column, "k"),
                lambda df: df.with_columns(column),
                lambda df: df.filter(column.cast(pl.Boolean)),
                lambda df: df.sort(column),
                lambda df: df.lazy().select(column, "k").head(1).collect(),
            ]
        ]
        for name, column, n in [
            ("series", pl.lit(pl.Series("s", [1, 2, 3])), 1),
            ("series of the same length", pl.lit(pl.Series("s", [1, 2, 3])), 3),
            ("range", pl.int_range(0, 3).alias("s"), 1),
            ("no rows", pl.lit(pl.Series("s", [1, 2, 3])), 0),
        ]
    },
    # Rows with equal keys in windows.
    **{
        f"over {name}": lambda df, order_by=order_by: df.select(
            "row",
            total=pl.col("row").cum_sum().over("k", order_by=order_by),
            before=pl.col("row").shift(1).over("k", order_by=order_by),
            first=pl.col("row").first().over("k", order_by=order_by),
            last=pl.col("row").last().over("k", "other", order_by=order_by),
        )
        for name, order_by in {
            "one": "few",
            "text": "text",
            "two": ["few", "other"],
            "three": ["other", "text", "flag"],
            "struct": pl.struct("few", "other"),
            "list": pl.concat_list("few", "other"),
        }.items()
    },
    "over descending": lambda df: df.select(
        pl.col("row").cum_sum().over("k", order_by=["few", "null"], descending=True),
    ),
    "over partitions": lambda df: df.select(
        x=pl.col("row").cum_sum().over("k", order_by=["few", "other"]),
        y=pl.col("row").diff().over("few", order_by=["k", "other"]),
        z=pl.col("row").reverse().over("few"),
    ),
    "sort struct": lambda df: df.sort(pl.struct("few", "other")),
    "sort_by struct": lambda df: df.select(
        pl.col("row").sort_by(pl.struct("few", "other"))
    ),
    # Constant columns.
    **{
        f"constant {name}": lambda df, constant=constant, prepare=prepare: [
            store(df.with_columns(n=constant).pipe(prepare)).pipe(operation)
            for operation in [
                lambda df: df.select(pl.col("row").max_by("n")),
                lambda df: df.select(pl.col("row").min_by("n")),
                lambda df: df.select(pl.col("n").arg_max(), x=pl.col("n").arg_min()),
                lambda df: df["n"].arg_max(),
                lambda df: df.select(pl.col("row").sort_by("n").last()),
                lambda df: df.group_by("few", maintain_order=True).agg(
                    pl.col("row").max_by("n"),
                    y=pl.col("row").min_by("n"),
                    z=pl.col("n").arg_max(),
                    u=pl.col("row").sort_by("n").last(),
                ),
                lambda df: df.filter(pl.col("n").is_null()).height,
                lambda df: df.sort("n", "few", maintain_order=True),
                lambda df: df.head(9).to_dict(as_series=False),
            ]
        ]
        for name, constant, prepare in [
            ("len", pl.len(), lambda df: df.sort("k", maintain_order=True)),
            ("max", pl.col("few").max(), lambda df: df.filter(pl.col("few") > 1)),
            ("text", pl.lit("x"), lambda df: df.sort("other", maintain_order=True)),
            ("null", pl.lit(None), lambda df: df.sort("k", maintain_order=True)),
            ("float", pl.lit(1.5) * 2, lambda df: df.reverse()),
            ("function", pl.len(), lambda df: df.with_columns(pl.col("n").sqrt())),
            ("filled", pl.lit(1), lambda df: df.with_columns(pl.col("n").fill_null(3))),
            ("over", pl.len().over("few") * 0, lambda df: df.reverse()),
            ("computed", pl.col("few") * 0, lambda df: df.sort("k", "row")),
        ]
    },
    # The product of a part of the column overflows.
    "cum_prod after zero": lambda df: df.with_columns(
        x=(pl.col("few").cast(pl.Float64) * 2.5).cum_prod(),
        y=pl.col("row").cast(pl.Float64).cum_prod(),
        z=(pl.col("few") + 2).cast(pl.Float32).cum_prod(),
    ),
    "top_k": lambda df: df.select(pl.col("value").top_k(3)),
    "bottom_k": lambda df: df.select(pl.col("value").bottom_k(3)),
    "top_k of sorted values": lambda df: [
        df.sort("value").select(pl.col("value").top_k(3)),
        df.sort("value", descending=True).select(pl.col("value").bottom_k(3)),
        store(df.sort("value")).select(pl.col("value").top_k(3)),
        df.sort("k").select(pl.col("value").top_k(3)),
    ],
    "nulls of joins": lambda df: store(
        df.select("row", "few").join(
            df.select(row=pl.col("row") + 5000, null="k"), on="row", how="left"
        )
    ).select(pl.col("row", "few").max_by("null"), x=pl.col("null").arg_max()),
    "merge_sorted": lambda df: df.select("ordered", "row").merge_sorted(
        df.select("ordered", -pl.col("row")), "ordered"
    ),
}


def test_filter_by_overflowing_values(
    tmp_path: Path, plmonkeypatch: pytest.MonkeyPatch
) -> None:
    # -(-128) is -128 as `Int8`. Parts of the file were skipped, as if it were 128.
    values = [-128, -5, 3, 127] * 5
    expected = pl.DataFrame({"a": values}, schema={"a": pl.Int8})
    expected.write_parquet(tmp_path / "data.parquet", row_group_size=4)
    plmonkeypatch.setattr(_deferred, "_is_large_operation", IS_LARGE_OPERATION)
    plmonkeypatch.setattr(_deferred, "_is_large", IS_LARGE)
    df = pl.read_parquet(tmp_path / "data.parquet")
    assert is_deferred(df)
    a = pl.col("a")
    for predicate in [-a > 0, a * 2 == 6, a + 100 < 0, (-a).is_between(-5, 5)]:
        assert_frame_equal(df.filter(predicate), expected.filter(predicate))
    assert_frame_equal(
        df.with_columns(b=a * 3).filter(pl.col("b") < 0),
        expected.with_columns(b=a * 3).filter(pl.col("b") < 0),
    )


@pytest.mark.parametrize("name", SAME_AS_IN_MEMORY)
@pytest.mark.parametrize(
    "variables",
    [
        {},
        {"PEREG_COMPRESS_MIN_MB": "0"},
        {"PEREG_IDEAL_MORSEL_SIZE": "16"},
    ],
    ids=["plain", "compressed", "small parts"],
)
def test_same_as_in_memory(
    tmp_path: Path,
    ties: pl.DataFrame,
    name: str,
    variables: dict[str, str],
    plmonkeypatch: pytest.MonkeyPatch,
) -> None:
    operation = SAME_AS_IN_MEMORY[name]
    expected = outcome(lambda: operation(ties))
    ties.write_parquet(tmp_path / "data.parquet", row_group_size=700)
    plmonkeypatch.setattr(_deferred, "_is_large_operation", IS_LARGE_OPERATION)
    plmonkeypatch.setattr(_deferred, "_is_large", IS_LARGE)
    for variable, value in variables.items():
        plmonkeypatch.setenv(variable, value)
    df = pl.read_parquet(tmp_path / "data.parquet")
    assert is_deferred(df)
    actual = outcome(lambda: operation(df))
    if isinstance(expected, list):
        for value, expected_value in zip(actual, expected, strict=True):
            assert_same(value, expected_value)
    else:
        assert_same(actual, expected)
