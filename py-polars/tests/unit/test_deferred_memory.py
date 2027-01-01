"""Operations on deferred DataFrames that keep rows compressed or in partitions."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import pereg as pl
from pereg import _deferred
from pereg.exceptions import ColumnNotFoundError, ComputeError, PolarsError
from pereg.testing import assert_frame_equal, assert_series_equal

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

N = 6000


def make_frame(n: int, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    price = np.round(rng.lognormal(3, 1, n), 2)
    keys = np.minimum(rng.integers(0, 60, n), rng.integers(0, 60, n))
    start = datetime(2025, 1, 1)
    return pl.DataFrame(
        {
            "id": np.arange(n),
            "ts": [start + timedelta(minutes=int(i)) for i in np.arange(n) // 3],
            "key": keys,
            "many": rng.integers(0, max(n // 3, 1), n),
            "text": [None if k % 17 == 3 else f"group {k % 23}" for k in keys],
            "flag": keys % 3 == 0,
            "price": price,
            "ratio": [
                None if i % 11 == 0 else float("nan") if i % 101 == 0 else p / 7
                for i, p in enumerate(price)
            ],
            "qty": [None if i % 7 == 0 else int(k) - 9 for i, k in enumerate(keys)],
            "small": pl.Series(keys % 5, dtype=pl.Int8),
        }
    )


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, pl.DataFrame]:
    df = make_frame(N)
    path = tmp_path_factory.mktemp("data") / "data.parquet"
    df.write_parquet(path, row_group_size=700)
    return path, df


@pytest.fixture(params=["small", "partitioned", "stored"])
def frames(
    data: tuple[Path, pl.DataFrame],
    request: pytest.FixtureRequest,
    plmonkeypatch: pytest.MonkeyPatch,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The deferred DataFrame and the same one in memory."""
    path, df = data
    plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", "0")
    if request.param != "small":
        plmonkeypatch.setenv("POLARS_PARTITIONED_GROUP_BY_MIN_BYTES", "0")
        plmonkeypatch.setenv("POLARS_PARTITIONED_JOIN_MIN_BYTES", "0")
        plmonkeypatch.setenv("POLARS_GROUP_BY_NUM_PARTITIONS", "7")
    if request.param == "stored":
        plmonkeypatch.setenv("PEREG_COMPRESS_MIN_MB", "0")
    # The expected results come from DataFrames in memory.
    plmonkeypatch.setattr(_deferred, "_is_large_operation", lambda plan: False)
    plmonkeypatch.setattr(_deferred, "_is_large", lambda df: False)
    deferred = pl.read_parquet(path)
    assert deferred._deferred is not None
    return deferred, df


def assert_same(
    operation: Callable[[pl.DataFrame], Any],
    frames: tuple[pl.DataFrame, pl.DataFrame],
    *,
    sort: bool = False,
) -> None:
    def run(df: pl.DataFrame) -> Any:
        try:
            result = operation(df)
        except PolarsError as error:
            return type(error)
        if isinstance(result, pl.DataFrame):
            # So that the results are read once, in the order of their rows.
            result = result.lazy().collect()
        return result

    result, expected = (run(df) for df in frames)
    if isinstance(expected, pl.DataFrame):
        assert isinstance(result, pl.DataFrame)
        if sort:
            result, expected = (df.sort(pl.all()) for df in (result, expected))
        assert_frame_equal(result, expected, abs_tol=1e-11, rel_tol=1e-13)
    elif isinstance(expected, pl.Series):
        assert_series_equal(result, expected, abs_tol=1e-11, rel_tol=1e-13)
    else:
        assert result == expected


AGGREGATIONS: list[pl.Expr] = [
    pl.col("price").sum(),
    pl.col("price").mean(),
    pl.col("ratio").min(),
    pl.col("ratio").max(),
    pl.col("ratio").median(),
    pl.col("price").quantile(0.3, "linear"),
    pl.col("price").std(),
    pl.col("price").skew(),
    pl.col("price").kurtosis(),
    pl.col("qty").n_unique(),
    pl.col("text").n_unique(),
    pl.col("price").approx_n_unique(),
    pl.col("ratio").first(),
    pl.col("ratio").last(),
    pl.col("text").min(),
    pl.col("qty").sum(),
    pl.col("qty").product(),
    pl.col("ratio").null_count(),
    pl.len(),
    pl.col("ts").mean(),
    pl.col("price").arg_max(),
    pl.col("price").implode(),
    pl.col("price").sort(),
    pl.col("price").cum_sum(),
    pl.col("price").head(2),
    pl.col("price").tail(3),
    pl.col("price").top_k(2),
    pl.col("price").rank(),
    pl.col("price").sort_by("ratio").last(),
    pl.col("price").max_by("id"),
    pl.col("price").filter(pl.col("flag")).sum(),
    pl.corr("price", "qty"),
    pl.cov("price", "qty"),
    pl.col("qty").entropy(),
    pl.col("small").mode().sort(),
    pl.col("text").str.join("-"),
    pl.col("flag").any(),
    (pl.col("price") * pl.col("qty")).sum(),
]


@pytest.mark.parametrize(
    "keys", ["key", "many", "text", ["key", "text"], ["flag", "many"], ["price"]]
)
def test_aggregations(
    frames: tuple[pl.DataFrame, pl.DataFrame], keys: str | list[str]
) -> None:
    names = [keys] if isinstance(keys, str) else keys
    for i, expr in enumerate(AGGREGATIONS):
        expr = expr.alias("result")
        results = [
            df.group_by(keys).agg(expr).sort(names, maintain_order=True)
            for df in frames
        ]
        try:
            assert_frame_equal(*results, abs_tol=0, rel_tol=1e-12)
        except AssertionError as error:
            msg = f"aggregation {i}: {expr}"
            raise AssertionError(msg) from error


@pytest.mark.parametrize("keys", ["key", "many", ["text", "key"]])
def test_order_of_groups(
    frames: tuple[pl.DataFrame, pl.DataFrame], keys: str | list[str]
) -> None:
    for expr in (pl.col("price").sum(), pl.col("price").median(), pl.col("id")):
        assert_same(
            lambda df, expr=expr: df.group_by(keys, maintain_order=True).agg(expr),
            frames,
        )


@pytest.mark.parametrize("group_by", [None, "key", "text", ["key", "flag"]])
@pytest.mark.parametrize("closed", ["left", "right", "both", "none"])
def test_dynamic_windows(
    frames: tuple[pl.DataFrame, pl.DataFrame], group_by: Any, closed: Any
) -> None:
    for arguments in (
        {"every": "1h"},
        {"every": "1d", "period": "2d", "include_boundaries": True},
        {"every": "3h", "offset": "-1h", "label": "right"},
        {"every": "2h", "label": "datapoint", "start_by": "datapoint"},
    ):
        assert_same(
            lambda df, arguments=arguments: df.group_by_dynamic(
                "ts", group_by=group_by, closed=closed, **arguments
            ).agg(
                pl.col("price").sum(),
                pl.col("ratio").last(),
                pl.col("id").alias("rows"),
                pl.len(),
            ),
            frames,
        )


@pytest.mark.parametrize("group_by", [None, "key", "text", ["key", "flag"]])
@pytest.mark.parametrize("closed", ["left", "right", "both", "none"])
def test_rolling_windows(
    frames: tuple[pl.DataFrame, pl.DataFrame], group_by: Any, closed: Any
) -> None:
    for arguments in ({"period": "20m"}, {"period": "2h", "offset": "-1h"}):
        assert_same(
            lambda df, arguments=arguments: df.rolling(
                "ts", group_by=group_by, closed=closed, **arguments
            ).agg(pl.col("price").max(), pl.col("qty").sum(), pl.len()),
            frames,
        )


def test_windows_of_an_unsorted_index_fail(
    frames: tuple[pl.DataFrame, pl.DataFrame],
) -> None:
    for group_by in (None, "key"):
        for df in frames:
            unsorted = df.reverse()
            with pytest.raises(PolarsError):
                unsorted.group_by_dynamic("ts", every="1h", group_by=group_by).agg(
                    pl.len()
                )
            with pytest.raises(PolarsError):
                unsorted.rolling("ts", period="1h", group_by=group_by).agg(pl.len())


@pytest.mark.parametrize(
    "arguments",
    [
        {"strategy": "backward"},
        {"strategy": "forward"},
        {"strategy": "nearest"},
        {"strategy": "backward", "tolerance": "7m"},
        {"strategy": "forward", "tolerance": "7m"},
        {"strategy": "nearest", "tolerance": "7m"},
        {"strategy": "backward", "allow_exact_matches": False},
        {"strategy": "forward", "allow_exact_matches": False},
        {"strategy": "backward", "suffix": "_other", "coalesce": False},
    ],
)
@pytest.mark.parametrize("by", [None, "key", "text", ["key", "flag"]])
def test_join_asof(
    frames: tuple[pl.DataFrame, pl.DataFrame], arguments: dict[str, Any], by: Any
) -> None:
    def join(df: pl.DataFrame) -> pl.DataFrame:
        right = df.gather_every(13).select(
            pl.col("ts") + pl.duration(seconds=30),
            "key",
            "text",
            "flag",
            "price",
            last="id",
        )
        return df.join_asof(right, on="ts", by=by, check_sortedness=False, **arguments)

    assert_same(join, frames)


@pytest.mark.parametrize(
    "predicates",
    [
        [pl.col("qty") >= pl.col("low"), pl.col("qty") < pl.col("high")],
        [pl.col("price") > pl.col("low"), pl.col("price") <= pl.col("high")],
        [pl.col("qty") > pl.col("low")],
        [pl.col("qty") > pl.col("low"), pl.col("price") > pl.col("high")],
        [pl.col("key") == pl.col("low"), pl.col("price") > pl.col("high")],
        [pl.col("ratio") > pl.col("low"), pl.col("ratio") <= pl.col("high")],
        [pl.col("text") >= pl.col("from"), pl.col("text") < pl.col("to")],
    ],
)
@pytest.mark.parametrize("n", [0, 1, 4, 32, 33, 100])
@pytest.mark.parametrize("ranges_first", [False, True])
def test_join_where(
    frames: tuple[pl.DataFrame, pl.DataFrame],
    predicates: list[pl.Expr],
    n: int,
    ranges_first: bool,
) -> None:
    # Up to 32 ranges are compared with every row, and the rows are sorted for more.
    ranges = pl.DataFrame(
        {
            "low": [0, 10, 40, None] * 25,
            "high": [5, 45, 41, 3] * 25,
            "from": ["group 1", "group 20", "", None] * 25,
            "to": ["group 11", "group 3", "group 9", ""] * 25,
            "id": range(100),
        }
    ).head(n)

    def join(df: pl.DataFrame) -> pl.DataFrame:
        if ranges_first:
            return ranges.join_where(df, *predicates, suffix="_other")
        return df.join_where(ranges, *predicates)

    assert_same(join, frames, sort=True)


@pytest.mark.parametrize("n", [1, 4, 32, 40])
def test_order_of_join_where(n: int) -> None:
    # As in Polars. The rows are sorted, and equal ones keep their order.
    df = pl.DataFrame({"key": [i * 7919 % 100 for i in range(150_000)]})
    df = df.with_row_index("id")
    ranges = pl.DataFrame({"low": range(n), "high": range(5, n + 5)})
    joined = df.lazy().join_where(
        ranges.lazy(), pl.col("key") >= pl.col("low"), pl.col("key") < pl.col("high")
    )
    rows = df.group_by("key").agg("id").sort("key")["id"].to_list()
    expected = [
        (key, i)
        for low in range(n)
        for key in range(low, min(low + 5, 100))
        for i in rows[key]
    ]
    assert joined.select("key", "id").collect(engine="streaming").rows() == expected


@pytest.mark.parametrize("how", ["inner", "left", "right", "full"])
@pytest.mark.parametrize("on", ["id", "many", "text", "ratio", ["key", "text"]])
@pytest.mark.parametrize("descending", [False, True])
def test_align_frames(
    frames: tuple[pl.DataFrame, pl.DataFrame],
    how: Any,
    on: str | list[str],
    descending: bool,
) -> None:
    keys = ["id", "many", "text", "ratio", "key"]

    def align(df: pl.DataFrame, i: int) -> pl.DataFrame:
        others = [
            df.filter(pl.col("id") % 19 == 0).select(*keys, x="qty"),
            df.gather_every(23, 5).select(*reversed(keys), "price"),
        ]
        small = df.gather_every(9).select(*keys, "price")
        aligned = pl.align_frames(small, *others, on=on, how=how, descending=descending)
        assert len(aligned) == 3
        return aligned[i]

    for i in range(3):
        assert_same(lambda df, i=i: align(df, i), frames)


def test_align_frames_by_several_keys(
    frames: tuple[pl.DataFrame, pl.DataFrame],
) -> None:
    for descending in ([True, False], [False, True], [True, True]):
        for i in range(2):
            assert_same(
                lambda df, i=i, descending=descending: pl.align_frames(
                    df.select("key", "text", "id"),
                    df.gather_every(7).select("text", "key", "price"),
                    on=["key", "text"],
                    descending=descending,
                )[i],
                frames,
            )


def test_align_frames_with_invalid_keys(
    frames: tuple[pl.DataFrame, pl.DataFrame],
) -> None:
    for df in frames:
        with pytest.raises(ColumnNotFoundError):
            pl.align_frames(df.select("id"), df.select("key"), on="id")
        with pytest.raises(PolarsError):
            pl.align_frames(df.select("id"), df.select(pl.col("id").cast(str)), on="id")


@pytest.mark.parametrize(
    "arguments",
    [
        {"window_size": 1},
        {"window_size": 10},
        {"window_size": 10, "min_samples": 3},
        {"window_size": 9, "min_samples": 1, "center": True},
        {"window_size": 4, "weights": [1.0, 0.5, 2.0, 1.5]},
        {"window_size": N + 5, "min_samples": 50},
    ],
)
@pytest.mark.parametrize("column", ["ratio", "qty", "small"])
def test_rolling_map(
    frames: tuple[pl.DataFrame, pl.DataFrame], column: str, arguments: dict[str, Any]
) -> None:
    calls: list[list[Any]] = []

    def function(s: pl.Series) -> Any:
        calls[-1].append((len(s), s[0], s[-1]))
        return s.max()

    def rolling(df: pl.DataFrame) -> pl.DataFrame:
        calls.append([])
        return df.select(pl.col(column).head(5000).rolling_map(function, **arguments))

    assert_same(rolling, frames)
    # The function sees the same windows in the same order.
    actual, expected = calls
    assert str(actual) == str(expected)


def test_rolling_map_with_queries_and_errors(
    frames: tuple[pl.DataFrame, pl.DataFrame],
) -> None:
    def query(s: pl.Series) -> float:
        return s.to_frame().lazy().select(pl.all().sum()).collect().item()

    def fail(s: pl.Series) -> float:
        if s[0] == frames[1]["price"][3000]:
            msg = "no such window"
            raise ValueError(msg)
        return s.sum()

    price = pl.col("price").rolling_map
    assert_same(lambda df: df.head(500).select(price(query, 3)), frames)
    assert_same(lambda df: df.lazy().select(price(query, 3)).collect(), frames)
    for df in frames:
        with pytest.raises((ComputeError, ValueError), match="no such window"):
            df.select(price(fail, 3))


@pytest.mark.parametrize("how", ["inner", "left", "right", "full", "semi", "anti"])
@pytest.mark.parametrize("on", ["key", "many", "text", ["key", "text"]])
def test_joins(
    frames: tuple[pl.DataFrame, pl.DataFrame], how: Any, on: str | list[str]
) -> None:
    def join(df: pl.DataFrame) -> pl.DataFrame:
        right = df.filter(pl.col("id") % 19 == 0).select(
            "key", "many", "text", right="price"
        )
        return df.join(right, on=on, how=how)

    assert_same(join, frames, sort=True)
    if how in ("left", "semi", "anti", "inner"):
        assert_same(
            lambda df: df.join(
                df.head(300).unique(on, keep="first", maintain_order=True),
                on=on,
                how=how,
                maintain_order="left",
            ),
            frames,
        )


WINDOWS: list[pl.Expr] = [
    pl.col("price").sum(),
    pl.col("ratio").max(),
    pl.col("price").median(),
    pl.col("ratio").n_unique(),
    pl.col("price").cum_sum(),
    pl.col("price").diff(),
    pl.col("ratio").shift(2),
    pl.col("ratio").forward_fill(),
    pl.col("price").rank("dense"),
    pl.col("price").sort(),
    pl.col("price").reverse(),
    pl.col("price") - pl.col("price").mean(),
    pl.col("qty").first(),
    pl.len(),
    pl.int_range(pl.len()),
    pl.col("price").rolling_mean(3),
]


@pytest.mark.parametrize("by", ["key", "many", "text", ["key", "flag"]])
def test_windows_of_keys(
    frames: tuple[pl.DataFrame, pl.DataFrame], by: str | list[str]
) -> None:
    for expr in WINDOWS:
        assert_same(lambda df, expr=expr: df.select("id", x=expr.over(by)), frames)
    for expr in (pl.col("price").cum_sum(), pl.col("id").first(), pl.col("qty")):
        for descending in (False, True):
            window = expr.over(by, order_by="ratio", descending=descending)
            assert_same(lambda df, w=window: df.select("id", x=w), frames)


@pytest.mark.parametrize("keep", ["any", "none", "first", "last"])
@pytest.mark.parametrize(
    "subset", [None, "key", "many", "text", "ratio", ["key", "text"]]
)
def test_unique(
    frames: tuple[pl.DataFrame, pl.DataFrame], keep: Any, subset: Any
) -> None:
    def unique(df: pl.DataFrame) -> pl.DataFrame:
        columns = ["key", "text", "ratio", "many"]
        df = df.select(columns) if keep == "any" else df
        return df.unique(subset, keep=keep, maintain_order=True)

    if keep != "any" or subset is None:
        assert_same(unique, frames)
    results = [df.unique(subset, keep=keep) for df in frames]
    assert results[0].height == results[1].height
    columns = [subset] if isinstance(subset, str) else subset or ["key", "text"]
    assert_same(lambda df: df.select(columns).is_unique(), frames)
    assert_same(lambda df: df.select(columns).is_duplicated(), frames)
    assert_same(lambda df: df.n_unique(columns), frames)


@pytest.mark.parametrize(
    "by",
    ["price", "ratio", "text", "key", "flag", ["key", "price"], ["text", "ratio"]],
)
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("nulls_last", [False, True])
def test_sort(
    frames: tuple[pl.DataFrame, pl.DataFrame],
    by: str | list[str],
    descending: bool,
    nulls_last: bool,
) -> None:
    options: dict[str, Any] = {
        "descending": descending,
        "nulls_last": nulls_last,
        "maintain_order": True,
    }
    assert_same(lambda df: df.sort(by, **options), frames)
    assert_same(lambda df: df.select(pl.col("id").sort_by(by, **options)), frames)
    assert_same(lambda df: df.sort(by, **options).slice(1000, 50), frames)
    if isinstance(by, str):
        assert_same(
            lambda df: df[by].sort(descending=descending, nulls_last=nulls_last), frames
        )
        assert_same(
            lambda df: df.select(
                pl.col(by).arg_sort(descending=descending, nulls_last=nulls_last)
            ),
            frames,
        )


@pytest.mark.parametrize("name", ["price", "ratio", "key", "text", "flag", "ts"])
@pytest.mark.parametrize("method", ["average", "min", "max", "dense", "ordinal"])
@pytest.mark.parametrize("descending", [False, True])
def test_rank(
    frames: tuple[pl.DataFrame, pl.DataFrame],
    name: str,
    method: Any,
    descending: bool,
) -> None:
    assert_same(
        lambda df: df.select(pl.col(name).rank(method, descending=descending)), frames
    )


def test_quantiles(frames: tuple[pl.DataFrame, pl.DataFrame]) -> None:
    for name in ("price", "ratio", "qty", "key", "small"):
        assert_same(lambda df, name=name: df.select(pl.col(name).median()), frames)
        for q in (0.0, 0.1, 0.5, 0.99, 1.0):
            for method in ("nearest", "lower", "higher", "midpoint", "linear"):
                expr = pl.col(name).quantile(q, method)
                assert_same(lambda df, e=expr: df.select(e), frames)
    assert_same(
        lambda df: df.select(pl.corr("price", "ratio", method="spearman")), frames
    )


SELECTIONS: list[Callable[[pl.DataFrame], Any]] = [
    lambda df: df.reverse(),
    lambda df: df.gather_every(7, 3),
    lambda df: df[[5, 5000, 17, 17, 0]],
    lambda df: df[list(range(5999, 0, -1))],
    lambda df: df.select(pl.all().gather(pl.col("id").reverse())),
    lambda df: df.sample(1000, seed=4),
    lambda df: df.sample(fraction=1.0, shuffle=True, seed=4),
    lambda df: df.sample(9000, with_replacement=True, seed=4),
    lambda df: df.select(pl.all().shuffle(seed=3)),
    lambda df: df.select(pl.col("price").top_k(20), pl.col("ratio").bottom_k(20)),
    lambda df: df.top_k(30, by=["key", "price"]).sort("key", "price", "id"),
    lambda df: df.select(pl.all().slice(500, 4000)),
    lambda df: df.select(pl.col("price").implode()),
    lambda df: df.select(pl.col("text").implode(), n=pl.len()),
    lambda df: df.select(pl.col("text").str.join("|")),
    lambda df: df.select(pl.col("price").implode()).explode("price"),
    lambda df: df.select(pl.col("price").reshape((-1, 4))),
    lambda df: df.select(pl.col("price").arg_max(), x=pl.col("ratio").arg_min()),
    lambda df: df.select(pl.col("text").value_counts(sort=True).struct.field("count")),
    lambda df: df.select(pl.col("price").hist(bin_count=9)),
    lambda df: df.select(pl.col("ratio").interpolate()),
    lambda df: df.select(pl.col("price").pct_change(3)),
    lambda df: df.select(pl.col("price").sort().search_sorted(20.0)),
    lambda df: df.with_columns(pl.col("price").cum_max(), x=pl.col("qty").cum_count()),
    lambda df: df.select(pl.int_range(pl.len())),
    lambda df: df.select(pl.int_range(5, 5 + 3 * pl.len(), 3), "id"),
    lambda df: df.select(pl.linear_space(0, 1, pl.len())),
    lambda df: df.with_row_index("row").tail(5),
    lambda df: df.unpivot(["price", "ratio"], index="id"),
    lambda df: df.pivot(
        "small", index="flag", values="price", aggregate_function="sum"
    ),
    lambda df: df.group_by("key").all().sort("key"),
    lambda df: df.partition_by("text", maintain_order=True)[3],
    lambda df: df.select("price", "qty").transpose().select("column_0", "column_5999"),
    lambda df: df.describe(),
    lambda df: df.equals(df.clone()),
    lambda df: df.select("id", "price").equals(df.select("id", "ratio")),
    lambda df: df.join(df.head(3).select(x="id"), how="cross"),
    lambda df: df.select("price").unstack(step=600),
    lambda df: df.hash_rows(seed=1),
    lambda df: df["price"].hash(seed=1),
]


@pytest.mark.parametrize("operation", SELECTIONS)
def test_whole_tables(
    frames: tuple[pl.DataFrame, pl.DataFrame],
    operation: Callable[[pl.DataFrame], Any],
) -> None:
    assert_same(operation, frames)


@pytest.mark.parametrize(
    "dtype",
    [pl.Int8, pl.UInt16, pl.Int32, pl.Int64, pl.UInt64, pl.Float32, pl.Float64],
)
@pytest.mark.parametrize("nulls", [False, True])
def test_to_numpy_and_pandas(
    tmp_path: Path, plmonkeypatch: pytest.MonkeyPatch, dtype: Any, nulls: bool
) -> None:
    pd = pytest.importorskip("pandas")
    plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", "0")
    values = [None if nulls and i % 50 == 49 else i % 100 for i in range(3000)]
    df = pl.DataFrame({"x": pl.Series(values, dtype=dtype), "text": ["a", None] * 1500})
    df = df.with_columns(when=pl.lit(datetime(2025, 1, 1)) + pl.duration(hours="x"))
    path = tmp_path / "data.parquet"
    df.write_parquet(path, row_group_size=333)

    for writable in (False, True):
        array = pl.read_parquet(path)["x"].to_numpy(writable=writable)
        expected = df["x"].rechunk().to_numpy(writable=writable)
        assert array.dtype == expected.dtype
        np.testing.assert_array_equal(array, expected)
        if writable:
            assert array.flags.writeable
    pd.testing.assert_series_equal(
        pl.read_parquet(path)["x"].to_pandas(), df["x"].to_pandas()
    )
    pd.testing.assert_frame_equal(pl.read_parquet(path).to_pandas(), df.to_pandas())
    result = pl.read_parquet(path).to_pandas()
    result["x"] = result["x"] * 2
    result.loc[0, "text"] = "b"
    pd.testing.assert_frame_equal(
        pl.read_parquet(path).to_pandas(use_pyarrow_extension_array=True),
        df.to_pandas(use_pyarrow_extension_array=True),
    )


@pytest.mark.parametrize("min_mb", ["0", "1", "1000"])
def test_results_of_slow_queries(
    tmp_path: Path, plmonkeypatch: pytest.MonkeyPatch, min_mb: str
) -> None:
    """These are compressed while they arrive, also if they turn out to be small."""
    df = make_frame(60_000)
    path = tmp_path / "data.parquet"
    df.write_parquet(path, row_group_size=5000)
    plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", min_mb)
    plmonkeypatch.setenv("PEREG_COMPRESS_MIN_MB", min_mb)
    queries: list[Callable[[pl.LazyFrame], pl.LazyFrame]] = [
        lambda lf: lf.sort("price", "id"),
        lambda lf: lf.sort("id"),
        lambda lf: (
            lf.group_by("many").agg(pl.col("price").sum(), pl.len()).sort("many")
        ),
        lambda lf: lf.unique("many", keep="first", maintain_order=True),
        lambda lf: lf.join(lf.select("id", x="price"), on="id", maintain_order="left"),
        lambda lf: (
            lf.sort("price", "id").with_columns(n=pl.lit(1)).filter(pl.col("flag"))
        ),
        lambda lf: lf.sort("price").select("key", x=pl.lit("text")).head(0),
    ]
    for query in queries:
        result = query(pl.scan_parquet(path)).collect()
        expected = query(df.lazy()).collect(engine="in-memory")
        assert result.flags == expected.flags
        assert_frame_equal(result, expected, rel_tol=1e-13)


def test_long_ranges(plmonkeypatch: pytest.MonkeyPatch) -> None:
    start, end = datetime(2025, 1, 1), datetime(2025, 1, 3)
    ranges: list[Callable[[], pl.Series]] = [
        lambda: pl.int_range(200_000, eager=True),
        lambda: pl.int_range(5, -700_000, -3, eager=True, dtype=pl.Int32),
        lambda: pl.datetime_range(start, end, "1s", eager=True),
        lambda: pl.datetime_range(start, end, "1s", closed="none", eager=True),
        lambda: pl.date_range(start.date(), end.date().replace(year=2600), eager=True),
        lambda: pl.time_range(interval="1s", eager=True),
        lambda: pl.linear_space(0, 1, 200_000, eager=True),
        lambda: pl.select(x=pl.int_range(100_000) * 2 + 1)["x"],
        lambda: pl.select(pl.int_range(100_000).alias("x"), y=pl.lit(1))["y"],
    ]
    for make in ranges:
        expected = make()
        plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", "0")
        result = make()
        plmonkeypatch.delenv("PEREG_DEFER_MIN_MB")
        assert result.flags == expected.flags
        assert_series_equal(result, expected)


@pytest.mark.parametrize("row_group_size", [10, 3000, 6000])
@pytest.mark.parametrize("n_files", [1, 7])
def test_order_of_scanned_rows(
    tmp_path: Path, row_group_size: int, n_files: int
) -> None:
    df = make_frame(N)
    for i in range(n_files):
        path = tmp_path / f"data-{i}"
        df.write_parquet(path.with_suffix(".parquet"), row_group_size=row_group_size)
        df.write_ipc(path.with_suffix(".arrow"), record_batch_size=row_group_size)
        df.write_csv(path.with_suffix(".csv"))
        df.write_ndjson(path.with_suffix(".ndjson"))
    expected = pl.concat([df.select("id", "text", "price")] * n_files)
    pattern = str(tmp_path / "*")
    out = tmp_path / "out"
    out.mkdir()
    for scan in (
        pl.scan_parquet(f"{pattern}.parquet"),
        pl.scan_ipc(f"{pattern}.arrow"),
        pl.scan_csv(f"{pattern}.csv"),
        pl.scan_ndjson(f"{pattern}.ndjson"),
    ):
        lf = scan.select("id", "text", "price")
        assert_frame_equal(lf.collect(engine="streaming"), expected)
        assert_frame_equal(
            lf.filter(pl.col("price") > 30).collect(engine="streaming"),
            expected.filter(pl.col("price") > 30),
        )
        lf.sink_csv(out / "data.csv")
        lf.sink_parquet(out / "data.parquet")
        assert_frame_equal(pl.read_csv(out / "data.csv"), expected)
        assert_frame_equal(pl.read_parquet(out / "data.parquet"), expected)


def test_expressions_of_aggregates(frames: tuple[pl.DataFrame, pl.DataFrame]) -> None:
    price, ratio, qty = pl.col("price"), pl.col("ratio"), pl.col("qty")
    exprs = {
        "nulls": ratio.null_count() + qty.null_count(),
        "weighted": (price * qty).sum() / qty.sum(),
        "range": price.max() - price.min(),
        "chosen": pl.when(qty.max() > 5).then(price.min()).otherwise(price.max()),
        "cast": (price.sum().cast(pl.Int64) + pl.len()).cast(pl.Float32),
        "share": (price > price.mean()).mean(),
        "nested": (qty - qty.mean()).abs().max() + qty.min(),
        "medians": price.median() + qty.median(),
        "equal": price.eq_missing(ratio).all(),
        "any": (price > 1e9).any() | (qty < 0).any(),
    }
    for name, expr in exprs.items():
        assert_same(lambda df, e=expr, name=name: df.select(e.alias(name)), frames)
        assert_same(lambda df, e=expr: df.select("id", total=e), frames)
        assert_same(lambda df, e=expr: df.filter(price > e), frames)
        assert_same(lambda df, e=expr: df.head(0).select(total=e), frames)
    assert_same(lambda df: df.select(**exprs), frames)
    assert_same(lambda df: df.select(price - price.mean(), **exprs), frames)


@pytest.mark.parametrize("include_init", [False, True])
@pytest.mark.parametrize("return_dtype", [None, pl.Float64])
@pytest.mark.parametrize(
    "function",
    [
        lambda a, b: a + b,
        lambda _, b: b,
        lambda a, b: a.cast(pl.Float64) + b.cast(pl.Float64),
        lambda a, b: a == b,
    ],
)
@pytest.mark.parametrize(
    "exprs",
    [
        ["price", "small"],
        ["small", "price"],
        ["small", "qty", "ratio"],
        ["qty", "text", "small"],
        ["flag", "small"],
        ["small", pl.lit(1)],
        [pl.lit(1), "small"],
        ["small", pl.lit(2**40), "qty"],
        ["qty", pl.lit(1.5)],
        ["price", pl.lit(1), "small"],
        ["small", pl.lit(None)],
        ["price", pl.col("small") * 2 + 1],
    ],
)
def test_folds_of_different_types(
    exprs: list[Any],
    function: Callable[[pl.Series, pl.Series], pl.Series],
    return_dtype: pl.DataType | None,
    include_init: bool,
    frames: tuple[pl.DataFrame, pl.DataFrame],
) -> None:
    exprs = [pl.col(e) if isinstance(e, str) else e for e in exprs]
    first, *others = exprs
    folds = [
        pl.reduce(function, exprs, return_dtype=return_dtype),
        pl.cum_reduce(function, exprs, return_dtype=return_dtype),
        pl.fold(first, function, others, return_dtype=return_dtype),
        pl.cum_fold(
            first,
            function,
            others,
            return_dtype=return_dtype,
            include_init=include_init,
        ),
    ]
    for e in folds:
        assert_same(lambda df, e=e: df.select(e), frames)  # type: ignore[misc]
        assert_same(lambda df, e=e: df.with_columns(x=e), frames)  # type: ignore[misc]


def test_cum_reduce_keeps_the_common_type(
    frames: tuple[pl.DataFrame, pl.DataFrame],
) -> None:
    for df in frames:
        result = df.select(pl.cum_reduce(lambda a, b: a + b, ["price", "small"]))
        dtype = pl.Struct({"price": pl.Float64, "small": pl.Float64})
        assert result.schema == {"cum_reduce": dtype}
        total = df["price"] + df["small"]
        small = result.unnest("cum_reduce")["small"]
        assert_series_equal(small, total, check_names=False)

        result = df.select(pl.reduce(lambda a, b: a + b, ["small", pl.lit(1)]))
        assert result.schema == {"small": pl.Int32}
