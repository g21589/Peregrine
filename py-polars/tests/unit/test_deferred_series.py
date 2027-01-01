"""
Columns of DataFrames whose contents are not in memory.

Everything has to give the same result as on a DataFrame that was read at once, down to
the last digit of floats and the text of errors.
"""

from __future__ import annotations

import copy
import math
import operator
import pickle
from datetime import date, datetime, time, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import pereg as pl
from pereg import _deferred, _deferred_series
from pereg._utils.compat import UTC
from pereg.testing import assert_frame_equal, assert_series_equal

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

N = 1000
INTEGERS = [
    pl.Int8,
    pl.Int16,
    pl.Int32,
    pl.Int64,
    pl.Int128,
    pl.UInt8,
    pl.UInt16,
    pl.UInt32,
    pl.UInt64,
    pl.UInt128,
]
NUMBERS = [*INTEGERS, pl.Float16, pl.Float32, pl.Float64]


def data() -> pl.DataFrame:
    rng = np.random.default_rng(0)
    numbers = pl.Series("n", rng.integers(0, 100, N))
    signed = pl.Series(rng.integers(-100, 100, N))
    days = pl.Series(rng.integers(0, 20_000, N)).cast(pl.Int32)
    df = pl.DataFrame(
        {
            "a": np.arange(N),
            "i": signed,
            "x": rng.normal(size=N) * 10.0 ** rng.integers(-9, 9, N),
            "y": rng.normal(size=N),
            "s": [f"text {i}" for i in rng.integers(0, 300, N)],
            "c": [f"{i}" for i in rng.integers(0, 5, N)],
            "t": rng.integers(0, 2, N).astype(bool),
            "u": rng.integers(0, 2, N).astype(bool),
            "date": days.cast(pl.Date),
            "datetime": (days.cast(pl.Int64) * 86_400_000_001).cast(pl.Datetime("us")),
            "zoned": (days.cast(pl.Int64) * 3_600_000).cast(pl.Datetime("ms", "UTC")),
            "duration": (days.cast(pl.Int64) * 1_000_003).cast(pl.Duration("us")),
            "time": (days.cast(pl.Int64) * 1_000_000_007).cast(pl.Time),
            "decimal": signed.cast(pl.Decimal(10, 2)),
            "list": [[i, i + 1] for i in range(N)],
            "struct": [{"p": i, "q": str(i)} for i in range(N)],
            "nothing": pl.Series([None] * N, dtype=pl.Int64),
        }
    )
    df = df.with_columns(
        pl.when(pl.Series(rng.random(N) > 0.1)).then(pl.exclude("a")).name.keep(),
    )
    df = df.with_columns(
        pl.when(pl.col("a") % 17 == 3).then(math.nan).otherwise("y").alias("nan"),
        pl.col("c").cast(pl.Categorical).alias("cat"),
        pl.col("s").cast(pl.Binary).alias("binary"),
    )
    return df.with_columns(
        *(
            numbers.cast(dtype, strict=False).alias(f"{dtype}")
            if dtype in INTEGERS
            else (pl.col("y") * 7).cast(dtype).alias(f"{dtype}")
            for dtype in NUMBERS
        )
    )


@pytest.fixture(autouse=True)
def _keep_results_in_memory(plmonkeypatch: pytest.MonkeyPatch) -> None:
    """The expected results come from DataFrames in memory."""
    plmonkeypatch.setattr(_deferred, "_is_large_operation", lambda plan: False)
    plmonkeypatch.setattr(_deferred, "_is_large", lambda df: False)


@pytest.fixture(scope="module")
def path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("deferred") / "data.parquet"
    data().write_parquet(path, row_group_size=300)
    return path


@pytest.fixture
def frames(
    path: Path, plmonkeypatch: pytest.MonkeyPatch
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The same DataFrame in memory, and deferred."""
    plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", "inf")
    expected = pl.read_parquet(path)
    plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", "0")
    plmonkeypatch.setenv("PEREG_COMPRESS_MIN_MB", "0")
    deferred = pl.read_parquet(path)
    assert expected._deferred is None
    assert deferred._deferred is not None
    return expected, deferred


def outcome(function: Callable[[], Any]) -> Any:
    try:
        return function()
    except BaseException as exc:
        return type(exc), str(exc)


def assert_same(actual: Any, expected: Any, *, exact: bool = True) -> None:
    """If not `exact`, floats can differ in the last digits."""
    assert type(actual) is type(expected)
    tolerance = 1e-6
    tolerances = {"rel_tol": tolerance, "abs_tol": tolerance, "check_exact": exact}
    if isinstance(expected, pl.DataFrame):
        assert_frame_equal(actual, expected, **tolerances)
    elif isinstance(expected, pl.Series):
        assert_series_equal(actual, expected, **tolerances)
        assert str(actual) == str(expected)
        if expected.dtype.is_float():
            # Also the sign of zeros.
            assert not exact or str(actual.to_list()) == str(expected.to_list())
            # This adds one chunk after another.
            assert_same(actual.sum(), expected.sum(), exact=exact)
    elif isinstance(expected, (list, tuple)):
        for a, e in zip(actual, expected, strict=True):
            assert_same(a, e, exact=exact)
    elif isinstance(expected, np.ndarray):
        assert actual.dtype == expected.dtype
        if exact or expected.dtype.kind != "f":
            np.testing.assert_array_equal(actual, expected)
        else:
            np.testing.assert_allclose(actual, expected, atol=tolerance)
    elif isinstance(expected, float) and not exact:
        assert actual == pytest.approx(
            expected, rel=tolerance, abs=tolerance, nan_ok=True
        )
    else:
        assert str(actual) == str(expected)


def is_deferred(s: pl.Series) -> bool:
    return s._deferred is not None


def test_metadata_does_not_read(
    frames: tuple[pl.DataFrame, pl.DataFrame], plmonkeypatch: pytest.MonkeyPatch
) -> None:
    expected, deferred = frames

    def fail(*_: Any) -> None:
        pytest.fail("the values were read")

    plmonkeypatch.setattr(_deferred_series.DeferredSeries, "contents", fail)
    for s, e in zip(deferred, expected, strict=True):
        assert is_deferred(s)
        assert (s.name, s.dtype, s.shape, len(s)) == (e.name, e.dtype, e.shape, len(e))
        assert not s.is_empty()
        renamed = s.alias("new")
        assert (s.name, renamed.name, renamed.dtype) == (e.name, "new", e.dtype)
        assert is_deferred(s.clone())
        assert str(s) == str(e)
        assert_same(s.head(3), e.head(3))
        assert_same(s.tail(3), e.tail(3))
        assert is_deferred(s)


OPERATORS: list[Callable[[Any, Any], Any]] = [
    operator.eq,
    operator.ne,
    operator.lt,
    operator.le,
    operator.gt,
    operator.ge,
    operator.add,
    operator.sub,
    operator.mul,
    operator.truediv,
    operator.floordiv,
    operator.mod,
    operator.pow,
    operator.and_,
    operator.or_,
    operator.xor,
]


@pytest.mark.parametrize("op", OPERATORS)
def test_operators_on_two_columns(
    frames: tuple[pl.DataFrame, pl.DataFrame], op: Callable[[Any, Any], Any]
) -> None:
    expected, deferred = frames
    others = ["s", "t", "u", "date", "datetime", "zoned", "duration", "time", "cat"]
    names = [str(dtype) for dtype in NUMBERS] + ["i", "x", "nan", "decimal", *others]
    if op is operator.pow:
        # Large powers of integers raise errors, which are the same for all types.
        names = ["Int8", "Int64", "UInt32", "Float32", "nan", "s"]
    for left in names:
        for right in names:
            assert_same(
                outcome(lambda: op(deferred[left], deferred[right])),  # noqa: B023
                outcome(lambda: op(expected[left], expected[right])),  # noqa: B023
            )


@pytest.mark.parametrize("op", OPERATORS)
@pytest.mark.parametrize(
    "value",
    [
        3,
        -3,
        0,
        300,
        2**40,
        2**70,
        True,
        2.5,
        math.nan,
        "3",
        "text 7",
        None,
        date(1990, 3, 4),
        datetime(1990, 3, 4, 5),
        datetime(1990, 3, 4, 5, tzinfo=UTC),
        timedelta(seconds=5),
        time(3, 4),
        np.int64(3),
        np.float32(2.5),
        [1, 2, 3],
        pl.Series([5]),
        pl.Series(range(N)),
        pl.lit(3),
    ],
)
def test_operators_on_a_column_and_a_value(
    frames: tuple[pl.DataFrame, pl.DataFrame], op: Callable[[Any, Any], Any], value: Any
) -> None:
    expected, deferred = frames
    is_large = isinstance(value, int) and value > 100
    names = [name for name in expected.columns if name not in ("list", "struct")]
    if op is operator.pow:
        if is_large or not isinstance(value, (int, float)):
            return
        names = ["Int8", "Int64", "UInt32", "Float32", "nan", "s"]
    for name in names:
        s, e = deferred[name], expected[name]
        for function in (lambda s: op(s, value), lambda s: op(value, s)):
            actual = outcome(lambda: function(s))  # noqa: B023
            wanted = outcome(lambda: function(e))  # noqa: B023
            if isinstance(wanted, pl.Expr):
                assert isinstance(actual, pl.Expr)
            else:
                assert_same(actual, wanted)


OPERATIONS: list[Callable[[pl.DataFrame], Any]] = [
    lambda df: df["x"] * df["y"] + 1 - df["a"] / 3,
    lambda df: (df["x"] * df["y"]).sum(),
    lambda df: (df["x"] * df["y"]).mean(),
    lambda df: ((df["y"] - df["y"].mean()) / df["y"].std()).alias("z"),
    lambda df: (df["y"] - df["y"].min()) / (df["y"].max() - df["y"].min()),
    lambda df: -df["y"],
    lambda df: abs(df["y"]),
    lambda df: ~df["t"],
    lambda df: ~df["i"],
    lambda df: ~(df["y"] > 0),
    lambda df: (df["y"] > 0) & (df["x"] < 0) | df["t"] ^ df["u"],
    lambda df: df["t"] & True,
    lambda df: df["t"] == False,  # noqa: E712
    lambda df: df["y"].round(1),
    lambda df: df["y"].clip(-1, 1),
    lambda df: df["y"].clip(-1, df["x"]),
    lambda df: df["y"].fill_null(0),
    lambda df: df["y"].fill_null(strategy="forward"),
    lambda df: df["nan"].fill_nan(None),
    lambda df: df["nan"].is_nan(),
    lambda df: df["y"].is_null(),
    lambda df: df["y"].is_not_null().sum(),
    lambda df: df["y"].is_between(-1, 1),
    lambda df: df["y"].sqrt(),
    lambda df: df["y"].sign(),
    lambda df: df["i"].abs().cast(pl.UInt8),
    lambda df: df["i"].cast(pl.UInt8),
    lambda df: df["i"].cast(pl.UInt8, strict=False),
    lambda df: df["i"].cast(pl.UInt8, wrap_numerical=True),
    lambda df: df["i"].cast(pl.String),
    lambda df: df["s"].cast(pl.Int64),
    lambda df: df["s"].cast(pl.Categorical),
    lambda df: df["c"].cast(pl.Int32) + 1,
    lambda df: df["x"].cast(pl.Float32).sum(),
    lambda df: df["i"].is_in([1, 2, 3]),
    lambda df: df["c"].is_in(["1", "3"]),
    lambda df: df["s"].is_in(df["c"].implode()),
    lambda df: df["i"].eq_missing(df["a"]),
    lambda df: df["i"].ne_missing(None),
    lambda df: df["i"].eq(5),
    lambda df: df["i"].replace({5: 6, 7: None}),
    lambda df: df["c"].replace_strict({"1": 1}, default=0),
    lambda df: df["c"].replace_strict({"1": 1}),
    lambda df: df["y"].rank(),
    lambda df: df["y"].shift(1),
    lambda df: df["y"] - df["y"].shift(1),
    lambda df: df["y"].diff(),
    lambda df: df["y"].cum_sum(),
    lambda df: df["y"].rolling_mean(3),
    lambda df: df["y"].ewm_mean(alpha=0.5),
    lambda df: df["y"].interpolate(),
    lambda df: df["y"].sort(),
    lambda df: df["y"].sort(descending=True).head(3),
    lambda df: df["y"].arg_sort(),
    lambda df: df["y"].top_k(5),
    lambda df: df["y"].reverse(),
    lambda df: df["x"].hash(),
    lambda df: df["y"].cut([-1, 0, 1]),
    lambda df: df["y"].qcut(4),
    lambda df: df["y"].sample(10, seed=1),
    lambda df: df["y"].gather([3, 1]),
    lambda df: df["y"].gather_every(7),
    lambda df: df["y"].arg_max(),
    lambda df: df["y"].arg_min(),
    lambda df: df["y"].quantile(0.3),
    lambda df: df["y"].median(),
    lambda df: df["y"].skew(),
    lambda df: df["y"].kurtosis(),
    lambda df: df["y"].dot(df["y"].fill_null(1)),
    lambda df: df["y"].product(),
    lambda df: df["y"].is_unique(),
    lambda df: df["y"].is_first_distinct(),
    lambda df: df["y"].is_sorted(),
    lambda df: df["a"].is_sorted(),
    lambda df: df["a"].flags,
    lambda df: df["y"].set(df["y"] > 0, 0),
    lambda df: df["y"].scatter([1, 2], 0),
    lambda df: df["y"].map_elements(lambda y: y + 1, return_dtype=pl.Float64),
    lambda df: df["y"].map_batches(lambda s: s.head(1)),
    lambda df: df["y"].drop_nulls(),
    lambda df: df["y"].drop_nans(),
    lambda df: df["y"].zip_with(df["t"], df["x"]),
    lambda df: df["y"].zip_with(df["x"] > 0, df["x"] * 2),
    lambda df: df["y"].zip_with(df["t"], df["i"]),
    lambda df: df["y"].zip_with(df["i"], df["y"]),
    lambda df: df["s"].zip_with(df["t"], df["c"]),
    lambda df: df["y"].append(df["x"]),
    lambda df: df["y"].extend(df["x"]),
    lambda df: df["y"].new_from_index(3, 5),
    lambda df: df["y"].pow(2),
    lambda df: df["y"] ** 2,
    lambda df: 2 ** df["y"],
    lambda df: df["y"].exp(),
    lambda df: df["y"].log1p(),
    lambda df: df["y"][5],
    lambda df: df["y"][-5],
    lambda df: df["y"][N],
    lambda df: df["y"][5:9],
    lambda df: df["y"][5:900:3],
    lambda df: df["y"][[4, 2]],
    lambda df: df["y"].item(3),
    lambda df: df["y"].item(),
    lambda df: df["y"].item(-N - 1),
    lambda df: [df["y"].item(i) for i in range(20)],
    lambda df: df["y"].slice(3, 4),
    lambda df: df["y"].slice(-3, 2),
    lambda df: df["y"].slice(990),
    lambda df: df["y"].slice(N, 5),
    lambda df: df["y"].head(-990),
    lambda df: df["y"].tail(-990),
    lambda df: df["y"].tail(0),
    lambda df: df["y"].head(2 * N),
    lambda df: df["y"].limit(3),
    lambda df: (df["y"] * 2).head(3),
    lambda df: df["y"].to_list(),
    lambda df: list(df["y"]),
    lambda df: df["y"].to_numpy(),
    lambda df: np.asarray(df["y"]),
    lambda df: np.exp(df["y"].drop_nulls()),
    lambda df: df["y"].to_arrow().to_pylist(),
    lambda df: df["y"].to_frame(),
    lambda df: (df["y"] * 2).to_frame("new"),
    lambda df: df["y"].to_dummies(),
    lambda df: df["s"].to_dummies(),
    lambda df: df["y"].to_physical(),
    lambda df: df["date"].to_physical(),
    lambda df: df["y"].estimated_size() > 0,
    lambda df: df["y"].equals(df["y"]),
    lambda df: 5 in df["a"],
    lambda df: None in df["y"],
    lambda df: pickle.loads(pickle.dumps(df["y"] * 2)),
    lambda df: copy.deepcopy(df["y"] * 2),
    lambda df: repr(df["y"] * 2),
    lambda df: bool(df["y"]),
    lambda df: df["y"].any(),
    lambda df: df["t"].any(),
    lambda df: df["t"].all(ignore_nulls=False),
    lambda df: (df["y"] > 0).sum(),
    lambda df: (df["y"] > 0).mean(),
    lambda df: df["s"].n_unique(),
    lambda df: df["y"].n_unique(),
    # Polars leaves the order open.
    lambda df: df["s"].unique().sort(),
    lambda df: df["s"].unique(maintain_order=True),
    lambda df: df["c"].unique().sort(),
    lambda df: df["y"].unique(maintain_order=True),
    lambda df: df["i"].unique(),
    lambda df: df["cat"].unique(),
    lambda df: df["binary"].unique().sort(),
    lambda df: df["s"].unique_counts(),
    lambda df: df["s"].value_counts().sort("s"),
    lambda df: df["s"].value_counts(sort=True),
    lambda df: df["s"].value_counts(sort=True, normalize=True),
    lambda df: df["s"].value_counts(normalize=True).sort("s"),
    lambda df: df["s"].value_counts(name="n").sort("s"),
    lambda df: df["s"].value_counts(name="s"),
    lambda df: df["s"].alias("count").value_counts(),
    lambda df: df["c"].value_counts(sort=True),
    lambda df: df["i"].value_counts(sort=True),
    lambda df: df["cat"].value_counts(sort=True),
    lambda df: df["binary"].value_counts(sort=True),
    lambda df: df["datetime"].dt.year().value_counts(sort=True),
    lambda df: df["s"].min(),
    lambda df: df["s"].max(),
    lambda df: df["s"].null_count(),
    lambda df: df["s"].has_nulls(),
    lambda df: df["s"].mode(),
    lambda df: df["s"].str.len_chars(),
    lambda df: df["s"].str.len_chars().sum(),
    lambda df: df["s"].str.to_uppercase(),
    lambda df: df["s"].str.to_uppercase().n_unique(),
    lambda df: df["s"].str.contains("7"),
    lambda df: df["s"].str.contains("("),
    lambda df: df["s"].str.starts_with(df["c"]),
    lambda df: df["s"].str.slice(5),
    lambda df: df["s"].str.slice(5).cast(pl.Int64),
    lambda df: df["s"].str.split(" "),
    lambda df: df["s"].str.split(" ").list.get(1),
    lambda df: df["s"].str.replace("text", "x"),
    lambda df: df["s"].str.to_integer(),
    lambda df: df["s"].str.join(","),
    lambda df: df["s"].str.nope(),  # type: ignore[attr-defined]
    lambda df: df["s"].fill_null("missing"),
    lambda df: df["s"] + df["c"],
    lambda df: df["s"] + "!",
    lambda df: "!" + df["s"],
    lambda df: df["date"].dt.year(),
    lambda df: df["date"].dt.to_string("%Y/%m"),
    lambda df: df["date"].dt.offset_by("1mo"),
    lambda df: df["datetime"].dt.truncate("1mo"),
    lambda df: df["datetime"].dt.date() == df["date"],
    lambda df: df["datetime"].dt.min(),
    lambda df: df["zoned"].dt.convert_time_zone("Asia/Taipei"),
    lambda df: df["duration"].dt.total_seconds(),
    lambda df: df["duration"] * 2,
    lambda df: df["duration"] / 2,
    lambda df: df["datetime"] - df["datetime"].min(),
    lambda df: df["date"] + timedelta(days=1),
    lambda df: df["list"].list.sum(),
    lambda df: df["list"].list.explode(),
    lambda df: df["list"].explode(),
    lambda df: df["struct"].struct.field("p"),
    lambda df: df["struct"].struct.fields,
    lambda df: df["struct"].struct.schema,
    lambda df: df["struct"].struct.unnest(),
    lambda df: df["struct"].struct["q"],
    lambda df: df["cat"].cat.get_categories().sort(),
    lambda df: df["cat"] == "3",
    lambda df: df["binary"].bin.size(),
    lambda df: df["nothing"].sum(),
    lambda df: df["nothing"].max(),
    lambda df: df["nothing"] + df["a"],
    lambda df: [s.null_count() for s in df],
    lambda df: [s.name for s in df.get_columns()],
    lambda df: df.to_series(3) * 2,
    lambda df: df.filter(df["y"] > 0),
    lambda df: df.filter((df["y"] > 0) & (df["c"] == "3")),
    lambda df: df.filter(df["y"] > 0, df["t"], c="3"),
    lambda df: df.filter([df["y"] > 0, df["t"]]),
    lambda df: df.filter(df["y"]),
    lambda df: df.filter(df["y"].head(3) > 0),
    lambda df: df.filter(df["s"].is_in(["text 1", "text 2"])),
    lambda df: df.filter(df["x"] > df["y"].mean()),
    lambda df: df.head(500).filter(df["y"].head(500) > 0),
    lambda df: df.with_columns((df["x"] * df["y"]).alias("z")),
    lambda df: df.with_columns(df["x"] * df["y"]),
    lambda df: df.with_columns(z=df["x"] * df["y"], w=df["s"]),
    lambda df: df.with_columns([df["x"] + 1, df["y"] + 1]),
    lambda df: df.with_columns(z=df["y"].rank()),
    lambda df: df.with_columns(z=df["y"].head(3)),
    lambda df: df.with_columns(z=df["y"].filter(df["t"])),
    lambda df: df.select(df["x"], df["y"] * 2),
    lambda df: df.select(df["x"], z=df["y"].sum()),
    lambda df: df.select(df["x"].alias("new")),
    lambda df: df.group_by(df["c"]).agg(pl.col("a").sum()).sort("c"),
    lambda df: df.group_by(df["c"].alias("k")).agg("a").sort("k"),
    lambda df: df.group_by(k=df["y"] > 0).agg(pl.len()).sort("k"),
    lambda df: df.insert_column(1, df["x"].alias("new")),
    lambda df: df.hstack([df["x"].alias("new")]),
    lambda df: df.replace_column(1, (df["x"] * 2).alias("new")),
    lambda df: pl.DataFrame({"x": df["x"], "z": df["y"] * 2}),
    lambda df: pl.DataFrame([df["x"], df["y"] * 2]),
    lambda df: pl.concat([df["x"], df["y"] * 2]),
    lambda df: pl.select(df["x"] * 2).to_series(),
    lambda df: pl.Series("new", df["x"] * 2),
    lambda df: pl.Series(df["x"], dtype=pl.Float32),
]


# These divide the rows into other chunks, so that sums of floats round differently.
INEXACT_OPERATIONS: list[Callable[[pl.DataFrame], Any]] = [
    lambda df: df["y"].describe(),
    lambda df: df["s"].describe(),
    lambda df: df["y"].filter(df["x"] > 0),
    lambda df: df["y"].filter(df["x"] > 0).sum(),
    lambda df: df["y"].filter(df["t"]),
    lambda df: df["y"].filter(df["c"] == "3").mean(),
    lambda df: (df["y"] * 2).filter(~df["t"]),
    lambda df: df["y"].filter([True, False] * (N // 2)),
    lambda df: df["y"].filter(pl.Series([True, False] * (N // 2))),
    lambda df: df["y"].filter([True]),
    lambda df: df["y"].filter(df["i"]),
    lambda df: df["y"].filter(df["x"] > 0).cum_sum(),
    lambda df: df["y"].extend_constant(1.0, 3),
]


@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize(
    "prepare",
    [
        lambda df: df,
        lambda df: df.select(pl.exclude("y"), "y").with_columns(y=pl.col("y") + 1),
    ],
)
def test_exactly_the_same_results(
    frames: tuple[pl.DataFrame, pl.DataFrame],
    prepare: Callable[[pl.DataFrame], pl.DataFrame],
    operation: Callable[[pl.DataFrame], Any],
) -> None:
    expected, deferred = (prepare(df) for df in frames)
    assert deferred._deferred is not None
    for _ in range(2):
        actual = outcome(lambda: operation(deferred))
        assert_same(actual, outcome(lambda: operation(expected)))


@pytest.mark.parametrize("operation", [*OPERATIONS, *INEXACT_OPERATIONS])
@pytest.mark.parametrize(
    "prepare",
    [
        lambda df: df,
        lambda df: df.filter(pl.col("a") % 7 != 0),
        lambda df: df.sort("i", "a"),
        lambda df: df.with_columns(y=pl.col("y").rolling_mean(2)),
    ],
)
def test_same_results(
    frames: tuple[pl.DataFrame, pl.DataFrame],
    prepare: Callable[[pl.DataFrame], pl.DataFrame],
    operation: Callable[[pl.DataFrame], Any],
) -> None:
    expected, deferred = (prepare(df) for df in frames)
    assert deferred._deferred is not None
    for _ in range(2):
        actual = outcome(lambda: operation(deferred))
        assert_same(actual, outcome(lambda: operation(expected)), exact=False)


def test_changes_in_place(frames: tuple[pl.DataFrame, pl.DataFrame]) -> None:
    results = []
    for df in frames:
        s = df["y"]
        other = s.clone()
        text = s.str if s.dtype == pl.String else s.dt
        s[3] = 7.0
        s.append(pl.Series([1.0]))
        s.sort(in_place=True)
        renamed = df["x"].rename("z")
        renamed.extend(s)
        computed = df["y"] * 2
        half = computed / 4
        computed[0] = -1.0
        assert text is not None
        results.append((s, other, renamed, computed, half, df["y"], df["x"]))
    assert_same(results[1], results[0])


def test_values_are_used_again(frames: tuple[pl.DataFrame, pl.DataFrame]) -> None:
    results = []
    for df in frames:
        mask = df["s"].str.contains("1") & (df["y"] > 0)
        total = df["x"] * df["y"]
        results.append(
            [
                (
                    df.filter(mask),
                    df.filter(~mask),
                    mask.sum(),
                    total.sum(),
                    total.max(),
                    (total + 1).mean(),
                    total.filter(mask),
                    total[i],
                )
                for i in range(8)
            ]
        )
    assert_same(results[1], results[0])


def test_long_expressions(frames: tuple[pl.DataFrame, pl.DataFrame]) -> None:
    results = []
    for df in frames:
        doubled, added = df["y"], df["y"]
        for i in range(60):
            doubled = (doubled + doubled) / 2
            added = added + df["x"] * i
        results.append((doubled, added))
    assert_same(results[1], results[0])


def test_simple_operations_are_deferred(
    frames: tuple[pl.DataFrame, pl.DataFrame],
) -> None:
    _, df = frames
    mask = (df["x"] > 0) & (df["c"] == "3") & df["t"]
    assert is_deferred(mask)
    assert is_deferred(mask & ~df["u"])
    assert is_deferred((df["x"] * 2 + df["a"]) / df["y"])
    assert is_deferred(df["s"].is_null())
    assert is_deferred(df["x"].fill_null(0.0))
    selected = df.filter(mask)
    assert selected._deferred is not None
    # The column of another DataFrame can have other rows.
    assert not is_deferred(df["x"] + df.select("y")["y"])


def test_empty(tmp_path: Path, plmonkeypatch: pytest.MonkeyPatch) -> None:
    plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", "0")
    data().clear().write_parquet(tmp_path / "empty.parquet")
    df = pl.read_parquet(tmp_path / "empty.parquet")
    expected = data().clear()
    for name in ("x", "s", "a"):
        assert df[name].is_empty()
        assert str(df[name]) == str(expected[name])
        for function in (
            lambda s: s.max(),
            lambda s: s.n_unique(),
            lambda s: s.value_counts(),
            lambda s: s.unique(),
            lambda s: s == s,
            lambda s: s.head(3),
            lambda s: s[0],
        ):
            actual = outcome(lambda: function(df[name]))  # noqa: B023
            assert_same(actual, outcome(lambda: function(expected[name])))  # noqa: B023


def test_special_names(tmp_path: Path, plmonkeypatch: pytest.MonkeyPatch) -> None:
    plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", "0")
    names = ["^a.*$", "*", "a", "", "index", _deferred_series._deferred.ROW_INDEX]
    expected = pl.DataFrame({name: [str(i), "x", "x"] for i, name in enumerate(names)})
    expected.write_parquet(tmp_path / "names.parquet")
    df = pl.read_parquet(tmp_path / "names.parquet")
    for name in names:
        for function in (
            lambda s: s,
            lambda s: s.value_counts(sort=True),
            lambda s: s.unique().sort(),
            lambda s: s.is_null(),
            lambda s: s == "x",
        ):
            actual = outcome(lambda: function(df[name]))  # noqa: B023
            assert_same(actual, outcome(lambda: function(expected[name])))  # noqa: B023


QUANTILE_METHODS = ("nearest", "higher", "lower", "midpoint", "linear", "equiprobable")


def in_place(name: str, *args: Any) -> Callable[[pl.DataFrame], Any]:
    """Return what a method that changes a Series returns, and leaves behind."""

    def operation(df: pl.DataFrame) -> Any:
        values = [arg(df) if callable(arg) else arg for arg in args]
        result = []
        for column in ("y", "i", "s", "a", "date", "t", "Int8", "decimal", "cat"):
            s = df[column]
            result.append(outcome(lambda: getattr(s, name)(*values)))  # noqa: B023
            result.extend([s, s.n_chunks(), s.flags, df[column]])
        return result

    return operation


# These go through the values one block after another, or have to put them together.
WHOLE_COLUMN_OPERATIONS: list[Callable[[pl.DataFrame], Any]] = [
    lambda df: [outcome(s.median) for s in df],
    lambda df: [outcome(s.arg_min) for s in df],
    lambda df: [outcome(s.arg_max) for s in df],
    lambda df: [outcome(s.approx_n_unique) for s in df],
    lambda df: [outcome(s.bitwise_and) for s in df],
    lambda df: [outcome(s.bitwise_or) for s in df],
    lambda df: [outcome(s.bitwise_xor) for s in df],
    lambda df: [outcome(s.is_sorted) for s in df],
    lambda df: [outcome(lambda: s.is_sorted(descending=True)) for s in df],  # noqa: B023
    lambda df: [outcome(lambda: s.is_sorted(nulls_last=True)) for s in df],  # noqa: B023
    lambda df: [
        outcome(lambda: s.quantile(q, method))  # noqa: B023  # type: ignore[arg-type]
        for s in df
        for q in (0, 0.3, 1.0, None, 1.5, [0.1, 0.9])
        for method in QUANTILE_METHODS
    ],
    lambda df: [outcome(s.sort) for s in df],
    lambda df: [
        outcome(lambda: s.sort(descending=True, nulls_last=True)).flags  # noqa: B023
        for s in df
        if not s.dtype.is_nested()
    ],
    in_place("sort"),
    lambda df: [
        outcome(
            lambda: s.equals(  # noqa: B023
                other,  # noqa: B023
                check_dtypes=check_dtypes,  # noqa: B023
                check_names=check_names,  # noqa: B023
                null_equal=null_equal,  # noqa: B023
            )
        )
        for s in df
        for other in (s, s.alias("other"), df["x"], df["i"], df["Int64"], s.head(5))
        for check_dtypes in (False, True)
        for check_names in (False, True)
        for null_equal in (False, True)
    ],
    lambda df: df["y"].drop_nulls().equals(df["y"].drop_nulls(), null_equal=False),
    lambda df: [
        outcome(lambda: s.set(df["t"], value))  # noqa: B023
        for s in df
        for value in (0, 2.5, "new", None, date(2020, 1, 1), 10**30, True)
    ],
    lambda df: (df["y"] * 2).set(df["y"] > df["x"], 0.0),
    lambda df: df["y"].set(df["i"], 0.0),
    in_place("scatter", [5, 999, 5, 0, 301], [1, 2, 3, 4, 5]),
    in_place("scatter", [5, 999, 5], 7),
    in_place("scatter", [5, 999, 5], None),
    in_place("scatter", [5, 999, 5], [None, 3, None]),
    in_place("scatter", [5, 999], ["12", "x"]),
    in_place("scatter", [-1, 3], 7),
    in_place("scatter", [3, 1000], 7),
    in_place("scatter", [3, None], 7),
    in_place("scatter", [3, 4], [1, 2, 3]),
    in_place("scatter", [], []),
    in_place("scatter", ["3"], 7),
    in_place("scatter", lambda df: df["i"].abs(), 7),
    in_place("append", lambda df: df["y"]),
    in_place("append", lambda df: df["a"]),
    in_place("append", lambda df: df["s"].head(3)),
    in_place("extend", lambda df: df["y"]),
    in_place("extend", lambda df: df["a"] + 1000),
    in_place("extend", lambda df: df["date"]),
    in_place("extend", [1]),
    lambda df: [
        outcome(lambda: s.new_from_index(i, n))  # noqa: B023
        for s in df
        for i in (0, 7, 999, 1000, -1)
        for n in (0, 1, 1500)
    ],
    lambda df: [s.new_from_index(3, 200_000).flags for s in df],
    lambda df: [outcome(s.shrink_dtype) for s in df],
    lambda df: [
        s.shrink_dtype() for s in (df["i"] * 200, df["a"] * 10**7, df["x"] * 2)
    ],
    lambda df: [s.to_list() for s in df],
    lambda df: [s.to_numpy() for s in df],
    lambda df: [s.to_numpy().flags.writeable for s in df],
    lambda df: [s.to_numpy(writable=True).flags.writeable for s in df],
    lambda df: [outcome(lambda: s.to_numpy(allow_copy=False)) for s in df],  # noqa: B023
    lambda df: [s.to_arrow() for s in df],
    lambda df: [s.to_pandas() for s in df],
    lambda df: df.select(pl.exclude("cat").implode()),
    lambda df: df.select(pl.col("y").implode().list.sum()),
    lambda df: df.filter(pl.col("a") < 0).select(pl.exclude("cat").implode()),
    lambda df: df.select(pl.col("a").is_in(pl.col("i").implode()).sum()),
    lambda df: df.select(pl.col("s", "c").str.join(", ")),
    lambda df: df.select(pl.col("s", "c").str.join("", ignore_nulls=False)),
    lambda df: df.select(pl.col("s").fill_null("").str.join("-", ignore_nulls=False)),
    lambda df: df.filter(pl.col("a") == 5).select(pl.col("s").str.join("-")),
    lambda df: df.filter(pl.col("a") < 0).select(pl.col("s").str.join("-")),
    lambda df: df.select(pl.lit(None, dtype=pl.String).str.join("-")),
]


@pytest.mark.parametrize("operation", WHOLE_COLUMN_OPERATIONS)
@pytest.mark.parametrize(
    "prepare",
    [
        lambda df: df,
        # Filtered rows have other chunks.
        lambda df: df.filter(pl.col("a") % 7 != 0).rechunk(),
        lambda df: df.with_columns(pl.col("a").set_sorted()),
        lambda df: df.rechunk(),
    ],
)
def test_whole_columns(
    frames: tuple[pl.DataFrame, pl.DataFrame],
    prepare: Callable[[pl.DataFrame], pl.DataFrame],
    operation: Callable[[pl.DataFrame], Any],
) -> None:
    expected, actual = (outcome(lambda: operation(prepare(df))) for df in frames)  # noqa: B023
    assert_same(actual, expected)


@pytest.mark.parametrize("op", OPERATORS)
def test_operators_on_a_single_value(
    frames: tuple[pl.DataFrame, pl.DataFrame], op: Callable[[Any, Any], Any]
) -> None:
    expected, deferred = frames
    values = [
        pl.Series("one", [2], dtype=pl.Int8),
        pl.Series("one", [-3], dtype=pl.Int64),
        pl.Series("one", [2**40], dtype=pl.UInt64),
        pl.Series("one", [2.5], dtype=pl.Float32),
        pl.Series("one", [math.nan]),
        pl.Series("one", [None], dtype=pl.Int64),
        pl.Series("one", ["3"]),
        pl.Series("one", [True]),
    ]
    for name in ("Int8", "UInt32", "Int64", "Float32", "x", "nan", "s", "t", "date"):
        for value in values:
            for swap in (False, True):
                actual, wanted = (
                    outcome(
                        lambda: op(value, df[name]) if swap else op(df[name], value)  # noqa: B023
                    )
                    for df in (deferred, expected)
                )
                assert_same(actual, wanted)


def test_to_list(frames: tuple[pl.DataFrame, pl.DataFrame]) -> None:
    expected, deferred = frames
    for name in expected.columns:
        # As text, since NaN is not equal to itself.
        assert repr(deferred[name].to_list()) == repr(expected[name].to_list()), name
    assert deferred["y"].filter(deferred["y"] > math.inf).to_list() == []
