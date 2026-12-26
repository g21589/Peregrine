"""Windows only keep the columns that they output or still read."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

import peregrine as pl
from peregrine.testing import assert_frame_equal

if TYPE_CHECKING:
    from tests.conftest import PlMonkeyPatch

c = pl.col
N = 200_000


@pytest.fixture(scope="module")
def df() -> pl.DataFrame:
    i = c.id
    return pl.select(id=pl.int_range(N)).with_columns(
        few=pl.when(i % 101 == 0).then(None).otherwise(i % 97),
        many=pl.when(i % 101 == 0).then(None).otherwise(i * 7919 % 150_000),
        # There are few groups in the first half.
        late=pl.when(i < N // 2).then(i % 5).otherwise(i),
        early=pl.when(i < N // 2).then(i).otherwise(i % 5),
        text=(i % 1000).cast(pl.String),
        x=pl.when(i % 7 == 0).then(None).otherwise(i % 1000),
        y=(i % 500).cast(pl.Float64),
    )


WINDOWS = {
    "a": c.x.sum(),
    "b": c.y.mean(),
    "c": c.x.min(),
    "d": c.x.max(),
    "e": c.x.count(),
    "f": pl.len(),
    "g": c.y.std(),
}


@pytest.mark.parametrize("budget", [None, "0"])
@pytest.mark.parametrize(
    "columns",
    [
        [],
        ["id"],
        ["x"],
        ["key"],
        ["text", "id"],
        ["id", "few", "many", "late", "early", "text", "x", "y"],
    ],
)
@pytest.mark.parametrize(
    "key", ["few", "many", "late", "early", "text", ["few", "text"], ["many", "text"]]
)
def test_output_columns(
    df: pl.DataFrame,
    key: Any,
    columns: list[str],
    budget: str | None,
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "5000")
    if budget is not None:
        plmonkeypatch.setenv("POLARS_OOC_MEMORY_BUDGET_MB", budget)
    if columns == ["key"]:
        columns = [key] if isinstance(key, str) else key
    windows = {name: agg.over(key) for name, agg in WINDOWS.items()}
    q = df.lazy().select(*columns, **windows)
    plan = q.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
    assert plan is not None
    assert "scalar-window" in plan
    assert_frame_equal(
        q.collect(engine="streaming"), q.collect(engine="in-memory"), rel_tol=1e-12
    )


# The rows can be evaluated in any order, or only in that of the input.
ROW_WINDOWS = {
    True: {"a": c.x.rank("min"), "b": c.y.rank("dense")},
    False: {"a": c.x.cum_sum(), "b": c.y.shift(1), "d": c.x.rank("ordinal")},
}


@pytest.mark.parametrize("budget", [None, "0"])
@pytest.mark.parametrize("maintain_order", [True, False])
@pytest.mark.parametrize("any_order", [True, False])
@pytest.mark.parametrize(
    "columns", [[], ["id"], ["x"], ["key"], ["x", "y", "key"], ["text", "id", "x"]]
)
@pytest.mark.parametrize("key", ["few", "many", ["few", "text"]])
def test_output_columns_of_row_windows(
    df: pl.DataFrame,
    key: Any,
    columns: list[str],
    any_order: bool,
    maintain_order: bool,
    budget: str | None,
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "5000")
    # Partitions the rows as they arrive, if they can be evaluated in any order.
    plmonkeypatch.setenv("POLARS_WINDOW_MAX_WHOLE_BYTES", "1000000")
    if budget is not None:
        plmonkeypatch.setenv("POLARS_OOC_MEMORY_BUDGET_MB", budget)
    if "key" in columns:
        keys = [key] if isinstance(key, str) else key
        columns = [name for name in columns if name != "key"] + keys
    windows = {name: e.over(key) for name, e in ROW_WINDOWS[any_order].items()}
    q = df.lazy().select(*columns, **windows)
    if not maintain_order:
        q = q.sort(pl.all())
    plan = q.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
    assert plan is not None
    options = f"{maintain_order=}, ordered_eval={not any_order}"
    assert f"window[{options}]".replace("=", ": ").lower() in plan
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


@pytest.mark.parametrize("key", ["few", "many"])
def test_some_windows_are_dropped(df: pl.DataFrame, key: str) -> None:
    q = df.lazy().with_columns(a=c.x.sum().over(key), b=c.x.max().over(key))
    row_windows = q.with_columns(a=c.x.cum_sum().over(key), b=c.x.shift().over(key))
    for windows in [q, row_windows]:
        for select in [c.b, c.a + c.id, pl.lit(1).alias("one")]:
            assert_frame_equal(
                windows.select("id", select).collect(engine="streaming"),
                windows.select("id", select).collect(engine="in-memory"),
            )
    q = q.with_columns(d=c.a - c.b).filter(c.d > 10)
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


def test_window_used_twice(df: pl.DataFrame) -> None:
    q = df.lazy().with_columns(a=c.x.sum().over("few"))
    q = pl.concat([q.select("id", "a"), q.select(c.x, c.a + 1).rename({"x": "id"})])
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))
