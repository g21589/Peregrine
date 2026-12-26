"""The comparison of single operations must contain the whole public API."""

from __future__ import annotations

import inspect
from collections.abc import Iterator
from pathlib import Path

import polars as pl
import pytest
from polars.dataframe.group_by import GroupBy

from acceptance import bench, tables, worker
from acceptance.digest import digest
from acceptance.operations import NOT_MEASURED, OPERATIONS
from acceptance.tests.test_acceptance import BASELINE


def _public(owner: object) -> set[str]:
    return {name for name in dir(owner) if not name.startswith("_")}


def _api() -> Iterator[str]:
    """Every public method and function, without those that a class shares with another one."""
    yield from (f"DataFrame.{name}" for name in _public(pl.DataFrame))
    yield from (f"LazyFrame.{name}" for name in _public(pl.LazyFrame) - _public(pl.DataFrame))
    yield from (f"GroupBy.{name}" for name in _public(GroupBy))
    yield from (f"Expr.{name}" for name in _public(pl.Expr))
    yield from (f"Series.{name}" for name in _public(pl.Series) - _public(pl.Expr))
    column, series = pl.col("a"), pl.Series([1])
    for namespace in ("str", "dt", "list", "arr", "struct", "map", "cat", "bin"):
        names = _public(getattr(column, namespace))
        yield from (f"Expr.{namespace}.{name}" for name in names)
        more = _public(getattr(series, namespace)) - names
        yield from (f"Series.{namespace}.{name}" for name in more)
    for name in pl.__all__:
        item = getattr(pl, name)
        if callable(item) and not inspect.isclass(item) and name.islower():
            yield f"pl.{name}"


def test_no_operation_is_missing() -> None:
    measured = {name.split(":")[0] for name in OPERATIONS}
    left_out = {
        f"{owner}.{name}"
        for groups in NOT_MEASURED.values()
        for owner, names in (group.split(":") for group in groups)
        for name in names.split()
    }
    assert not left_out & measured
    api = set(_api())
    assert sorted(api - measured - left_out) == []
    assert sorted(left_out - api) == []


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cache = tmp_path_factory.mktemp("cache")
    return bench.ensure_data(BASELINE, 2_000, cache, operations=True)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", OPERATIONS)
def test_operation_runs(name: str, data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(data)  # The operation changes the directory. This changes it back.
    query = OPERATIONS[name]
    result = query.run(pl, data)
    frame = worker.as_frame(pl, result, query.writes)
    assert digest(frame, ordered=query.ordered)
    for file in data.glob("out.*"):
        file.unlink()


def test_operation_is_measured(data: Path) -> None:
    names = ["DataFrame.sort", "DataFrame.write_parquet", "DataFrame.partition_by"]
    outcomes = bench.bench(BASELINE, BASELINE, [OPERATIONS[n] for n in names], data, repeats=2)
    assert [o.output for o in outcomes] == ["identical"] * 3
    assert not list(data.glob("out.*"))


def test_tables() -> None:
    def outcome(query: str, candidate_mb: float, candidate_s: float) -> bench.Outcome:
        samples = [
            bench.Sample(seconds, mb, 0.0, 1.0, 1, "x")
            for seconds, mb in ((2.0, 1000.0), (candidate_s, candidate_mb))
        ]
        return bench.judge(OPERATIONS[query], samples[:1], samples[1:], "identical")

    text = tables.render(
        {
            "Expr.or_": outcome("Expr.or_", 100.0, 1.0),
            "Expr.xor": outcome("Expr.xor", 500.0, 4.0),
        }
    )
    column = 'pl.col("price") > 50'
    assert "| 70% | 1 of 2 | 1.2× | 1 of 2 |" in text
    assert (
        f'| `({column}) \\| (pl.col("qty") > 50)` | 1,000 | 100 | 90% | 2.00 | 1.00 | 2.0× |'
        in text
    )
    assert "| 1,000 | 500 | **50%** | 2.00 | 4.00 | **0.5×** |" in text
