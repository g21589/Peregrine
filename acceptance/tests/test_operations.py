"""The comparison of single operations must contain the whole public API."""

from __future__ import annotations

import inspect
import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import asdict, replace
from pathlib import Path

import polars as pl
import pytest
from polars.dataframe.group_by import GroupBy
from polars.testing import assert_frame_equal

from acceptance import bench, tables, worker
from acceptance.digest import digest
from acceptance.operations import EAGER_ONLY, NOT_MEASURED, OPERATIONS
from acceptance.queries import QUERIES
from acceptance.tests.test_acceptance import BASELINE
from acceptance.tpch import TPCH_QUERIES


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
    queries = [OPERATIONS[n] for n in names]
    outcomes = list(bench.bench(BASELINE, BASELINE, queries, data, repeats=2, lazy=True))
    assert [o.output for o in outcomes] == ["identical"] * 3
    assert [o.lazy_mb is not None for o in outcomes] == [True, True, False]
    assert not list(data.glob("out.*"))


# Estimates of the two engines differ, and so does the order of equal keys.
DIFFERENT_IF_LAZY = {
    "DataFrame.sort:4",
    "Expr.approx_n_unique",
    "few.agg:16",
    "many.agg:16",
}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", [name for name, query in OPERATIONS.items() if query.can_be_lazy])
def test_lazy_operation_gives_the_same(
    name: str, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(data)
    query = OPERATIONS[name]
    frames = []
    for run in (query.run, query.run_lazy):
        frames.append(worker.as_frame(pl, run(pl, data), query.writes))
        for file in data.glob("out.*"):
            file.unlink()
    if name == "DataFrame.describe":
        # The mean of a time is rounded to microseconds, after additions in any order.
        frames = [
            frame.with_columns(pl.col("ts").str.head(len("2025-01-01 00:00:00")))
            for frame in frames
        ]
    if name in DIFFERENT_IF_LAZY:
        assert frames[0].schema == frames[1].schema
    else:
        assert_frame_equal(*frames, check_row_order=query.ordered, rel_tol=1e-9, abs_tol=1e-9)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", sorted(EAGER_ONLY - {"DataFrame.serialize", "pl.read_database"}))
def test_eager_operation_has_no_lazy_version(
    name: str, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(data)
    with pytest.raises((AttributeError, TypeError, pl.exceptions.ComputeError)):
        OPERATIONS[name].run_lazy(pl, data)


def test_tables(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def outcome(name: str, mb: float, seconds: float, lazy: tuple | None) -> bench.Outcome:
        samples = [bench.Sample(s, m, 0.0, 1.0, 1, "x") for s, m in ((2.0, 1000.0), (seconds, mb))]
        query = (OPERATIONS | QUERIES | TPCH_QUERIES)[name]
        o = bench.judge(query, samples[:1], samples[1:], "identical")
        if lazy:
            o = replace(o, lazy_mb=lazy[0], lazy_s=lazy[1])
            if not query.code:
                o = replace(o, candidate_lazy_mb=lazy[0], candidate_lazy_s=lazy[1])
        return o

    outcomes = [
        outcome("Expr.or_", 100.0, 1.0, (400.0, 1.5)),
        outcome("Expr.xor", 500.0, 4.0, (250.0, 2.0)),
        outcome("DataFrame.to_dicts", 800.0, 1.0, None),
        outcome("pl.scan_parquet", 500.0, 1.0, None),
        *(outcome(name, 100.0, 1.0, (400.0, 1.5)) for name in tables.HEADLINES),
        *(outcome(name, 100.0, 1.0, (400.0, 1.5)) for name in TPCH_QUERIES),
    ]
    failed = {f"{way}_{unit}": math.nan for way in ("baseline",) for unit in ("mb", "s")}
    outcomes[-1] = replace(outcomes[-1], **failed)
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"outcomes": [asdict(o) for o in outcomes]}))
    (tmp_path / "docs" / "benchmarks").mkdir(parents=True)
    (tmp_path / "py-polars").mkdir()
    marks = {"README.md": ("headlines", "tpch"), "docs/benchmarks.md": ("results",)}
    marks["py-polars/PYPI.md"] = ("headlines",)
    for file, names in marks.items():
        text = "\n".join(f"<!-- {n}: start -->\nold\n<!-- {n}: end -->" for n in names)
        (tmp_path / file).write_text(text)
    monkeypatch.setattr(tables, "ROOT", tmp_path)
    tables.main([str(report)])

    readme = (tmp_path / "README.md").read_text()
    assert "| Sort | 1,000 MB · 2.00 s | 400 MB · 1.50 s | **100 MB · 1.00 s** |" in readme
    assert "| Queries that finish | 21 of 22 | 22 of 22 | 22 of 22 | 22 of 22 |" in readme
    assert "old" not in readme
    text = (tmp_path / "docs" / "benchmarks.md").read_text()
    column = 'pl.col("price") > 50'
    assert (
        f'| `({column}) \\| (pl.col("qty") > 50)` | 1,000 | 400 | 100 | 2.00 | 1.50 | 1.00 |'
        in text
    )
    assert "| 1,000 | 250 | 500 ▲ | 2.00 | 2.00 | 4.00 ▲ |" in text
    assert "| `df.head(1_000_000).to_dicts()` | 1,000 | – | 800 | 2.00 | – | 1.00 |" in text
    assert "| failed | 400 | 100 | 400 | failed | 1.50 | 1.00 | 1.50 |" in text
    assert '| `pl.scan_parquet("fact.parquet").collect()` | 1,000 | 500 | 2.00 | 1.00 |' in text
    picture = ET.parse(tmp_path / "docs" / "benchmarks" / "overview.svg").getroot()
    assert len(picture.findall("{*}path")) == 3 * 2 * len(tables.PICTURE) + 2
