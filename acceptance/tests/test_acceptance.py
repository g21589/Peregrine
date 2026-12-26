"""Tests of the harness: it must catch each kind of failure it exists to catch."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest

from acceptance import bench, group_by, upstream
from acceptance.digest import digest
from acceptance.exact_statistics import statistics
from acceptance.group_by_cases import STATISTICS, cases, make_data
from acceptance.group_by_worker import plain
from acceptance.queries import QUERIES
from acceptance.tpch import TPCH_QUERIES

ROOT = Path(__file__).resolve().parents[2]
BASELINE = bench.Target(sys.executable, "polars")

FRAME = pl.DataFrame(
    {
        "i": [1, None, 3],
        "f": [0.1, None, float("nan")],
        "s": ["a", None, "long enough to leave the inline view"],
        "b": [True, None, False],
        "d": pl.Series([0, None, 2], dtype=pl.Date),
        "l": [[1, 2], None, []],
        "st": [{"x": 1}, {"x": None}, {"x": 3}],
        "c": pl.Series(["u", None, "v"], dtype=pl.Categorical),
        "dec": pl.Series(["1.5", None, "2.5"]).cast(pl.Decimal(10, 2)),
    }
)


def test_digest_ignores_chunks_and_offsets() -> None:
    chunked = pl.concat([FRAME[:1], FRAME[1:]], rechunk=False)
    padded = pl.concat([FRAME, FRAME, FRAME])[3:6]
    assert digest(chunked, ordered=True) == digest(FRAME, ordered=True)
    assert digest(padded, ordered=True) == digest(FRAME, ordered=True)


@pytest.mark.parametrize(
    "changed",
    [
        FRAME.with_columns(pl.col("i") + 1),
        FRAME.with_columns(pl.col("i").fill_null(0)),
        FRAME.with_columns(pl.col("i").cast(pl.Int32)),
        FRAME.with_columns(pl.col("f") * (1 + 2**-52)),
        FRAME.with_columns(pl.col("s").fill_null("")),
        FRAME.with_columns(pl.col("l").list.reverse()),
        FRAME.with_columns(pl.col("dec") * 2),
        FRAME.rename({"i": "j"}),
        FRAME.select(reversed(FRAME.columns)),
        FRAME[:2],
        FRAME.reverse(),
    ],
)
def test_digest_sees_every_difference(changed: pl.DataFrame) -> None:
    assert digest(changed, ordered=True) != digest(FRAME, ordered=True)


def test_digest_of_unordered_results() -> None:
    df = pl.DataFrame({"a": [1, 2, 2], "b": ["x", "y", None]})
    assert digest(df, ordered=False) == digest(df.reverse(), ordered=False)
    assert digest(df, ordered=False) != digest(df[:2], ordered=False)


def _sample(**changes: float | str) -> bench.Sample:
    values = dict(seconds=1.0, peak_mb=1000.0, written_mb=0.0, result_mb=1.0, rows=1, digest="x")
    return bench.Sample(**(values | changes))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("query", "candidate", "output", "failures"),
    [
        ("sort_float", {"peak_mb": 200.0}, "identical", []),
        ("sort_float", {"peak_mb": 201.0}, "identical", ["memory"]),
        ("lazy_sort", {"peak_mb": 1000.0}, "identical", []),
        ("lazy_sort", {"peak_mb": 1100.0}, "identical", ["memory"]),
        ("sort_float", {"peak_mb": 200.0, "seconds": 1.2}, "identical", ["speed"]),
        ("sort_float", {"peak_mb": 200.0, "written_mb": 2.0}, "identical", ["disk"]),
        ("sort_float", {"peak_mb": 200.0}, "different", ["output"]),
        ("sort_float", {"peak_mb": 200.0}, "float noise", []),
    ],
)
def test_judge(query: str, candidate: dict, output: str, failures: list[str]) -> None:
    outcome = bench.judge(QUERIES[query], [_sample()], [_sample(**candidate)], output)
    assert outcome.failures == failures


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return bench.ensure_data(BASELINE, 20_000, tmp_path_factory.mktemp("cache"))


@pytest.mark.parametrize("name", QUERIES)
def test_polars_matches_itself(name: str, data: Path) -> None:
    (outcome,) = bench.bench(BASELINE, BASELINE, [QUERIES[name]], data, repeats=1)
    assert outcome.output in {"identical", "float noise"}


@pytest.fixture(scope="module")
def tpch_data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("tpch")
    generator = Path(sys.executable).parent / "tpchgen-cli"
    subprocess.run([generator, "parquet", "-s", "0.01", "--output-dir", out], check=True)
    return out


@pytest.mark.parametrize("name", TPCH_QUERIES)
def test_polars_matches_itself_in_tpch(name: str, tpch_data: Path) -> None:
    (outcome,) = bench.bench(BASELINE, BASELINE, [TPCH_QUERIES[name]], tpch_data, repeats=1)
    assert outcome.output == "identical"


@pytest.mark.parametrize(
    ("factor", "output"), [("1 + 2**-50", "float noise"), ("1 + 1e-9", "different")]
)
def test_float_tolerance(
    factor: str, output: str, data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _fake_module(
        tmp_path, monkeypatch, f"return df.with_columns(_pl.col('price') * ({factor}))"
    )
    (outcome,) = bench.bench(BASELINE, fake, [QUERIES["group_high"]], data, repeats=1)
    assert outcome.output == output


def _fake_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str) -> bench.Target:
    """A candidate that is Polars, except for a patched `read_parquet`."""
    (tmp_path / "fake.py").write_text(
        "from polars import *\nimport polars as _pl\n"
        f"def read_parquet(path):\n    df = _pl.read_parquet(path)\n    {body}\n"
    )
    monkeypatch.setattr(bench, "_env", lambda: {"PATH": "", "PYTHONPATH": f"{ROOT}:{tmp_path}"})
    return bench.Target(sys.executable, "fake")


@pytest.mark.parametrize(
    ("body", "failure"),
    [
        ("return df.with_columns(_pl.col('qty') + (_pl.col('id') == 7))", "output"),
        ("df.write_ipc('/dev/shm/acceptance-spill'); return df", "disk"),
        ("raise MemoryError", "error: exit code 1: MemoryError"),
    ],
)
def test_bad_candidate_is_caught(
    body: str, failure: str, data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _fake_module(tmp_path, monkeypatch, body)
    try:
        (outcome,) = bench.bench(BASELINE, fake, [QUERIES["read_all"]], data, repeats=1)
    finally:
        Path("/dev/shm/acceptance-spill").unlink(missing_ok=True)
    assert failure in outcome.failures


def test_worker_sees_the_peak(tmp_path: Path, data: Path, monkeypatch) -> None:
    body = "import numpy as np; np.ones(50_000_000); return df"
    fake = _fake_module(tmp_path, monkeypatch, body)
    sample = bench.run_worker(fake, QUERIES["read_all"], data)
    assert 380 < sample.peak_mb < 600


@pytest.mark.parametrize(
    ("patch", "message"),
    [("__version__ = '1.0.0'", "must be Polars"), ("get_index_type = lambda: UInt64", "UInt64")],
)
def test_wrong_baseline_is_refused(
    patch: str, message: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "fake.py").write_text(
        f"from polars import *\nfrom polars import __version__\n{patch}\n"
    )
    monkeypatch.setattr(bench, "_env", lambda: {"PYTHONPATH": str(tmp_path)})
    fake = bench.Target(sys.executable, "fake")
    with pytest.raises(SystemExit, match=message):
        bench.check_targets(fake, BASELINE)


def test_regressions() -> None:
    baseline = {"a": "passed", "b": "passed", "c": "failed", "d": "skipped", "e": "passed"}
    candidate = {"a": "passed", "b": "failed", "c": "failed", "d": "failed"}
    assert upstream.regressions(baseline, candidate) == ["b", "e"]


@pytest.fixture(scope="module")
def exact() -> group_by.ExactStatistics:
    return group_by.ExactStatistics()


def aggregate(name: str, column: str, change: str = "") -> list:
    df, _ = make_data(pl)
    aggregation = eval(STATISTICS[name].replace("C", f"pl.col('{column}')") + change)
    return [
        plain(pl, df.group_by(key).agg(aggregation.alias("x")).sort(key).drop_nulls(key))
        for key in ("k", "u")
    ]


@pytest.mark.parametrize("column", ["i64", "dense", "special", "bool"])
@pytest.mark.parametrize("name", STATISTICS)
def test_statistics_of_groups_are_exact(
    exact: group_by.ExactStatistics, name: str, column: str
) -> None:
    case = f"{STATISTICS[name]} [{column}]"
    checked, wrong = exact.wrong(case, aggregate(name, column))
    assert not wrong
    assert checked or column in ("special", "bool")


@pytest.mark.parametrize("name", ["sum", "mean", "var_1", "median", "skew", "corr", "entropy"])
def test_wrong_statistics_are_caught(exact: group_by.ExactStatistics, name: str) -> None:
    case = f"{STATISTICS[name]} [dense]"
    checked, wrong = exact.wrong(case, aggregate(name, "dense", " * (1 + 1e-7)"))
    assert len(wrong) > checked / 2


def test_exact_statistics() -> None:
    output = statistics([1.0, 2.0, None, 4.0], [1, 1, 5, 2])
    expected = {"sum": 7.0, "count": 3, "null_count": 1, "median": 2.0, "arg_max": 3}
    expected |= {"var_1": 7 / 3, "var_0": 14 / 9, "std_1": (7 / 3) ** 0.5, "weighted_mean": 2.75}
    expected |= {"quantile_0.25_linear": 1.5, "quantile_0.75_higher": 4.0}
    assert {name: float(output[name].value) for name in expected} == pytest.approx(expected)
    assert output["mode"].matches([None, 4.0, 2.0, 1.0])
    assert not output["mode"].matches([4.0, 2.0, 1.0])
    assert statistics([None], [1])["mean"].value is None


ROWS = pl.DataFrame({"k": [1, 2], "x": [0.5, float("nan")], "t": ["a", None]})


@pytest.mark.parametrize(
    ("changed", "kind"),
    [
        (ROWS, "identical"),
        (ROWS.with_columns(pl.col("x") * (1 + 1e-15)), "rounding"),
        (ROWS.with_columns(pl.col("x") * (1 + 1e-7)), "value"),
        (ROWS.with_columns(pl.col("x").fill_nan(None)), "value"),
        (ROWS.with_columns(pl.col("t").fill_null("")), "value"),
        (ROWS.with_columns(pl.col("k").cast(pl.Int32)), "schema"),
        (ROWS.head(1), "shape"),
        (ROWS.reverse(), "value"),
        (("error", "ComputeError", "text"), "error"),
    ],
)
def test_group_by_results_are_compared(changed: object, kind: str) -> None:
    actual = changed if isinstance(changed, tuple) else plain(pl, changed)
    assert group_by.compare(actual, plain(pl, ROWS)).kind == kind


def test_group_by_cases_of_polars(exact: group_by.ExactStatistics) -> None:
    """The cases say what they are meant to say: few of them may raise an error."""
    assert len(cases()) > 5000
    # Sums of numbers that nearly cancel each other cannot be compared.
    assert all("sum" in name for name in set(exact.cases) - set(cases()))
    df, other = make_data(pl)
    names = {"pl": pl, "cs": pl.selectors, "other": other, "df": df}
    names["by_key"] = lambda df: df
    failed = 0
    selected = list(cases().values())[::25]
    for code in selected:
        try:
            eval(code, names)
        except pl.exceptions.PolarsError:
            failed += 1
    assert failed < len(selected) / 5
