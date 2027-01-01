"""Compare memory, speed and output of a candidate against the baseline."""

from __future__ import annotations

import json
import math
import os
import shutil
import statistics
import subprocess
import tempfile
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from acceptance import POLARS_VERSION
from acceptance.queries import Query

ROOT = Path(__file__).resolve().parent.parent

EAGER_MEMORY_LIMIT = 0.20  # The project goal: 80% less than eager Polars.
LAZY_MEMORY_LIMIT = 1.05  # Lazy Polars already streams, so only guard against regressions.
LAZY_MEMORY_NOISE_MB = 32
TIME_LIMIT = 1.10
TIME_NOISE_SECONDS = 0.05
WRITE_LIMIT_MB = 1.0  # No external storage: anything above this counts as spilling.
FLOAT_REL_TOL = 1e-12


@dataclass(frozen=True)
class Target:
    python: str
    module: str


@dataclass(frozen=True)
class Sample:
    seconds: float
    peak_mb: float
    written_mb: float
    result_mb: float
    rows: int
    digest: str


class WorkerError(RuntimeError):
    pass


@dataclass(frozen=True)
class Outcome:
    query: str
    eager: bool
    baseline_mb: float
    candidate_mb: float
    baseline_s: float
    candidate_s: float
    result_mb: float
    output: str
    """`identical`, `float noise`, `different` or `not compared`."""
    failures: list[str]
    lazy_mb: float | None = None
    """The same query with a LazyFrame of Polars. Not a number if it failed, and None if it was not
    run."""
    lazy_s: float | None = None
    candidate_lazy_mb: float | None = None
    """The same query with a LazyFrame of the candidate."""
    candidate_lazy_s: float | None = None

    @property
    def saved(self) -> float:
        return 1 - self.candidate_mb / self.baseline_mb

    @property
    def ceiling(self) -> float:
        """Largest saving possible while the result is held uncompressed."""
        return 1 - self.result_mb / self.baseline_mb


def check_targets(baseline: Target, candidate: Target) -> None:
    """Refuse to compare against another release or another runtime.

    Polars silently prefers `polars-runtime-64` when it is installed. That runtime has
    64-bit row indexes, so it uses more memory and returns other types.
    """

    def ask(target: Target, expression: str) -> str:
        code = f"import {target.module} as pl; print({expression})"
        cmd = [target.python, "-c", code]
        return subprocess.run(
            cmd, env=_env(), stdout=subprocess.PIPE, text=True, check=True
        ).stdout.strip()

    if (version := ask(baseline, "pl.__version__")) != POLARS_VERSION:
        raise SystemExit(f"The baseline must be Polars {POLARS_VERSION}, not {version}.")
    for target in (baseline, candidate):
        if (index := ask(target, "pl.get_index_type()")) != "UInt32":
            raise SystemExit(
                f"{target.module} in {target.python} has {index} row indexes instead of "
                "UInt32. Uninstall polars-runtime-64 there."
            )


def _env() -> dict[str, str]:
    return os.environ | {"PYTHONPATH": str(ROOT)}


def run_worker(
    target: Target,
    query: Query,
    data: Path,
    save: Path | None = None,
    compare: bool = True,
    lazy: bool = False,
) -> Sample:
    """Run a query once. Without `compare`, this leaves out the digest, which can take longer."""
    flags = ["compare" if compare else "", "lazy" if lazy else ""]
    args = [target.module, query.name, str(data), str(save or ""), *flags]
    proc = subprocess.run(
        [target.python, "-m", "acceptance.worker", *args],
        env=_env(),
        capture_output=True,
        text=True,
    )
    for file in data.glob("out.*") if query.writes else ():
        file.unlink()
    if proc.returncode != 0:
        tail = proc.stderr.strip().splitlines()[-1:] or ["no output"]
        raise WorkerError(f"exit code {proc.returncode}: {tail[0]}")
    return Sample(**json.loads(proc.stdout.splitlines()[-1]))


def ensure_data(target: Target, rows: int, cache: Path, operations: bool = False) -> Path:
    data = cache / f"rows-{rows}"
    cmd = [target.python, "-m", "acceptance.datagen", str(rows), str(data)]
    # The last files that are written.
    if not (data / "fact.arrow").exists():
        subprocess.run(cmd, env=_env(), check=True)
    if operations and not (data / "fact.sqlite").exists():
        subprocess.run([*cmd, "operations"], env=_env(), check=True)
    return data


def _warm_page_cache(data: Path) -> None:
    """Read all files, so that no run pays for the disk."""
    for path in data.rglob("*"):
        if path.is_file():
            with path.open("rb") as file, open(os.devnull, "wb") as devnull:
                shutil.copyfileobj(file, devnull, 1 << 20)


def _close_enough(baseline: Target, candidate: Target, query: Query, data: Path) -> bool:
    """Compare values with a float tolerance, using the baseline to do the comparison."""
    script = (
        "import sys, polars as pl\n"
        "from polars.testing import assert_frame_equal\n"
        "a, b = (pl.read_ipc(p) for p in sys.argv[1:3])\n"
        "try:\n"
        f"    assert_frame_equal(a, b, check_exact=False, rel_tol={FLOAT_REL_TOL}, abs_tol=0)\n"
        "except AssertionError:\n"
        "    print('different')\n"
        "else:\n"
        "    print('close')\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        files = [Path(tmp) / "baseline.arrow", Path(tmp) / "candidate.arrow"]
        for target, file in zip((baseline, candidate), files, strict=True):
            run_worker(target, query, data, save=file)
        cmd = [baseline.python, "-c", script, *map(str, files)]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=True)
        return proc.stdout.strip() == "close"


def _compare_output(
    baseline: Target,
    candidate: Target,
    query: Query,
    data: Path,
    expected: set[str],
    actual: set[str],
) -> str:
    if not expected and not actual:
        return "not compared"
    if len(expected) == 1 and actual == expected:
        return "identical"
    if query.float_sum and _close_enough(baseline, candidate, query, data):
        return "float noise"
    return "different"


def _median_and_fastest(samples: list[Sample]) -> tuple[float, float]:
    """The memory and the time of a query, not numbers if it failed."""
    if not samples:
        return math.nan, math.nan
    # The fastest run is the one that other work on the machine disturbed the least.
    return statistics.median(s.peak_mb for s in samples), min(s.seconds for s in samples)


def judge(query: Query, base: list[Sample], cand: list[Sample], output: str) -> Outcome:
    base_mb, base_s = _median_and_fastest(base)
    cand_mb, cand_s = _median_and_fastest(cand)
    if query.eager:
        limit_mb = base_mb * EAGER_MEMORY_LIMIT
    else:
        limit_mb = base_mb * LAZY_MEMORY_LIMIT + LAZY_MEMORY_NOISE_MB

    failures = []
    if output == "different":
        failures.append("output")
    if cand_mb > limit_mb:
        failures.append("memory")
    if cand_s > base_s * TIME_LIMIT + TIME_NOISE_SECONDS:
        failures.append("speed")
    if not query.writes and max((s.written_mb for s in cand), default=0) > WRITE_LIMIT_MB:
        failures.append("disk")
    return Outcome(
        query=query.name,
        eager=query.eager,
        baseline_mb=base_mb,
        candidate_mb=cand_mb,
        baseline_s=base_s,
        candidate_s=cand_s,
        result_mb=base[0].result_mb if base else math.nan,
        output=output,
        failures=failures,
    )


def bench(
    baseline: Target,
    candidate: Target,
    queries: Iterable[Query],
    data: Path,
    repeats: int,
    lazy: bool = False,
    compare: bool = True,
) -> Iterable[Outcome]:
    """Run each query with both. With `lazy`, run it with LazyFrames too, if it can be."""
    for query in queries:
        ways = {"base": (baseline, False), "cand": (candidate, False)}
        if lazy and query.eager and query.can_be_lazy:
            ways["lazy"] = (baseline, True)
            if not query.code:  # Of hundreds of single operations, this would say the same.
                ways["cand lazy"] = (candidate, True)
        samples: dict[str, list[Sample]] = {way: [] for way in ways}
        errors: dict[str, WorkerError] = {}
        # Alternate, so that a slow spell on the machine affects all of them.
        for i in range(repeats):
            # Hundreds of single operations: compare the results of each once.
            digest = compare and (i == 0 or not query.code)
            for way, (target, is_lazy) in ways.items():
                if way in errors:
                    continue
                try:
                    sample = run_worker(
                        target, query, data, compare=digest and not is_lazy, lazy=is_lazy
                    )
                    samples[way].append(sample)
                except WorkerError as exc:
                    # Polars runs out of memory in some queries. See what the others need.
                    errors[way] = exc
                    samples[way].clear()
        base, cand = samples["base"], samples["cand"]
        output = "error"
        if base and cand:
            output = _compare_output(
                baseline,
                candidate,
                query,
                data,
                {s.digest for s in base} - {""},
                {s.digest for s in cand} - {""},
            )
        outcome = judge(query, base, cand, output)
        if not (base and cand):
            error = errors.get("cand") or errors["base"]
            outcome = replace(outcome, failures=[f"error: {error}"])
        for way, name in (("lazy", "lazy"), ("cand lazy", "candidate_lazy")):
            if way in ways:
                mb, seconds = _median_and_fastest(samples[way])
                outcome = replace(outcome, **{f"{name}_mb": mb, f"{name}_s": seconds})
        yield outcome


HEADER = (
    "| Query | Style | Baseline MB | Lazy MB | Candidate MB | Saved | Most possible* "
    "| Baseline s | Lazy s | Candidate s | Output | Fails |\n"
    "|---|---|---|---|---|---|---|---|---|---|---|---|"
)
FOOTNOTE = (
    "\\* The saving if everything except the uncompressed result took no memory. "
    "Below 80%, the memory target needs a compressed result."
)


def row(o: Outcome) -> str:
    style = "eager" if o.eager else "lazy"
    lazy_mb = "" if o.lazy_mb is None else f"{o.lazy_mb:.0f}"
    lazy_s = "" if o.lazy_s is None else f"{o.lazy_s:.2f}"
    return (
        f"| {o.query} | {style} | {o.baseline_mb:.0f} | {lazy_mb} | {o.candidate_mb:.0f} "
        f"| {o.saved:.0%} | {o.ceiling:.0%} "
        f"| {o.baseline_s:.2f} | {lazy_s} | {o.candidate_s:.2f} "
        f"| {o.output} | {', '.join(o.failures) or '-'} |"
    )


def run(
    baseline: Target,
    candidate: Target,
    queries: list[Query],
    data: Path,
    repeats: int,
    out: Path | None,
    resume: bool = False,
    lazy: bool = False,
    compare: bool = True,
) -> bool:
    """Run the queries. With `resume`, leave out those that the report in `out` has already."""
    outcomes = []
    if resume and out and out.exists():
        outcomes = [Outcome(**o) for o in json.loads(out.read_text())["outcomes"]]
        done = {o.query for o in outcomes}
        queries = [q for q in queries if q.name not in done]
    _warm_page_cache(data)
    print(HEADER)
    for outcome in bench(baseline, candidate, queries, data, repeats, lazy, compare):
        print(row(outcome), flush=True)
        outcomes.append(outcome)
        if out:
            report = {
                "data": data.name,
                "repeats": repeats,
                "outcomes": [asdict(o) for o in outcomes],
            }
            out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n{FOOTNOTE}")
    return not any(o.failures for o in outcomes)
