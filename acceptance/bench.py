"""Compare memory, speed and output of a candidate against the baseline."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import statistics
import subprocess
import tempfile
from collections.abc import Iterable
from dataclasses import asdict, dataclass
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
    """`identical`, `float noise` or `different`."""
    failures: list[str]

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
    target: Target, query: Query, data: Path, save: Path | None = None, compare: bool = True
) -> Sample:
    """Run a query once. Without `compare`, this leaves out the digest, which can take longer."""
    args = [target.module, query.name, str(data), str(save or ""), "compare" if compare else ""]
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
    if len(expected) == 1 and actual == expected:
        return "identical"
    if query.float_sum and _close_enough(baseline, candidate, query, data):
        return "float noise"
    return "different"


def judge(query: Query, base: list[Sample], cand: list[Sample], output: str) -> Outcome:
    base_mb = statistics.median(s.peak_mb for s in base)
    cand_mb = statistics.median(s.peak_mb for s in cand)
    # The fastest run is the one that other work on the machine disturbed the least.
    base_s, cand_s = min(s.seconds for s in base), min(s.seconds for s in cand)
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
    if not query.writes and max(s.written_mb for s in cand) > WRITE_LIMIT_MB:
        failures.append("disk")
    return Outcome(
        query=query.name,
        eager=query.eager,
        baseline_mb=base_mb,
        candidate_mb=cand_mb,
        baseline_s=base_s,
        candidate_s=cand_s,
        result_mb=base[0].result_mb,
        output=output,
        failures=failures,
    )


def bench(
    baseline: Target, candidate: Target, queries: Iterable[Query], data: Path, repeats: int
) -> Iterable[Outcome]:
    for query in queries:
        base, cand = [], []
        try:
            # Alternate, so that a slow spell on the machine affects both sides.
            for i in range(repeats):
                # Hundreds of single operations: compare the results of each once.
                compare = i == 0 or not query.code
                base.append(run_worker(baseline, query, data, compare=compare))
                cand.append(run_worker(candidate, query, data, compare=compare))
            output = _compare_output(
                baseline,
                candidate,
                query,
                data,
                {s.digest for s in base} - {""},
                {s.digest for s in cand} - {""},
            )
        except WorkerError as exc:
            nan = float("nan")
            alone = Sample(nan, nan, nan, nan, 0, "")
            if not base:
                # Polars runs out of memory in some queries. See what the candidate needs.
                with contextlib.suppress(WorkerError):
                    alone = run_worker(candidate, query, data, compare=False)
            yield Outcome(
                query=query.name,
                eager=query.eager,
                baseline_mb=nan,
                candidate_mb=alone.peak_mb,
                baseline_s=nan,
                candidate_s=alone.seconds,
                result_mb=nan,
                output="error",
                failures=[f"error: {exc}"],
            )
            continue
        yield judge(query, base, cand, output)


HEADER = (
    "| Query | Style | Baseline MB | Candidate MB | Saved | Most possible* "
    "| Baseline s | Candidate s | Output | Fails |\n"
    "|---|---|---|---|---|---|---|---|---|---|"
)
FOOTNOTE = (
    "\\* The saving if everything except the uncompressed result took no memory. "
    "Below 80%, the memory target needs a compressed result."
)


def row(o: Outcome) -> str:
    style = "eager" if o.eager else "lazy"
    return (
        f"| {o.query} | {style} | {o.baseline_mb:.0f} | {o.candidate_mb:.0f} "
        f"| {o.saved:.0%} | {o.ceiling:.0%} | {o.baseline_s:.2f} | {o.candidate_s:.2f} "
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
) -> bool:
    """Run the queries. With `resume`, leave out those that the report in `out` has already."""
    outcomes = []
    if resume and out and out.exists():
        outcomes = [Outcome(**o) for o in json.loads(out.read_text())["outcomes"]]
        done = {o.query for o in outcomes}
        queries = [q for q in queries if q.name not in done]
    _warm_page_cache(data)
    print(HEADER)
    for outcome in bench(baseline, candidate, queries, data, repeats):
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
