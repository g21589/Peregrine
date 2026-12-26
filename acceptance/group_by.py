"""Compare everything that can follow a `group_by` with Polars, and with exact statistics."""

from __future__ import annotations

import datetime as dt
import io
import math
import os
import pickle
import re
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl
from acceptance.exact_statistics import statistics, to_number
from acceptance.group_by_cases import FLOATS, NUMBERS, STATISTICS, make_data
from acceptance.group_by_worker import MODES, SMALL_PARTS

if TYPE_CHECKING:
    from acceptance.bench import Target

# Sums of floats round differently if the values are added in another order. What is relevant is the
# error relative to the result.
TOLERANCE = {pl.Float16: 1e-2, pl.Float32: 1e-3}
DEFAULT_TOLERANCE = 1e-9
# What is left of a statistic that is zero without rounding errors, such as the skew of two values.
ALMOST_ZERO = 1e-11
# Means of dates and times are rounded sums of large numbers.
TIME_TOLERANCE = dt.timedelta(microseconds=2)


@dataclass
class Outcome:
    kind: str
    """`identical`, `rounding`, or what is different."""
    detail: str = ""
    error: float = 0.0


def run_cases(target: Target, mode: str, directory: Path, *, small_parts: bool) -> dict[str, Any]:
    output = directory / f"{Path(target.python).parent.parent.name}-{mode}-{small_parts}.pickle"
    command = [target.python, "-W", "ignore", "-m", "acceptance.group_by_worker"]
    env = {**os.environ, **(SMALL_PARTS if small_parts else {})}
    subprocess.run(
        [*command, target.module, str(directory), mode, str(output)],
        env=env,
        check=True,
        stderr=subprocess.DEVNULL,
    )
    return pickle.loads(output.read_bytes())


def compare(actual: Any, expected: Any) -> Outcome:
    if actual == expected:
        return Outcome("identical")
    if _is_error(actual) or _is_error(expected):
        if _is_error(actual) and _is_error(expected):
            # Any of the groups that have more than one item can be the first to raise this.
            if "aggregation 'item'" in expected[2] and _digits(actual) == _digits(expected):
                return Outcome("identical")
            return Outcome("other error", f"{actual[1:]} instead of {expected[1:]}")
        return Outcome("error", str((actual if _is_error(actual) else expected)[1:]))
    if isinstance(expected, tuple) and expected[0] == "series":
        return compare(actual[1], expected[1])
    if isinstance(expected, tuple) and expected[0] == "frame":
        return _compare_frames(actual, expected)
    if isinstance(expected, list) and isinstance(actual, list) and len(actual) == len(expected):
        outcomes = [compare(a, e) for a, e in zip(actual, expected, strict=True)]
        order = ("identical", "rounding")
        return max(
            outcomes,
            key=lambda o: (order.index(o.kind) if o.kind in order else len(order), o.error),
        )
    return _compare_values(actual, expected)


def _digits(error: Any) -> tuple[str, ...]:
    return tuple(re.sub(r"\d+\+?", "N", part) for part in error)


def _is_error(value: Any) -> bool:
    return isinstance(value, tuple) and value[0] == "error"


def _compare_frames(actual: Any, expected: Any) -> Outcome:
    if actual[1] != expected[1]:
        return Outcome("schema", f"{actual[1]} instead of {expected[1]}")
    a, e = (pl.read_ipc(io.BytesIO(frame[2])) for frame in (actual, expected))
    if a.shape != e.shape:
        return Outcome("shape", f"{a.shape} instead of {e.shape}")
    worst = Outcome("identical")
    for name, dtype in e.schema.items():
        while isinstance(dtype, (pl.List, pl.Array)):
            dtype = dtype.inner
        tolerance = TOLERANCE.get(dtype, DEFAULT_TOLERANCE)
        outcome = _compare_values(a[name].to_list(), e[name].to_list(), tolerance)
        if outcome.kind not in ("identical", "rounding"):
            return Outcome(outcome.kind, f"{name}: {outcome.detail}")
        if outcome.kind == "rounding" and outcome.error >= worst.error:
            worst = Outcome("rounding", f"{name}: {outcome.detail}", outcome.error)
    return worst


def _compare_values(actual: Any, expected: Any, tolerance: float = DEFAULT_TOLERANCE) -> Outcome:
    """Compare Python values, and find the largest relative difference of floats."""
    worst, detail = 0.0, ""
    pairs = [(actual, expected)]
    while pairs:
        a, e = pairs.pop()
        if isinstance(e, float) and isinstance(a, float):
            if a == e or (math.isnan(a) and math.isnan(e)):
                if math.copysign(1, a) != math.copysign(1, e) and not math.isnan(a):
                    detail = detail or f"{a} instead of {e}"
                continue
            error = abs(a - e) / max(abs(a), abs(e))
            if not (error <= tolerance or abs(a - e) <= ALMOST_ZERO):
                return Outcome("value", f"{a!r} instead of {e!r}", error)
            detail = detail or f"{a!r} instead of {e!r}"
            if worst < error <= tolerance:
                worst, detail = error, f"{a!r} instead of {e!r}"
        elif isinstance(e, dt.datetime) and isinstance(a, dt.datetime):
            if abs(a - e) > TIME_TOLERANCE:
                return Outcome("value", f"{a} instead of {e}")
            detail = detail or (f"{a} instead of {e}" if a != e else "")
        elif type(a) is not type(e):
            return Outcome("value", f"{a!r} instead of {e!r}"[:300])
        elif isinstance(e, (list, tuple)):
            if len(a) != len(e):
                return Outcome("value", f"{a!r} instead of {e!r}"[:300])
            pairs += zip(a, e, strict=True)
        elif isinstance(e, dict):
            pairs.append((list(a.items()), list(e.items())))
        elif a != e:
            return Outcome("value", f"{a!r} instead of {e!r}"[:300])
    return Outcome("rounding" if detail else "identical", detail, worst)


class ExactStatistics:
    """Checks the results of the cases in `STATISTICS` with `exact_statistics`."""

    def __init__(self) -> None:
        df, _ = make_data(pl)
        columns = (*NUMBERS, "special", "big", "dec", "bool")
        self.cases = {
            f"{code} [{column}]": (name, column)
            for name, code in STATISTICS.items()
            for column in columns
        }
        self.expected = {}
        for key in ("k", "u"):
            groups = df.group_by(key, maintain_order=True).agg(*columns, "weight")
            for group in groups.iter_rows(named=True):
                for column in columns:
                    values = [to_number(x) for x in group[column]]
                    exact = statistics(values, group["weight"])
                    self.expected[key, group[key], column] = exact

    def wrong(self, case: str, result: Any, reference: Any = None) -> tuple[int, list[str]]:
        """The number of values that were checked, and those that are wrong.

        Values that overflow cannot be checked, but have to do so in the reference too.
        """
        name, column = self.cases[case]
        checked, wrong = 0, []
        if _is_error(result):
            return checked, wrong
        if reference is None or _is_error(reference):
            reference = result
        for frame, reference_frame in zip(result, reference, strict=True):
            rows = pl.read_ipc(io.BytesIO(frame[2]))
            references = dict(pl.read_ipc(io.BytesIO(reference_frame[2])).iter_rows())
            for group, actual in rows.iter_rows():
                exact = self.expected[rows.columns[0], group, column].get(name)
                if exact is None:
                    continue
                if _overflows(name, column, actual, exact.value):
                    polars = references[group]
                    if polars is None or math.isfinite(actual) != math.isfinite(polars):
                        wrong.append(f"{actual!r} instead of {polars!r} for {group!r}")
                    continue
                checked += 1
                if not exact.matches(to_number(actual), EPSILONS.get(column, 2.0**-52)):
                    wrong.append(f"{actual!r} instead of {exact.value!r} for {group!r}")
        return checked, wrong


EPSILONS = {"f16": 2.0**-10, "f32": 2.0**-23}


def _overflows(name: str, column: str, actual: Any, exact: Any) -> bool:
    """Whether the exact result does not fit the type of the result."""
    if name == "mode":
        return False
    if column in EPSILONS:
        smallest = {"f16": 1e-4, "f32": 1e-37}[column]
        is_tiny = isinstance(exact, Fraction) and exact != 0 and abs(exact) < smallest
        return is_tiny or (actual is not None and not math.isfinite(actual))
    return (
        name == "product"
        and column not in FLOATS
        and (column == "dec" or (exact is not None and abs(exact) >= 2**63))
    )


def report(
    results: dict[str, Any], reference: dict[str, Any], exact: ExactStatistics, title: str
) -> bool:
    """Compare the results of all cases, and print what is different."""
    outcomes = {name: compare(result, reference[name]) for name, result in results.items()}
    checked, wrong = 0, {}
    for name in exact.cases:
        if name not in results:
            continue
        n, wrong_values = exact.wrong(name, results[name], reference[name])
        checked += n
        if wrong_values and outcomes[name].kind != "identical":
            wrong[name] = wrong_values
        elif outcomes[name].kind == "value":
            # Both results are as exact as the data allows, or both overflow.
            outcomes[name] = Outcome("ill-conditioned", outcomes[name].detail)

    counts = Counter(outcome.kind for outcome in outcomes.values())
    print(f"\n{title}")
    print(f"  {len(outcomes):,} cases: {dict(counts.most_common())}")
    rounding = [outcome.error for outcome in outcomes.values() if outcome.kind == "rounding"]
    print(f"  largest difference from rounding: {max(rounding, default=0.0):.1e}")
    print(f"  {checked:,} statistics are the same as exact ones, apart from {len(wrong)} cases")
    for name, wrong_values in wrong.items():
        print(f"  wrong: {name}\n    " + "; ".join(wrong_values[:3]))
    different = {
        name: outcome
        for name, outcome in outcomes.items()
        if outcome.kind not in ("identical", "rounding", "ill-conditioned")
    }
    for name, outcome in different.items():
        print(f"  {outcome.kind}: {name}\n    {outcome.detail}")
    return not wrong and not different


def run(baseline: Target, candidate: Target, modes: list[str]) -> bool:
    exact = ExactStatistics()
    ok = True
    with tempfile.TemporaryDirectory() as temporary, ThreadPoolExecutor(3) as pool:
        directory = Path(temporary)
        expected = {
            source: pool.submit(run_cases, baseline, source, directory, small_parts=False)
            for source in {source_of(mode) for mode in modes}
        }
        actual = {
            (mode, small): pool.submit(run_cases, candidate, mode, directory, small_parts=small)
            for mode in modes
            for small in (False, True)
        }
        for (mode, small), results in actual.items():
            reference = expected[source_of(mode)].result()
            title = f"{MODES[mode]}, {'in small parts' if small else 'as usual'}"
            ok &= report(results.result(), reference, exact, title)
    return ok


def source_of(mode: str) -> str:
    """The mode in which Polars has the same data. Files of some types do not hold all columns."""
    return mode if mode in ("ipc", "csv") else "memory"
