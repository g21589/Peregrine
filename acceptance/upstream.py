"""Run the unit tests of the pinned Polars release against the baseline and a candidate.

The baseline run shows which tests can pass in this environment. The candidate must
pass every one of them. The tests import `polars`, which Peregrine installs under that name.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from acceptance import POLARS_VERSION
from acceptance.bench import Target

REPOSITORY = "https://github.com/pola-rs/polars"

# Tests that cannot pass on Peregrine, with the reason.
KNOWN_DIFFERENCES = {
    "tests.unit.meta.test_init::test_version": (
        "looks up the distribution `polars`, which Peregrine installs as `peregrine-df`"
    ),
    # The same queries are in Peregrine's copy of this test, which compares their results.
    **{
        "tests.unit.streaming.test_streaming_sort"
        f"::test_sort_fused_projection_temporary_key[{mode}-keys1]": (
            "expects a temporary key column in the plan, but Peregrine sorts by several columns"
        )
        for mode in ("in_memory", "partitioned")
    },
}


def fetch_tests(cache: Path) -> Path:
    """Check out `py-polars` of the pinned release, without its sources."""
    checkout = cache / f"py-polars-{POLARS_VERSION}"
    if checkout.exists():
        return checkout
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        clone = Path(tmp) / "polars"
        tag = f"py-{POLARS_VERSION}"
        flags = ["--quiet", "--depth", "1", "--filter=blob:none", "--sparse"]
        git = ["git", "-c", "advice.detachedHead=false"]
        subprocess.run([*git, "clone", *flags, "--branch", tag, REPOSITORY, clone], check=True)
        subprocess.run([*git, "-C", clone, "sparse-checkout", "set", "py-polars"], check=True)
        # `src` would shadow the installed package that the tests should exercise.
        shutil.rmtree(clone / "py-polars" / "src")
        (clone / "py-polars").rename(checkout)
    return checkout


def read_report(xml: Path) -> dict[str, str]:
    """Map each test to `passed`, `failed` or `skipped`."""
    results: dict[str, str] = {}
    for case in ET.parse(xml).iter("testcase"):
        name = f"{case.get('classname')}::{case.get('name')}"
        tags = {child.tag for child in case}
        if tags & {"failure", "error"}:
            result = "failed"
        elif "skipped" in tags:
            result = "skipped"
        else:
            result = "passed"
        # A test that also errors in teardown is reported twice. Keep the failure.
        if results.get(name) != "failed":
            results[name] = result
    return results


def run_tests(target: Target, checkout: Path, xml: Path, args: list[str]) -> dict[str, str]:
    xml.unlink(missing_ok=True)
    log = xml.with_suffix(".log")
    # Test ids in `args` are relative to the checkout, like pytest's own.
    cmd = [target.python, "-m", "pytest", "-p", "no:cacheprovider"]
    cmd += ["-q", f"--junitxml={xml}", *args]
    with log.open("w") as file:
        subprocess.run(cmd, cwd=checkout, stdout=file, stderr=subprocess.STDOUT)
    if not xml.exists():
        raise RuntimeError(f"pytest did not finish, see {log}")
    return read_report(xml)


def regressions(baseline: dict[str, str], candidate: dict[str, str]) -> list[str]:
    """Tests that pass on the baseline and do anything else on the candidate."""
    return sorted(
        name
        for name, result in baseline.items()
        if result == "passed" and candidate.get(name) != "passed"
    )


def _count(results: dict[str, str]) -> str:
    values = list(results.values())
    return ", ".join(f"{values.count(k)} {k}" for k in ("passed", "failed", "skipped"))


def run(baseline: Target, candidate: Target, cache: Path, out: Path, args: list[str]) -> bool:
    checkout = fetch_tests(cache)
    out.mkdir(parents=True, exist_ok=True)
    args = args or ["tests/unit", "-n", str(os.cpu_count() or 1)]
    expected = run_tests(baseline, checkout, out.resolve() / "baseline.xml", args)
    print(f"Baseline:  {_count(expected)}", flush=True)
    actual = run_tests(candidate, checkout, out.resolve() / "candidate.xml", args)
    print(f"Candidate: {_count(actual)}")
    broken = regressions(expected, actual)
    known = [name for name in broken if name in KNOWN_DIFFERENCES]
    for name in broken:
        if name in known:
            print(f"KNOWN {name}: {KNOWN_DIFFERENCES[name]}")
        else:
            print(f"REGRESSION {name}")
    print(f"{len(broken) - len(known)} regressions, {len(known)} known differences")
    return broken == known and "passed" in expected.values()
