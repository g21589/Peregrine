"""Run the unit tests of the pinned Polars release against the baseline and a candidate.

The baseline run shows which tests can pass in this environment. The candidate must
pass every one of them, in a copy that imports `pereg` instead of `polars`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from acceptance import POLARS_VERSION
from acceptance.bench import ROOT, Target
from acceptance.rename import rename, rename_files

REPOSITORY = "https://github.com/pola-rs/polars"

# Tests that cannot pass on Peregrine, with the reason.
KNOWN_DIFFERENCES = {
    "tests.unit.io.database.test_scan_planning::test_sqlglot_older_than_the_minimum_is_refused": (
        "imports `polars_database` alone, which needs Polars or `pereg.as_polars`"
    ),
    "tests.unit.meta.test_init::test_version": "Peregrine has a version of its own",
    # The same queries are in Peregrine's copy of this test, which compares their results.
    **{
        "tests.unit.streaming.test_streaming_sort"
        f"::test_sort_fused_projection_temporary_key[{mode}-keys1]": (
            "expects a temporary key column in the plan, but Peregrine sorts by several columns"
        )
        for mode in ("in_memory", "partitioned")
    },
    **{
        "tests.unit.streaming.test_streaming"
        f"::test_streaming_int_range_over_length[{length}-Int32]": (
            "expects a function on whole columns in the plan, but Peregrine makes the range in parts"
        )
        for length in ("len", "count")
    },
    # Peregrine's copies of these tests compare the results.
    **{
        f"{test}{number}]": "expects an error, but Peregrine supports this on a LazyFrame"
        for test in (
            "tests.unit.lazyframe.test_lazyframe::test_lazy_comparison_operators[comparators",
            "tests.unit.operations.test_slice::test_slice_lazy_frame_raises_proper[input_slice",
        )
        for number in range(6)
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


def renamed_tests(checkout: Path) -> Path:
    """Copy the tests for Peregrine, which has another module name."""
    renamed = checkout.with_name(f"{checkout.name}-pereg")
    if renamed.exists():
        shutil.rmtree(renamed)  # The rules may have changed since.
    caches = shutil.ignore_patterns("__pycache__")
    shutil.copytree(checkout, renamed, symlinks=True, ignore=caches)
    rename_files(renamed / "tests")
    return renamed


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
    env = dict(os.environ)
    if target.module != "polars":
        cmd += ["-p", "acceptance.pereg_plugin"]
        env["PYTHONPATH"] = str(ROOT)
    with log.open("w") as file:
        subprocess.run(cmd, cwd=checkout, env=env, stdout=file, stderr=subprocess.STDOUT)
    results = read_report(xml) if xml.exists() else {}
    if not results:
        raise RuntimeError(f"pytest did not run any tests, see {log}")
    return results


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
    # Some ids have a parameter with a module name.
    expected = {rename(name, Path("test.py")): result for name, result in expected.items()}
    print(f"Baseline:  {_count(expected)}", flush=True)
    if candidate.module != "polars":
        checkout = renamed_tests(checkout)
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
