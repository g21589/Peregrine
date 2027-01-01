from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from acceptance import bench, group_by, upstream
from acceptance.group_by_worker import MODES
from acceptance.operations import OPERATIONS
from acceptance.queries import QUERIES
from acceptance.tpch import TPCH_QUERIES


def _absolute(python: str) -> str:
    """The path in any working directory. Links stay links, as virtual environments need."""
    return os.path.abspath(shutil.which(python) or python)


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m acceptance")
    commands = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--baseline-python", default=sys.executable)
    common.add_argument("--candidate-python", default=sys.executable)
    common.add_argument("--candidate-module", default="pereg")
    common.add_argument("--cache", type=Path, default=Path(".acceptance"))

    b = commands.add_parser("bench", parents=[common], help="memory, speed and output")
    b.add_argument("--rows", type=int, default=20_000_000)
    b.add_argument("--repeats", type=int, default=3)
    b.add_argument("--out", type=Path, help="write a JSON report here")
    b.add_argument(
        "--resume", action="store_true", help="leave out the queries that are in the report"
    )
    b.add_argument(
        "--lazy", action="store_true", help="run the queries with LazyFrames too, if they can be"
    )
    b.add_argument(
        "--no-compare", action="store_true", help="only measure, and do not compare the results"
    )
    b.add_argument(
        "--operations", action="store_true", help="run every operation of the API on its own"
    )
    b.add_argument(
        "--tpch",
        type=Path,
        metavar="DIR",
        help="run the TPC-H queries instead, on the Parquet files in this directory",
    )
    b.add_argument("queries", nargs="*", metavar="QUERY", help="default: all")

    u = commands.add_parser("upstream", parents=[common], help="the tests of Polars itself")
    u.add_argument("--out", type=Path, default=Path(".acceptance/upstream"))
    u.add_argument("pytest_args", nargs="*", help="after `--`; default: tests/unit in parallel")

    g = commands.add_parser(
        "group-by", parents=[common], help="everything that can follow a group_by"
    )
    g.add_argument("modes", nargs="*", metavar="MODE", help=f"default: {', '.join(MODES)}")

    args = parser.parse_args()
    baseline = bench.Target(_absolute(args.baseline_python), "polars")
    candidate = bench.Target(_absolute(args.candidate_python), args.candidate_module)
    cache = args.cache.resolve()
    if args.command == "bench":
        known = TPCH_QUERIES if args.tpch else OPERATIONS if args.operations else QUERIES
        if unknown := set(args.queries) - set(known):
            parser.error(f"unknown queries: {', '.join(sorted(unknown))}")
        queries = [known[name] for name in args.queries or known]
    if args.command == "group-by" and (unknown := set(args.modes) - set(MODES)):
        parser.error(f"unknown modes: {', '.join(sorted(unknown))}")
    bench.check_targets(baseline, candidate)
    if args.command == "bench":
        if args.tpch:
            data = args.tpch.resolve()
        else:
            data = bench.ensure_data(baseline, args.rows, cache, operations=args.operations)
        ok = bench.run(
            baseline,
            candidate,
            queries,
            data,
            args.repeats,
            args.out,
            args.resume,
            args.lazy,
            not args.no_compare,
        )
    elif args.command == "group-by":
        ok = group_by.run(baseline, candidate, args.modes or list(MODES))
    else:
        ok = upstream.run(baseline, candidate, cache, args.out, args.pytest_args)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
