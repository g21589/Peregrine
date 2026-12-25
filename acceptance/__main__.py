from __future__ import annotations

import argparse
import sys
from pathlib import Path

from acceptance import bench, upstream
from acceptance.queries import QUERIES


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m acceptance")
    commands = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--baseline-python", default=sys.executable)
    common.add_argument("--candidate-python", default=sys.executable)
    common.add_argument("--candidate-module", default="peregrine")
    common.add_argument("--cache", type=Path, default=Path(".acceptance"))

    b = commands.add_parser("bench", parents=[common], help="memory, speed and output")
    b.add_argument("--rows", type=int, default=20_000_000)
    b.add_argument("--repeats", type=int, default=3)
    b.add_argument("--out", type=Path, help="write a JSON report here")
    b.add_argument("queries", nargs="*", metavar="QUERY", help="default: all")

    u = commands.add_parser("upstream", parents=[common], help="the tests of Polars itself")
    u.add_argument("--out", type=Path, default=Path(".acceptance/upstream"))
    u.add_argument("pytest_args", nargs="*", help="after `--`; default: tests/unit in parallel")

    args = parser.parse_args()
    baseline = bench.Target(args.baseline_python, "polars")
    candidate = bench.Target(args.candidate_python, args.candidate_module)
    cache = args.cache.resolve()
    if args.command == "bench":
        if unknown := set(args.queries) - set(QUERIES):
            parser.error(f"unknown queries: {', '.join(sorted(unknown))}")
    bench.check_targets(baseline, candidate)
    if args.command == "bench":
        ok = bench.run(baseline, candidate, args.queries, args.rows, args.repeats, cache, args.out)
    else:
        ok = upstream.run(baseline, candidate, cache, args.out, args.pytest_args)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
