"""Compare delays until mimalloc returns unused memory, on one machine."""

import os
import sys
from pathlib import Path

from acceptance.bench import Target, _warm_page_cache, ensure_data, run_worker
from acceptance.queries import QUERIES

base = Target("baseline/Scripts/python.exe", "polars")
cand = Target("candidate/Scripts/python.exe", "peregrine")
data = ensure_data(base, 20_000_000, Path(".acceptance"))
_warm_page_cache(data)
delays = sys.argv[1:]
queries = [q for q in QUERIES.values() if q.eager]
total = {}
print("query", *delays, "polars", sep=" | ")
for q in queries:
    row = []
    for delay in [*delays, "polars"]:
        os.environ.pop("MIMALLOC_PURGE_DELAY", None)
        target = base if delay == "polars" else cand
        if target is cand:
            os.environ["MIMALLOC_PURGE_DELAY"] = delay
        runs = [run_worker(target, q, data) for _ in range(2)]
        s, mb = min(r.seconds for r in runs), max(r.peak_mb for r in runs)
        t = total.setdefault(delay, [0, 0])
        t[0] += s
        t[1] += mb
        row.append(f"{s:.2f}s {mb:.0f}")
    print(q.name, *row, sep=" | ", flush=True)
print("total", *(f"{s:.1f}s {mb:.0f}" for s, mb in total.values()), sep=" | ")
