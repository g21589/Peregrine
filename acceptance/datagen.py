"""Generate the synthetic benchmark tables. Run with the baseline interpreter."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

SEED = 20261225


def fact(rows: int) -> pl.DataFrame:
    rng = np.random.default_rng(SEED)
    row = pl.int_range(rows, eager=True)
    high = pl.Series(rng.integers(0, max(rows // 4, 1), rows, dtype=np.int64))
    price = pl.Series(rng.lognormal(3.0, 1.0, rows).round(2))
    missing = pl.Series(rng.random(rows) < 0.05)
    df = pl.DataFrame(
        {
            "id": row,
            "key_low": pl.Series(rng.integers(0, 500, rows, dtype=np.int32)),
            "key_high": high,
            "price": price,
            "qty": pl.Series(rng.integers(1, 100, rows, dtype=np.int32)),
            "category": pl.Series(rng.integers(0, 200, rows, dtype=np.int32)),
            "user": high,
            # Ordered in time, as event logs usually are.
            "ts": pl.Series(np.sort(rng.integers(0, 365 * 86_400, rows, dtype=np.int64))),
        }
    )
    return df.with_columns(
        price=pl.when(~missing).then("price"),
        category="category_" + pl.col("category").cast(pl.String),
        user="user_" + pl.col("user").cast(pl.String).str.zfill(12),
        ts=(pl.col("ts") * 1_000_000 + 1_735_689_600_000_000).cast(pl.Datetime("us")),
    )


def dim(rows: int) -> pl.DataFrame:
    """One row for about 80% of the values of `key_high`, in shuffled order."""
    rng = np.random.default_rng(SEED + 1)
    keys = max(rows // 4, 1)
    key = rng.permutation(keys)[: max(keys * 4 // 5, 1)].astype(np.int64)
    return pl.DataFrame(
        {
            "key_high": key,
            "segment": pl.Series(rng.integers(0, 20, len(key), dtype=np.int32)),
            "weight": rng.random(len(key)),
        }
    )


def main(rows: int, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, table in {"fact": fact(rows), "dim": dim(rows)}.items():
        tmp = out / f"{name}.tmp"
        table.write_parquet(tmp)
        tmp.replace(out / f"{name}.parquet")


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]))
