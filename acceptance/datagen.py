"""Generate the synthetic benchmark tables. Run with the baseline interpreter."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
import polars as pl

SEED = 20261225

# The number of files that `fact` is also split into.
PARTS = 8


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


def types(fact: pl.DataFrame) -> pl.DataFrame:
    """The data types that `fact` does not have, in as many rows."""
    rng = np.random.default_rng(SEED + 2)
    number = pl.Series(rng.integers(0, 10**12, fact.height))
    return fact.select(
        "id",
        "ts",
        day=pl.col("ts").dt.date(),
        clock=pl.col("ts").dt.time(),
        zoned=pl.col("ts").dt.replace_time_zone("UTC").dt.convert_time_zone("Europe/Berlin"),
        wait=number.cast(pl.Duration("us")),
        flag=pl.col("qty") < 30,
        amount=pl.col("price").cast(pl.Decimal(18, 2)),
        raw=number.cast(pl.String).str.zfill(16).str.decode("hex"),
        grade=pl.format("grade {}", pl.col("key_low") % 50).cast(pl.Categorical),
        size=pl.format("size {}", pl.col("key_low") % 3).cast(
            pl.Enum(["size 0", "size 1", "size 2"])
        ),
    )


def text(rows: int) -> pl.DataFrame:
    """Text of different kinds."""
    rng = np.random.default_rng(SEED + 3)
    fruit = ["apple", "cherry", "fig", "grape", "kiwi", "lemon", "mango", "olive", "peach", "plum"]
    syllables = [a + b + c for a in "abc" for b in "aeiou" for c in "bct"]
    vocabulary = pl.Series(fruit + syllables)
    words = [vocabulary.gather(rng.integers(0, len(vocabulary), rows)) for _ in range(5)]
    number = pl.Series(rng.integers(0, 10**7, rows))
    stamp = pl.from_epoch(pl.Series(rng.integers(1_735_689_600, 1_767_225_600, rows)))
    return pl.select(
        words=pl.concat_str(words, separator=" "),
        code=pl.concat_str(words[0].str.to_uppercase(), number % 1000, separator="-"),
        number=number.cast(pl.String),
        amount=(number / 100).cast(pl.Decimal(18, 2)).cast(pl.String),
        day=stamp.dt.strftime("%Y-%m-%d"),
        stamp=stamp.dt.strftime("%Y-%m-%d %H:%M:%S"),
        clock=stamp.dt.strftime("%H:%M:%S"),
        json=pl.struct(a=number, b=words[1]).struct.json_encode(),
        hex=number.cast(pl.String).str.zfill(8),
        point=pl.Series(rng.integers(0x4E00, 0x9FFF, rows, dtype=np.uint32)),
    )


def nested(rows: int) -> pl.DataFrame:
    """Lists, arrays and structs."""
    rng = np.random.default_rng(SEED + 4)
    row = pl.Series(np.arange(rows, dtype=np.uint32))

    def lists(values: pl.Series, lengths: np.ndarray) -> pl.Series:
        flat = pl.DataFrame({"row": row.gather(np.repeat(np.arange(rows), lengths)), "v": values})
        return flat.group_by("row", maintain_order=True).agg("v")["v"]

    lengths = rng.integers(1, 7, rows)
    items = int(lengths.sum())
    numbers = pl.Series(rng.integers(0, 100, items))
    names = "name " + pl.Series(rng.integers(0, 1000, 2 * rows)).cast(pl.String)
    vector = rng.integers(0, 1000, (rows, 4)) / 10
    pairs = pl.DataFrame({"key": ["a", "b"] * rows, "value": rng.integers(0, 100, 2 * rows)})
    return pl.DataFrame(
        {
            "id": row.cast(pl.Int64),
            "numbers": lists(numbers, lengths),
            "flags": lists(numbers < 80, lengths),
            "names": lists(names, np.full(rows, 2)),
            "pairs": lists(pairs.to_struct(), np.full(rows, 2)),
            "vector": pl.Series(vector),
            "bits": pl.Series(vector[:, :3] < 80),
            "letters": names.str.slice(5).reshape((-1, 2)),
            "point": pl.select(
                pl.struct(x=vector[:, 0], y=row.cast(pl.Int64), label=names.gather_every(2))
            ).to_series(),
        }
    )


def write(table: pl.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    if path.suffix == ".csv":
        table.write_csv(tmp)
    elif path.suffix == ".arrow":
        table.write_ipc(tmp, compression="lz4")
    elif path.suffix == ".arrows":
        table.write_ipc_stream(tmp, compression="lz4")
    elif path.suffix == ".ndjson":
        table.write_ndjson(tmp)
    elif path.suffix == ".json":
        table.write_json(tmp)
    elif path.suffix == ".avro":
        table.write_avro(tmp)
    elif path.suffix == ".sqlite":
        tmp.unlink(missing_ok=True)
        with sqlite3.connect(tmp) as connection:
            connection.execute(f"CREATE TABLE {path.stem} ({', '.join(table.columns)})")
            marks = ", ".join("?" * table.width)
            table = table.with_columns(pl.col(pl.Datetime).dt.to_string())
            connection.executemany(f"INSERT INTO {path.stem} VALUES ({marks})", table.iter_rows())
        connection.close()
    else:
        table.write_parquet(tmp)
    tmp.replace(path)


def operations(rows: int, out: Path) -> None:
    """The files that only the comparison of single operations needs, next to those of `main`."""
    write(nested(rows // 2), out / "nested.parquet")
    write(text(rows // 2), out / "text.parquet")
    table = pl.read_parquet(out / "fact.parquet")
    write(types(table), out / "types.parquet")
    write(table, out / "fact.arrows")
    # These formats take more space, or more time.
    write(table.head(rows // 4), out / "fact.ndjson")
    write(table.head(rows // 4), out / "fact.avro")
    write(table.head(rows // 10), out / "fact.json")
    write(table.head(rows // 10), out / "fact.sqlite")


def main(rows: int, out: Path) -> None:
    parts = out / "fact_parts"
    parts.mkdir(parents=True, exist_ok=True)
    write(dim(rows), out / "dim.parquet")
    table = fact(rows)
    write(table, out / "fact.parquet")
    for i, part in enumerate(table.iter_slices(max(-(-rows // PARTS), 1))):
        write(part, parts / f"{i}.parquet")
    # Text takes twice the space.
    write(table.head(rows // 2), out / "fact.csv")
    write(table, out / "fact.arrow")


if __name__ == "__main__":
    make = operations if "operations" in sys.argv[3:] else main
    make(int(sys.argv[1]), Path(sys.argv[2]))
