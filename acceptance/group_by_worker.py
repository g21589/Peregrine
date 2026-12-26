"""Run the cases of `group_by_cases` in one package, and write down what they return."""

from __future__ import annotations

import importlib
import io
import os
import pickle
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from acceptance.group_by_cases import cases, make_data

# How the candidate holds the rows that are grouped. Each way takes another path through it.
MODES = {
    "memory": "small DataFrames, as they are",
    "large memory": "DataFrames treated as large ones",
    "parquet": "read_parquet",
    "ipc": "read_ipc",
    "csv": "read_csv",
    "compressed": "results that are kept compressed",
}
DEFER, COMPRESS = "PEREGRINE_DEFER_MIN_MB", "PEREGRINE_COMPRESS_MIN_MB"
# Many small parts, so that the results of threads have to be put together.
SMALL_PARTS = {
    "POLARS_IDEAL_MORSEL_SIZE": "150",
    "POLARS_PARTITIONED_GROUP_BY_MIN_BYTES": "0",
    # The streaming group-by, which Peregrine otherwise takes only for more rows.
    "POLARS_GROUP_BY_SAMPLE_ROWS": "0",
}


def load(pl: Any, directory: Path, mode: str) -> tuple[Any, Any]:
    os.environ[DEFER] = "inf"
    df, other = make_data(pl)
    if mode in ("memory", "large memory"):
        # The same chunks as in the file.
        df = pl.concat([df[i : i + 700] for i in range(0, df.height, 700)], rechunk=False)
    if mode == "memory":
        return df, other
    os.environ[DEFER] = "0"
    if mode == "large memory":
        return df, other
    path = directory / f"{mode}.{os.getpid()}"
    if mode == "ipc":
        df.drop("cat", "enum").write_ipc(path, record_batch_size=700)
        file = pl.read_ipc(path)
    elif mode == "csv":
        df.select(
            "k", "u", "s", "row", "flag", "weight", "at", "i64", "f64", "dense", "str"
        ).write_csv(path)
        file = pl.read_csv(path, try_parse_dates=True)
    else:
        df.write_parquet(path, row_group_size=700)
        file = pl.read_parquet(path)
    if mode == "compressed":
        os.environ[COMPRESS] = "0"
        file = file.with_columns(pl.col("row").cum_sum().alias("_")).drop("_").sort("row")
    if hasattr(file, "_deferred"):
        assert file._deferred is not None, f"{mode} is not deferred"
    return file, other


def plain(pl: Any, value: Any) -> Any:
    """Turn a result into something that the other process can read."""
    if isinstance(value, pl.DataFrame):
        buffer = io.BytesIO()
        value.rechunk().write_ipc(buffer)
        return "frame", str(value.schema), buffer.getvalue()
    if isinstance(value, pl.Series):
        return "series", plain(pl, value.to_frame())
    if isinstance(value, dict):
        return [plain(pl, item) for item in value.items()]
    if isinstance(value, (list, tuple, Iterator)):
        return [plain(pl, item) for item in value]
    if isinstance(value, (pl.Schema, pl.DataType, type)):
        return str(value)
    return value


def by_key(result: Any) -> Any:
    """Sort by the first columns. The keys can have any type, also one that has no order."""
    rows = result.rows()
    return result[sorted(range(len(rows)), key=lambda i: repr(rows[i]))]


def main() -> None:
    module, directory, mode, output = sys.argv[1:]
    pl = importlib.import_module(module)
    cs = importlib.import_module(f"{module}.selectors")
    df, other = load(pl, Path(directory), mode)
    names = {"pl": pl, "cs": cs, "other": other, "by_key": by_key}

    results = {}
    for name, code in cases().items():
        try:
            result = eval(code, {**names, "df": df})
            results[name] = plain(pl, result)
        except BaseException as error:  # Also panics.
            results[name] = "error", type(error).__name__, str(error)
    Path(output).write_bytes(pickle.dumps(results))


if __name__ == "__main__":
    main()
