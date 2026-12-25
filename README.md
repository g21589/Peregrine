# Peregrine

A fork of [Polars](https://github.com/pola-rs/polars) that aims to use 80% less memory on
large data, at the same speed, with identical output and without external storage.
Existing Python Polars code should run on it unchanged.

The memory work has not started yet. So far, Peregrine is Polars 2.2.0 under a second name
that never writes temporary data to disk. [`acceptance/`](acceptance/README.md) defines what
it has to achieve.

## Using it

```python
import peregrine as pl

pl.read_parquet("data.parquet").group_by("key").agg(pl.col("value").sum())
```

`import polars as pl` works too and gives the same module, so existing code and libraries
that support Polars need no changes. For that, Peregrine installs its own `polars` package.
It cannot share an environment with Polars itself, so run `pip uninstall polars` first.

## Differences from Polars

- When memory runs low, Polars writes intermediate data to disk. Peregrine compresses it and
  keeps it in memory, and ignores `POLARS_OOC_SPILL_DIR` and `POLARS_OOC_DISK_BUDGET_MB`.
- There is no 64-bit runtime (`polars[rt64]`), so a frame holds at most 4.29 billion rows.
- The installed distribution is `peregrine-df`, so `importlib.metadata.version("polars")`
  fails. `polars.__version__` gives the Polars version that Peregrine is based on.
- The GPU engine and Polars Cloud are not available. Their packages depend on Polars itself.

## Building

Needs Rust and [maturin](https://www.maturin.rs). In a virtual environment:

```sh
maturin develop --release -m py-polars/runtime/polars-runtime-32/Cargo.toml
pip install --no-deps -e py-polars
```

## Merging a new Polars release

The branch `upstream` holds plain copies of Polars releases. Commit the tree of the new
release on top of it, then merge `upstream` into `main` with a merge commit. A squash would
lose the common ancestor that the next merge needs.
