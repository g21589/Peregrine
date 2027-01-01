<p align="center">
  <img src="docs/logo/icon.svg" width="160" height="160" alt="Icon: the head of a peregrine falcon, made of the columns of a table, with a cog as its eye.">
</p>

<h1 align="center">Peregrine</h1>

<p align="center">
  <b>The DataFrames of Polars, in a fraction of the memory</b>
</p>

<p align="center">
  <a href="https://pypi.org/project/pereg/"><img src="https://img.shields.io/pypi/v/pereg?color=257de0" alt="Version on PyPI"></a>
  <a href="https://pypi.org/project/pereg/"><img src="https://img.shields.io/pypi/pyversions/pereg?color=257de0" alt="Versions of Python"></a>
  <a href="https://github.com/g21589/Peregrine/actions/workflows/ci.yml"><img src="https://github.com/g21589/Peregrine/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-257de0" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#performance">Performance</a> ·
  <a href="#compatibility">Compatibility</a> ·
  <a href="#documentation">Documentation</a>
</p>

Peregrine is a DataFrame library for Python, for tables that are large compared with the memory of
your computer. It is a fork of [Polars](https://github.com/pola-rs/polars) with the same API and the
same results. Change one import, and a program that loads whole tables needs a fraction of the
memory, without being rewritten.

@@KEY@@

![@@ALT@@](docs/benchmarks/overview.svg)

## Installation

```sh
pip install pereg
```

| | Supported |
|---|---|
| Python | 3.10 to 3.15 |
| Linux | x86-64 and ARM64, with glibc 2.17 or later |
| Windows | x86-64 |
| Processor | On x86-64, one with AVX2, as nearly all since 2015 have |

The package needs no other package, not even Polars. There are no wheels for macOS, for Alpine Linux
or for Python without the GIL.

## Quick start

```python
import pereg as pl

sales = pl.read_parquet("sales.parquet")  # Opens the file. It is not loaded into memory.

totals = (
    sales.filter(pl.col("price") > 100)
    .group_by("customer")
    .agg(pl.col("price").sum().alias("total"))
    .sort("total", descending=True)
)
totals.write_parquet("totals.parquet")
```

This is ordinary Polars code. The [documentation of Polars](https://docs.pola.rs) applies to
Peregrine too, lazy queries with `pl.scan_parquet` included.

### Moving from Polars

Change the import, and leave the rest of the program as it is:

```diff
-import polars as pl
-from polars.testing import assert_frame_equal
+import pereg as pl
+from pereg.testing import assert_frame_equal
```

Both packages can be installed in one environment and used in one program, as they share no files,
types or settings. `pl.DataFrame(df)` turns a DataFrame of one into one of the other, without copying
the data.

To run a program, or a package that imports `polars` itself, without changing it, import this first:

```python
import pereg.as_polars  # Before anything imports Polars.

import polars as pl  # Peregrine, in this program only.
```

A pickled DataFrame of Polars can only be read with Polars. Save it as Parquet or Arrow instead.

## Performance

Polars offers two ways to work with a table. A `DataFrame` holds all of it in memory, and runs each
operation at once. A `LazyFrame` collects the operations first, and then reads only what they need,
but the program has to be written for that. Peregrine is compared with both. It runs the code for the
`DataFrame`, unchanged.

Each cell is the peak memory and the time of one operation on a Parquet file with 20 million rows,
with reading the file and going through the whole result:

<!-- headlines: start -->
<!-- headlines: end -->

@@BETWEEN@@

Whole queries with many joins gain most. These are the 22 queries of the TPC-H benchmark, with
12 million order lines, written in both ways:

<!-- tpch: start -->
<!-- tpch: end -->

@@AFTERTPCH@@

### What to expect

| Your program | With Peregrine |
|---|---|
@@EXPECT@@

[All results](docs/benchmarks.md) lists about 800 operations, 40 programs and the 22 queries one by
one, also those in which Polars is as good or better.

<sub>Polars 2.2.0 and Peregrine 0.0.7, each with its default settings, in which a `LazyFrame` runs on
the streaming engine. Linux, 4 cores of an Intel Xeon processor, 16 GB of RAM, January 2027. Memory is
the median of three runs, time the fastest. The queries are written for this comparison, so these are
no official TPC-H results. [How it was measured](docs/benchmarks.md#how-it-was-measured).</sub>

## How it works

- **Files stay where they are.** `read_parquet` opens a large file and returns a DataFrame at once.
  Each operation reads the columns and rows that it needs, a few at a time, when its result is used.
- **Operations run together.** A filter, a new column and an aggregation go through the file once, as
  in a lazy query. Values that are used again are kept.
- **What has to be kept is compressed.** Results, sorts, joins and groups hold their rows in a compact
  format in memory, in which any value can be read without the others. Nothing is written to disk.

![A table is cut into blocks of 98,304 rows, each column by itself. A block has 96 packs of 1,024 values, each with a header of 32 bytes and 6 or 7 bits per value. This makes 163 MB of 1,307 MB.](docs/compression/overview.svg)

Errors are still raised by the operation that causes them. A DataFrame keeps its contents when its
file is deleted or replaced. [How Peregrine saves memory](docs/how-it-works.md) explains all of this
in detail.

The defaults suit most programs. To decide yourself what is kept compressed, there is a setting for
the whole program and one for each file:

```python
pl.Config.set_memory_compression("always")  # Or "auto", the default, or "never".
df = pl.read_parquet("sales.parquet", memory_compression="never")
```

See [Configuration](docs/configuration.md) for all settings.

## Compatibility

This version has the API of Polars 2.2.0. It runs the tests of Polars before each release: of the
more than 35,000 that Polars passes, it passes all but six. Four of these look at the internal plan of a
query, one at the version number, and one imports a package that needs Polars.

These differences matter most in practice:

- **Order of rows.** Where Polars leaves the order open, it can differ. This goes for `group_by` and
  `join` without `maintain_order`, `join_where` on files, and rows that are equal in a `top_k`. Sort
  the result, or set `maintain_order`.
- **Sums of floats** can differ in the last digits, as they do between two runs of Polars.
- **Size.** A table can have up to 4.29 billion rows. There is no 64-bit runtime.
- **Not available:** the GPU engine and Polars Cloud.
- **`pl.__version__`** is that of Peregrine. `pl.__polars_version__` is that of Polars.

[Differences from Polars](docs/differences.md) lists all of them, also some cases in which Polars
returns a wrong result and Peregrine does not.

## Documentation

| | |
|---|---|
| [Polars user guide](https://docs.pola.rs) and [API reference](https://docs.pola.rs/api/python/stable/reference/index.html) | How to use the API, which is the same |
| [Benchmarks](docs/benchmarks.md) | All results, and how they were measured |
| [How Peregrine saves memory](docs/how-it-works.md) | What happens when you read, filter, sort, join and group |
| [Configuration](docs/configuration.md) | Settings for memory and compression |
| [Differences from Polars](docs/differences.md) | Everything that does not behave the same |
| [Development](docs/development.md) | Building, testing and releasing Peregrine |
| [Releases](https://github.com/g21589/Peregrine/releases) | What changed in each version |

## Support

Peregrine is in beta. Its version numbers are its own, and start at 0.0.1. If a result, an error or the
speed is not what you expect, [open an issue](https://github.com/g21589/Peregrine/issues) with a short
program that shows it. Please do so here and not in the repository of Polars, whose makers do not
support this package.

## License

[MIT](LICENSE), like Polars, whose makers wrote most of the code. Peregrine is an independent project,
not affiliated with or endorsed by them.
