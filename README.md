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

- **Less memory.** Common operations on large files take 97% less memory than with a `DataFrame` of
  Polars, and 75% less than with a `LazyFrame`, in the median of about 800.
- **Fast.** They run 3.9 times as fast as with the `DataFrame`, and a little faster than with the
  `LazyFrame`.
- **No rewriting.** `read_parquet`, `filter`, `group_by`, `df["price"]`: the code stays as it is.
- **No temporary files.** What has to be kept is compressed in memory, and never written to disk.
- **No dependencies.** It is installed next to Polars, does not need it and does not change it.

![Bars of the peak memory and the time of five operations with a Polars DataFrame, a Polars LazyFrame and Peregrine. Peregrine takes the least memory in all of them. The table under Performance has the numbers.](docs/benchmarks/overview.svg)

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

In Peregrine, a `LazyFrame` also has all methods and operators of a `DataFrame` (from version 0.0.8 on),
so a lazy query does not have to end where Polars has no lazy form of an operation:

```python
sales = pl.scan_parquet("sales.parquet")
per_month = sales.pivot("month", index="customer", values="price", aggregate_function="sum")
per_month.sample(1000).collect()  # Nothing runs before this.
```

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

Each cell is the peak memory and the time of one operation on a Parquet file with 20 million rows
(10 million in the CSV file and the table of texts), with reading the file and going through the whole
result:

<!-- headlines: start -->

| | Polars `DataFrame` | Polars `LazyFrame` | Peregrine |
|---|--:|--:|--:|
| Read a Parquet file | 1,892 MB · 1.14 s | 1,888 MB · 1.20 s | **111 MB · 0.89 s** |
| Read a CSV file | 1,749 MB · 1.39 s | 1,737 MB · 1.42 s | **225 MB · 1.46 s** |
| Filter rows | 2,122 MB · 0.90 s | 367 MB · 0.65 s | **48 MB · 0.60 s** |
| Add a column | 2,042 MB · 1.27 s | 2,034 MB · 1.23 s | **163 MB · 0.97 s** |
| Group by, 500 groups | 3,361 MB · 0.75 s | 63 MB · 0.18 s | **36 MB · 0.17 s** |
| Group by, 5 million text keys | 4,390 MB · 3.25 s | 1,557 MB · 1.84 s | **220 MB · 1.35 s** |
| Median of each group | 3,360 MB · 1.14 s | 680 MB · 0.45 s | **95 MB · 0.28 s** |
| Join with 4 million rows | 3,552 MB · 3.09 s | 1,985 MB · 1.96 s | **231 MB · 1.52 s** |
| Sort | 4,632 MB · 4.13 s | 3,386 MB · 3.31 s | **431 MB · 3.18 s** |
| Remove duplicates | 4,350 MB · 3.83 s | 1,125 MB · 7.43 s | **195 MB · 2.13 s** |
| Window function | 2,152 MB · 1.07 s | 487 MB · 0.30 s | **86 MB · 0.32 s** |
| Moving average | 2,164 MB · 1.06 s | 189 MB · 0.23 s | **44 MB · 0.19 s** |
| Search text with a regular expression | 2,184 MB · 0.92 s | 119 MB · 0.27 s | **50 MB · 0.24 s** |
| Write a Parquet file | 1,900 MB · 2.97 s | 255 MB · 2.73 s | **71 MB · 2.64 s** |
| Convert to pandas | 4,641 MB · 1.33 s | – | **1,977 MB · 1.35 s** |

<!-- headlines: end -->

In the median of all 797 operations that were measured, Peregrine takes 97% less memory than a
`DataFrame` of Polars and is 3.9 times as fast. One of them took noticeably longer, which means more
than 10% and 50 ms: reading an IPC stream, 3.1 s instead of 2.7 s.

A `LazyFrame` can do 685 of them. Compared with that, Peregrine takes 75% less memory in the median
and about the same time: 159 are noticeably faster, 21 are slower, and 3 need more memory. It saves
most if the result is large, or if rows have to be kept, as in a sort or a join. If the result is a few
numbers, a `LazyFrame` needs little memory too.

### Whole queries

A `LazyFrame` is at its best when Polars can plan a whole query. These are the 22 queries of the TPC-H
benchmark, with 12 million order lines. Both packages run them written for a `DataFrame`, and written
for a `LazyFrame`:

<!-- tpch: start -->

| TPC-H | Polars `DataFrame` | Polars `LazyFrame` | Peregrine `DataFrame` | Peregrine `LazyFrame` |
|---|--:|--:|--:|--:|
| Queries that finish | 20 of 22 | 22 of 22 | 22 of 22 | 22 of 22 |
| Largest peak memory | 13,280 MB | 476 MB | 399 MB | 237 MB |
| Median peak memory | 4,043 MB | 85 MB | 73 MB | 60 MB |
| Time of the 20 that finish everywhere | 33.6 s | 3.7 s | 5.0 s | 3.9 s |

<!-- tpch: end -->

With the code for a `DataFrame`, Peregrine needs 98% less memory than Polars in the median, a seventh of
the time, and finishes all queries. **A query that joins many tables is still faster with a
`LazyFrame`**, in both packages, above all if it uses a table twice, as the whole query is known before
it runs. With the same lazy code, Peregrine takes about as long as Polars, and a quarter less memory.

### What to expect

| Your program | With Peregrine |
|---|---|
| Reads files and works with a `DataFrame` | 95% less memory and 2.5 times as fast, in the median of 36 programs |
| Runs lazy queries on files | About the same speed and half the memory, in the median of 53 queries with the same code |
| Makes its data itself, or gets it from NumPy or pandas | About half the memory, as this data is held as it is |
| Turns whole tables into pandas, Arrow or Python objects | 30% to 70% less memory, as the result itself has to be in memory |
| Works with tables of less than 64 MB | Little or no difference, as such files are read at once |

[All results](docs/benchmarks.md) lists about 800 operations, 40 programs and the 22 queries one by
one, also those in which Polars is as good or better.

<sub>Polars 2.2.0 and Peregrine 0.0.8, each with its default settings, in which a `LazyFrame` runs on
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

![A table is cut into blocks of 98,304 rows, each column by itself. A block has 96 packs of 1,024 values, each with a header of 16 bytes and 14 bits per value. This makes 130 MB of 1,307 MB.](docs/compression/overview.svg)

Errors are still raised by the operation that causes them. A DataFrame keeps its contents when its
file is deleted or replaced. [How Peregrine saves memory](docs/how-it-works.md) explains all of this
in detail.

The defaults suit most programs. To decide yourself what is kept compressed, there is a setting for
the whole program and one for each file:

```python
pl.Config.set_memory_compression("always")  # Or "auto", the default, or "never".
df = pl.read_parquet("sales.parquet", memory_compression="never")
```

The format can be chosen too. Instead of its own, Peregrine can keep the data as Parquet pages, with
Snappy, LZ4, Zstandard, gzip or Brotli:

```python
pl.Config.set_memory_compression_format("parquet")
pl.Config.set_memory_compression_algorithm("zstd", level=3)
```

The default is the fastest, and takes about as little memory as Parquet with Zstandard, the smallest of
these. See [Configuration](docs/configuration.md#format-and-algorithm) for a comparison, and for all
other settings.

## Compatibility

This version has the API of Polars 2.2.0. It runs the tests of Polars before each release: of the
more than 35,000 that Polars passes, it passes all but 18. Twelve of these expect an error from a
`LazyFrame` where Peregrine returns a result, four look at the internal plan of a query, one looks at
the version number, and one imports a package that needs Polars.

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
