# Peregrine

A fork of [Polars](https://github.com/pola-rs/polars) that aims to use 80% less memory on
large data, at the same speed, with identical output and without external storage.
Existing Python Polars code should run on it after changing the import. It is a package of its own,
which does not need Polars and does not affect it.

It is based on Polars 2.2.0. [`acceptance/`](acceptance/README.md) defines what it has to
achieve.

## How it saves memory

`pl.read_parquet` of large local files does not decode the files. The DataFrame it returns
reads the columns and rows that an operation needs when that operation runs, on the
streaming engine that Polars uses for lazy queries.

This covers a single file, a list of files, a glob pattern, and a directory with columns in
its names (`year=2020/`). All files need the same columns. It keeps the files open, at most
half as many as the system lets a process open (`ulimit -n`); more than that are read at once.

- Filters, sorts, joins and simple column expressions run together with the first operation
  that uses their result. If a result is used again, the columns that are needed are kept,
  unless it takes hardly any time to compute them again. The other columns are computed once
  something needs them.
- `read_ipc` leaves a single Arrow or Feather file where it is as well, unless it has categorical
  columns or more than 500,000 rows in a record batch.
- `read_csv`, `read_ndjson`, `read_lines` and `read_delta` read large files at once, so that errors
  are raised at once. They compress the contents while they arrive. `read_parquet` and `read_ipc` do
  the same with files that they cannot leave where they are, such as those in a cloud.
- `pl.concat` and `vstack` join such DataFrames without reading them, and `.lazy()` continues
  from them.
- Columns of a file that are read time and again stay in memory too, so many operations on
  the same DataFrame do not become slow. All that is kept is
  [compressed](#how-the-data-is-compressed), unless it is small.
- An operation that has to run at once, as it can fail or needs whole columns, keeps its result
  compressed too. If it only adds columns, just these are computed, large ones one at a time.
- A DataFrame that does not come from a file, such as `pl.DataFrame(dict)` or `from_pandas()`, is
  held as it is. Filters, sorts, joins and group-bys of a large one run on the streaming engine and
  keep their results compressed.
- A column on its own, `df["price"]`, is not read either until its values are needed. So
  `df.filter(df["price"] > 50)` and `(df["price"] * df["qty"]).sum()` hold only a few rows at a
  time. Functions that need the values as they are, such as `to_numpy()`, read this column.
- Going through the rows, with `iter_rows`, `iter_slices` or slices in a loop, decompresses some
  of them at a time. If a program takes rows from all over the place many times, the contents are
  read into memory.
- `sample()` and `df[indices]` first put the rows that end up near each other together, and then
  order a part of them at a time. The DataFrames that `partition_by` and `group_by` divide the
  rows into are only decompressed while they are used.
- `unique`, `n_unique`, `is_duplicated` and the like first keep eight bytes per row, a hash of its
  values. Only rows with the same hash are then compared, and `unique` reads the rows that stay
  when they are needed.
- `df.filter(pl.col("price") > pl.col("price").mean())` first computes the mean, and then looks at
  a few rows at a time. This works for all aggregations of whole columns. A filter such as
  `df.filter(pl.col("day") == pl.col("day").max().over("user"))` first finds the rows to keep,
  one bit each, and reads them when they are needed.
- A left join, `update` and `join_asof` leave the columns of the first table where they are, and
  store only the new ones, if none of its rows appears more than once in the result.
- A pivot first aggregates the rows of each cell, and then moves the few values into columns.
- Values that need a whole column, such as a median or the number of unique values, are computed
  one column at a time. `describe()` does this too.
- Sorts hold their rows compressed, and only sort the keys. They then decompress the rows
  that are needed next. Joins compress what they hold once a query uses more than 500 MB, and
  group-bys and window functions already from 300 MB on.
- Aggregations that need all values of a group, such as a median, split the rows into parts by
  key, hold the parts compressed, and aggregate a few of them at a time. All other aggregations do
  so too if there are so many groups that their intermediate results would take more memory than
  the rows. Peregrine estimates the number of groups from the first rows.
- Window functions that give one value per group, such as `mean().over()`, aggregate the rows
  as they arrive and keep only the columns of the result, and with many groups those of the keys.
  Others, such as `cum_sum().over()`, drop the columns they read once these are divided by group.
  Joins read the smaller table first, also if the result has the order of its rows. Tables with
  many columns are processed in smaller pieces.
- Anything that needs all contents at once, such as `to_pandas()`, reads them all and takes
  as much memory as Polars.

Results do not depend on this. An operation that can fail runs right away, so errors are
raised where Polars raises them. The DataFrame keeps its contents when the file is deleted,
renamed, or overwritten by Peregrine or by replacing the file. If another program changes the
file in place, the next operation that reads it raises an error. Windows does not let programs
replace a file that is open, so Peregrine reads the file into memory and closes it when a program
is about to do that. Files on Windows network drives are read at once for the same reason.

| Environment variable | |
|---|---|
| `PEREG_DEFER_MIN_MB` | Read files at once that take less memory than this. Default 64; `inf` reads all files at once. Files that take 4 MB or more are no longer read at once when a program has read this much from such files. |
| `PEREG_COMPRESS_MIN_MB` | Keep results that take less memory than this as they are. Default 16. |
| `POLARS_PARTITIONED_GROUP_BY_MIN_BYTES` | Aggregations that need all values of a group split their rows into parts from this size on. Default 32 MB. |
| `POLARS_GROUP_BY_SAMPLE_ROWS` | Estimate the number of groups from this many rows. Default 131072; 0 splits rows into parts only for aggregations that need all values of a group. |
| `POLARS_OOC_MEMORY_BUDGET_MB` | Compress intermediate data when the process uses more memory than this. If not set, when a query uses 500 MB on top of what was in use before it, or 300 MB if it only groups rows. |

## How the data is compressed

Everything that Peregrine keeps compressed stays in memory, and every value comes back the same to
the last bit. The format is made for speed, and so that any value can be read without the others. It
is implemented in [`codec.rs`](crates/polars-ooc/src/codec.rs).

A stored table is cut into blocks of 98,304 rows. Every column of a block is compressed by itself,
on all threads, in the format that fits its values. Numbers are divided into packs of 1,024, so an
outlier only makes its own pack larger:

![A table is cut into blocks of 98,304 rows, each column by itself. A block has 96 packs of 1,024 values, each with a header of 32 bytes and 6 or 7 bits per value. This makes 163 MB of 1,307 MB.](docs/compression/overview.svg)

**Numbers** become small integers: the distance from the smallest value of the pack, or from a line
if the values ascend or descend. All values of a pack get as many bits as the largest distance
needs. Floats with many digits, such as the results of a division, hardly get smaller.

![Three ways to pack numbers: as distances from the smallest value, 8 bytes become 1.78; as distances from a line, 8 bytes become 0.81; decimals as integers, 8 bytes become 3.03.](docs/compression/numbers.svg)

**Strings** get the first of three formats that fits. A dictionary is used if at most about a
quarter of the values are different. [FSST](https://github.com/cwida/fsst) is used if it saves an
eighth or more, and otherwise the text is stored as it is. The numbers in these formats, and the
places where the texts start, are packed like any other numbers.

![Three ways to pack strings: a dictionary, 16 bytes become 0.41; a template and a number, 31 bytes become 4.78; symbols for frequent pieces of text, 41.61 bytes become 10.20.](docs/compression/strings.svg)

| Other types | |
|---|---|
| `Date`, `Datetime`, `Duration`, `Time`, `Categorical`, `Enum` | The integers that they consist of, packed as numbers. |
| `Decimal`, `Int128`, `UInt128` | The upper and the lower 64 bits, each packed as numbers. If a pack has values on both sides of zero, only the upper ones get smaller. |
| `Boolean` | One bit per value, as in Polars. |
| `List`, `Array`, `Struct` | Arrow IPC with Zstandard. Sorts hold them as they are, as they read single rows. |
| Nulls | One bit per value, only in columns that have nulls. |

**Reading** a number takes its row number, the header of its pack and eight bytes. A string takes a
number and its text. This is what keeps the memory of a sort low, which needs the rows in another
order. Other operations unpack a block per thread at a time, only the columns that they use, and
drop it when they are done with it.

![To read row 5,001, Peregrine finds pack 4 and value 905 in it, reads the header of the pack, and then 8 bytes that contain the 14 bits of the value. A sort packs the rows, unpacks and sorts only the key, and then reads the rows that are needed next.](docs/compression/reading.svg)

The sizes were measured with the tables `lineitem` and `customer` of TPC-H at scale 1: the total
with all rows of `lineitem`, all others with the first 98,304 rows of a column. Polars takes 16
bytes for a string, and the text itself if it is longer than 12 bytes. After reading `lineitem` from
a buffer, where Peregrine cannot leave the data in a file, a process holds 1,302 MB with Polars and
198 MB with Peregrine.

## Using it

The package is called `pereg`. It needs neither Polars nor any other package, and runs on Python
3.10 to 3.15:

```sh
pip install pereg
```

Change the import, and the rest of a program stays as it is:

```python
import pereg as pl

pl.read_parquet("data.parquet").group_by("key").agg(pl.col("value").sum())
```

The same goes for the modules in it, such as `from pereg.testing import assert_frame_equal`.

Polars can be installed in the same environment, and a program can use both. They share no files,
types, options or caches. Data goes from one to the other without a copy, through Arrow:
`pl.DataFrame(df)` turns a DataFrame of either into one of the other.

- `Config` applies to only one of them. Peregrine reads the `POLARS_*` environment variables too,
  so that settings such as `POLARS_MAX_THREADS` keep working, but its `Config` writes to
  `PEREG_*` variables, which take precedence.
- Packages that look for Polars objects, such as great_tables, do not know those of Peregrine. Give
  them a DataFrame of Polars, or let the whole program use Peregrine as Polars, without changing
  it:

  ```python
  import pereg.as_polars  # Before anything imports Polars.

  import polars as pl  # Peregrine, in this program only.
  ```

- A pickled DataFrame of Polars can only be read with Polars.

## Differences from Polars

- When memory runs low, Polars writes intermediate data to disk. Peregrine never does: it
  compresses the data and keeps it in memory. It ignores `POLARS_OOC_SPILL_DIR` and
  `POLARS_OOC_DISK_BUDGET_MB`.
- `df.lazy().explain()` shows a scan of the file instead of a DataFrame if `df` was not read
  into memory. Damaged data in a Parquet file is noticed by the first operation that reads it.
- Sums, means and variances of floats can differ in the last digits, as they do between
  Polars' own engines and numbers of threads, because the order of the additions differs.
  Everything else that can follow a `group_by` gives the same result, also which of several rows
  with the same value `min_by`, `arg_max` or `sort_by(...).last()` pick.
  `python -m acceptance group-by` [checks this](acceptance/README.md#running).
- Polars returns the groups of a `group_by` in another order each time, unless the key is sorted
  or `maintain_order=True` is set. Where the order is the same each time, Peregrine returns the
  same: the groups of a sorted key, two groups of a boolean key, and the values of `unique()` and
  `value_counts(sort=True)`. With a few groups that are not sorted, Polars often returns the
  same order each time on one computer, and another one on a computer with more or fewer cores.
  Peregrine does not follow that.
- Where Polars leaves the row order open, it can differ if a DataFrame was not read into
  memory. This affects rows with equal keys if `top_k` and `bottom_k` go by text or by a sorted
  column, and joins on two columns that are both flagged as sorted. Pass `maintain_order="left"` to joins that rely on
  it. A descending sort can order equal keys differently after `pl.concat` of several filtered
  DataFrames that each have one row or none left.
- The streaming engine of Polars does not notice when `rolling` gets unsorted data from
  `pl.concat`, and gives a result. Peregrine raises the error that the other engine raises.
- Polars takes a sorted column for sorted after `cast(..., wrap_numerical=True)`, even if values
  wrapped around, so that a later sort does nothing. Peregrine sorts it.
- `group_by` with a Series of one row as the only key and `len()` as the only result counts one
  row in a `LazyFrame` of Polars, and all rows in a `DataFrame`. Peregrine always counts all rows.
- There is no 64-bit runtime (`polars[rt64]`), so a frame holds at most 4.29 billion rows.
- The GPU engine and Polars Cloud are not available.

## Releases

There are wheels for Linux on x86-64 and ARM, and for Windows on x86-64. Processors of the x86-64
kind need AVX2, as those since about 2015 have. A wheel works with Python 3.10 and all later
versions, except builds without the GIL. Those for Linux need glibc 2.17 or later, as in every
distribution since 2014, but not Alpine.

The workflows [Linux](https://github.com/g21589/Peregrine/actions/workflows/linux.yml) and
[Windows](https://github.com/g21589/Peregrine/actions/workflows/windows.yml) build the wheels, run
the tests of Polars with them, and keep them with each run. To release them, start
[Publish](https://github.com/g21589/Peregrine/actions/workflows/publish.yml) with the numbers of a
run of each. It installs them on every version of Python, uploads the same files to PyPI, and
installs them again from there. PyPI does not take a version twice, so change it in
`py-polars/pyproject.toml` before building.

Until December 2026 the package was called `peregrine-df`, and `peregrine` in programs. Run
`pip uninstall peregrine-df peregrine-runtime` if you have it.

## Building

Needs Rust and [maturin](https://www.maturin.rs). In a virtual environment:

```sh
cd py-polars
maturin develop --release
```

## Merging a new Polars release

The branch `upstream` holds copies of Polars releases, with the package renamed. To add one, replace
the tree of the branch with that of the new release, rename the package, and commit the result:

```sh
git mv py-polars/src/polars py-polars/src/pereg
python -m acceptance.rename py-polars/src py-polars/tests crates  # `acceptance` is on `main`.
cd py-polars  # With the `pyproject.toml` of `main`, for the settings of Ruff.
ruff check --select W505 --add-noqa src tests
ruff check --fix src tests && ruff format src tests
```

Then merge `upstream` into `main` with a merge commit. A squash would lose the common ancestor that
the next merge needs. Last, change the version in `py-polars/pyproject.toml`.
