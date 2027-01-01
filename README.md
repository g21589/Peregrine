<p align="center">
  <img src="docs/logo/icon.svg" width="160" height="160" alt="Icon: the head of a peregrine falcon, made of the columns of a table, with a cog as its eye.">
</p>

<h1 align="center">Peregrine</h1>

<p align="center">
  <b>A fork of Polars for large data in little memory</b>
</p>

<p align="center">
  <a href="https://pypi.org/project/pereg/"><img src="https://img.shields.io/pypi/v/pereg?color=257de0" alt="Version on PyPI"></a>
  <a href="https://pypi.org/project/pereg/"><img src="https://img.shields.io/pypi/pyversions/pereg?color=257de0" alt="Versions of Python"></a>
  <a href="https://github.com/g21589/Peregrine/actions/workflows/ci.yml"><img src="https://github.com/g21589/Peregrine/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-257de0" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#using-it">Using it</a> ·
  <a href="#how-it-saves-memory">How it saves memory</a> ·
  <a href="#compared-with-polars-operation-by-operation">Compared with Polars</a> ·
  <a href="#differences-from-polars">Differences</a> ·
  <a href="#releases">Releases</a>
</p>

Peregrine is a fork of [Polars](https://github.com/pola-rs/polars) that aims to use 80% less memory on
large data, at the same speed, with identical output and without external storage.
Existing Python Polars code should run on it after changing the import. It is a package of its own,
which does not need Polars and does not affect it.

[Compared with Polars, operation by operation](#compared-with-polars-operation-by-operation) lists the
memory and the time of about 800 operations. Half of them take less than 3% of the memory that they
take with Polars, and half of them are more than three times as fast. It also lists those that save
little.

It is based on Polars 2.2.0. [`acceptance/`](acceptance/README.md) defines what it has to
achieve.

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
- `map_batches`, `map_elements`, `fold` and `reduce` give your function columns that have not been
  read either, or a part of the rows at a time if it gets single values.
- All files are written in parts, and `read_json`, `read_avro`, `read_ipc_stream` and
  `read_database` compress what they have read while the rest arrives.
- Going through the rows, with `iter_rows`, `iter_slices` or slices in a loop, decompresses some
  of them at a time. If a program takes rows from all over the place many times, the contents are
  read into memory.
- `sample()` and `df[indices]` first put the rows that end up near each other together, and then
  order a part of them at a time.
- `for key, group in df.group_by("category")` and `partition_by` only work out which rows each group
  has. That takes about two bytes per row, or three with many groups. The columns stay where they are,
  and those that the program uses are read for a few groups at a time.
- `unique`, `n_unique`, `is_duplicated` and the like first keep eight bytes per row, a hash of its
  values. Only rows with the same hash are then compared, and `unique` reads the rows that stay
  when they are needed.
- `df.filter(pl.col("price") > pl.col("price").mean())` first computes the mean, and then looks at
  a few rows at a time. This works for all aggregations of whole columns. A filter such as
  `df.filter(pl.col("day") == pl.col("day").max().over("user"))` first finds the rows to keep,
  one bit each, and reads them when they are needed.
- A left join, `update` and `join_asof` leave the columns of the first table where they are, and
  store only the new ones, if none of its rows appears more than once in the result.
- Joins that keep the order of the rows hold one of their two tables in memory. After three joins
  with tables that are not much smaller than the DataFrame, the result is stored, so that many
  joins in a row do not hold all of these tables at once.
- A pivot first aggregates the rows of each cell, and then moves the few values into columns.
- Values that need a whole column, such as a median or the number of unique values, are computed
  one column at a time. `describe()` does this too.
- Sorts hold their rows compressed, and only sort the keys. They then decompress the rows
  that are needed next. If the key is the only column, or if ranks or quantiles are computed, its
  values are divided into ranges, which are sorted one after the other. Joins compress what they
  hold once a query uses more than 500 MB, and group-bys and window functions already from 300 MB
  on.
- Aggregations that need all values of a group, such as a median, split the rows into parts by
  key, hold the parts compressed, and aggregate a few of them at a time. All other aggregations do
  so too if there are so many groups, or for `n_unique` so many different values in them, that their
  intermediate results would take more memory than the rows. Peregrine estimates these numbers from
  the first rows.
- If only the first or last rows of each group are needed, as for `head()` and `tail()` after
  `group_by`, all others are dropped while the rows arrive.
- If there are lists or structs, `write_ipc` starts a new record batch after 64 MB, so that a few
  rows with long lists, such as those of `df.group_by("key").all()`, are not encoded all at once.
- Window functions that give one value per group, such as `mean().over()`, aggregate the rows
  as they arrive and keep only the columns of the result, and with many groups those of the keys.
  Others, such as `cum_sum().over()`, drop the columns they read once these are divided by group.
  Joins read the smaller table first, also if the result has the order of its rows. Tables with
  many columns are processed in smaller pieces.
- `to_pandas()` and `to_arrow()` convert one column after the other, or some rows at a time, so
  that they hold little more than their result. `to_dicts()`, `rows()` and `to_list()` make Python
  objects, which take most of the memory in Polars too.
- The parts of a file or DataFrame that have been read but not processed yet are limited to two per
  thread, or three small ones if threads have nothing to do otherwise. Memory that is no longer used
  goes back to the system once there are 32 MB of it. An operation that needed more before keeps it
  until it is done, as this does not take more than it already did.
- On Linux on x86-64, the functions that operations use are next to each other in the library, so
  that the system loads 10 MB of it rather than 40 MB.

Results do not depend on this. An operation that can fail runs right away, so errors are
raised where Polars raises them. The DataFrame keeps its contents when the file is deleted,
renamed, or overwritten by Peregrine or by replacing the file. If another program changes the
file in place, the next operation that reads it raises an error. Windows does not let programs
replace a file that is open, so Peregrine reads the file into memory and closes it when a program
is about to do that. Files on Windows network drives are read at once for the same reason.

### Choosing memory compression

`auto` uses the size thresholds below. `always` compresses eligible results even when small.
`never` keeps those results uncompressed and skips the compressed cache for repeatedly read file
columns. Large local files can stay deferred in all three modes.

```python
import pereg as pl

pl.Config.set_memory_compression("always")
df = pl.read_parquet("sales.parquet", memory_compression="never")
with pl.Config(memory_compression="auto"):
    other = pl.read_parquet("other.parquet")
pl.Config.set_memory_compression(None)  # Restore the default.
```

The configuration applies to new reads and results that Peregrine can store compressed.
A `read_parquet` argument overrides it only for that read and its file cache, even if the file
is read later. Passing `"auto"` explicitly selects the thresholds. Omitting the argument or
passing `None` inherits the current setting. With PyArrow, `always` compresses after conversion.
Empty or single-row batches and unsupported data types can stay plain. The setting leaves
Parquet encoding, already stored data and temporary storage inside operators such as sorts and
joins unchanged.

| Environment variable | |
|---|---|
| `PEREG_MEMORY_COMPRESSION` | Storage policy for reads and retained results. One of `auto` (default), `always`, `never`. |
| `PEREG_DEFER_MIN_MB` | Read files at once that take less memory than this. Default 64; `inf` reads all files at once. Files that take 4 MB or more are no longer read at once when a program has read this much from such files. |
| `PEREG_COMPRESS_MIN_MB` | Keep results that take less memory than this as they are. Default 16. |
| `POLARS_PARTITIONED_GROUP_BY_MIN_BYTES` | Aggregations that need all values of a group split their rows into parts from this size on. Default 32 MB. |
| `POLARS_GROUP_BY_SAMPLE_ROWS` | Estimate the number of groups from this many rows. Default 131072; 0 splits rows into parts only for aggregations that need all values of a group. |
| `POLARS_OOC_MEMORY_BUDGET_MB` | Compress intermediate data when the process uses more memory than this. If not set, when a query uses 500 MB on top of what was in use before it, or 300 MB if it only groups rows. |

## How the data is compressed

Everything that Peregrine keeps compressed stays in memory, and every value comes back the same to
the last bit. The format is made for speed, and so that any value can be read without the others. It
is implemented in [`codec.rs`](crates/polars-ooc/src/codec.rs).

A stored table is cut into blocks of 98,304 rows, or fewer if they have lists and take more than
16 MB. Every column of a block is compressed by itself, on all threads, in the format that fits its
values. Numbers are divided into packs of 1,024, so an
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
| `List` | Where the lists start, packed as numbers, and the values of all lists as a column of their type. |
| `Struct` | Each field as a column of its type. |
| `Array`, and what contains it | Arrow IPC with Zstandard. |
| All nested types in sorts | As they are, because sorts read single rows. |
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

## Compared with Polars, operation by operation

Peak memory and run time of every operation in the public API that works on data, with Polars 2.2.0
and `pereg` 0.0.6. Each operation is one line of code, measured on its own together with reading the
table that it uses:

```python
df = pl.read_parquet("fact.parquet")
df.sort("price")
```

- **Memory** is the most that the process took on top of what it took before the first line, the
  median of three runs. Most of what Polars takes is the table itself, which Peregrine reads when it
  is needed. Polars saves this too if a program uses `scan_parquet` instead, see "Lazy queries".
- **Time** is that of the fastest of three runs, with reading the file from the page cache and going
  through the whole result. A speed of 2.0× means half the time.
- **Bold** marks what misses the goals: less than 80% saved, or more than 10% and 50 ms slower.
- `df` has 20 million rows and 8 columns, and takes 1.8 GB in memory. `dim` has 4 million rows, `types`
  20 million, `text` and `nested` 10 million each. [`datagen.py`](acceptance/datagen.py) makes
  them up. Tables of less than 64 MB are read at once, and gain nothing.
- A DataFrame that the program makes itself, such as `pl.DataFrame(dict)`, has to be held as it is,
  which saves less: about half in `in_memory`, one of the whole programs below.
- The whole programs are in [`queries.py`](acceptance/queries.py) and [`tpch.py`](acceptance/tpch.py).
  The latter are written for this comparison, so these are no official TPC-H results. Polars runs out
  of memory in two of them, which are left out of the first table.
- This ran on a virtual machine with Linux, 4 cores of an Intel Xeon processor and 15 GB of RAM, in
  December 2026. [`acceptance/`](acceptance/README.md#running) runs it again.

<!-- comparison: start -->

| | Memory saved (median) | Save 80% or more | Speed (median) | Slower |
|---|--:|--:|--:|--:|
| Reading files | 84% | 7 of 12 | 1.1× | 1 of 12 |
| Writing files, and converting to and from other formats | 91% | 20 of 34 | 1.2× | 1 of 34 |
| DataFrames: rows and columns | 97% | 89 of 90 | 2.0× | 1 of 90 |
| Joins, and putting tables together | 92% | 21 of 23 | 1.4× | 2 of 23 |
| Groups: methods of `group_by` | 96% | 24 of 24 | 2.8× | 0 of 24 |
| Statistics of 500 groups, `df.group_by("key_low").agg(…)` | 98% | 46 of 46 | 4.2× | 0 of 46 |
| Statistics of 5 million groups, `df.group_by("key_high").agg(…)` | 96% | 46 of 46 | 2.9× | 0 of 46 |
| Window functions, `df.select(…)` | 93% | 17 of 17 | 2.3× | 0 of 17 |
| Expressions: arithmetic, `df.select(…)` | 98% | 47 of 47 | 4.1× | 0 of 47 |
| Expressions: comparisons and conditions, `df.select(…)` | 99% | 27 of 27 | 4.3× | 0 of 27 |
| Expressions: statistics of a column, `df.select(…)` | 99% | 48 of 48 | 5.4× | 0 of 48 |
| Expressions: order and selection, `df.select(…)` | 95% | 38 of 38 | 4.3× | 0 of 38 |
| Expressions: running and moving values, `df.select(…)` | 98% | 39 of 39 | 3.7× | 1 of 39 |
| Expressions: missing values, conversions and own functions, `df.select(…)` | 98% | 24 of 24 | 3.7× | 0 of 24 |
| Text: `.str`, `text.select(…)` | 97% | 48 of 49 | 3.1× | 0 of 49 |
| Dates and times: `.dt`, `types.select(…)` | 98% | 47 of 47 | 4.2× | 0 of 47 |
| Lists: `.list`, `nested.select(…)` | 97% | 44 of 44 | 3.8× | 0 of 44 |
| Arrays: `.arr`, `nested.select(…)` | 98% | 32 of 32 | 4.8× | 0 of 32 |
| Structs, maps, categories and binary data: `.struct`, `.map`, `.cat`, `.bin` | 98% | 33 of 33 | 3.5× | 0 of 33 |
| Single columns: `df["price"]` | 98% | 32 of 32 | 4.7× | 0 of 32 |
| Functions | 98% | 40 of 45 | 3.9× | 0 of 45 |
| Lazy queries | 69% | no goal | 1.0× | 2 of 19 |
| Whole programs | 95% | 35 of 36 | 2.2× | 2 of 40 |
| The 22 queries of TPC-H | 96% | 19 of 20 | 3.0× | 0 of 20 |
| **All single operations, except lazy queries** | 97% | 769 of 797 | 3.7× | 6 of 797 |

2 operations save less than half of the memory that Polars takes, the least first:

- `pl.from_arrow(df.to_arrow())`
- `df.to_arrow()`

2 operations take at least 1.5 times as long as with Polars, the slowest first:

- `df.select(pl.col("price").head(1_000_000).rolling_map(lambda s: s.max(), 10))`
- `sum(part["qty"].sum() for part in df.iter_slices(100_000))`

All results:

<details>
<summary><b>Reading files</b> (12)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.read_parquet("fact.parquet")` | 1,888 | 108 | 94% | 0.98 | 0.68 | 1.4× |
| `pl.read_parquet("fact.parquet", columns=["id", "price"])` | 332 | 38 | 89% | 0.25 | 0.22 | 1.2× |
| `pl.read_parquet("fact_parts/*.parquet")` | 1,887 | 110 | 94% | 1.00 | 0.66 | 1.5× |
| `pl.read_csv("fact.csv")` | 1,772 | 225 | 87% | 1.07 | 1.03 | 1.0× |
| `pl.read_csv("fact.csv", columns=["id", "price"])` | 614 | 112 | 82% | 0.40 | 0.41 | 1.0× |
| `pl.read_ipc("fact.arrow")` | 2,429 | 125 | 95% | 1.01 | 0.83 | 1.2× |
| `pl.read_ipc_stream("fact.arrows")` | 1,756 | 377 | **79%** | 2.79 | 2.83 | 1.0× |
| `pl.read_ndjson("fact.ndjson")` | 1,564 | 412 | **74%** | 1.15 | 1.40 | **0.8×** |
| `pl.read_json("fact.json")` | 2,970 | 146 | 95% | 2.73 | 1.02 | 2.7× |
| `pl.read_lines("fact.csv")` | 1,428 | 439 | **69%** | 1.44 | 1.34 | 1.1× |
| `pl.read_avro("fact.avro")` | 822 | 172 | **79%** | 1.33 | 0.72 | 1.8× |
| `pl.read_database("SELECT * FROM fact", sqlite3.connect("fact.sqlite"))` | 1,094 | 295 | **73%** | 5.19 | 4.82 | 1.1× |

</details>

<details>
<summary><b>Writing files, and converting to and from other formats</b> (34)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `df.write_parquet("out.parquet")` | 1,903 | 70 | 96% | 2.50 | 2.19 | 1.1× |
| `df.write_csv("out.csv")` | 1,874 | 112 | 94% | 2.70 | 2.32 | 1.2× |
| `df.write_ipc("out.arrow")` | 1,883 | 118 | 94% | 1.54 | 1.24 | 1.2× |
| `df.write_ipc_stream("out.arrows")` | 3,306 | 225 | 93% | 1.68 | 1.31 | 1.3× |
| `df.write_ndjson("out.ndjson")` | 1,883 | 139 | 93% | 3.73 | 3.29 | 1.1× |
| `df.write_json("out.json")` | 1,900 | 161 | 92% | 9.08 | 8.50 | 1.1× |
| `df.write_avro("out.avro")` | 1,905 | 150 | 92% | 3.48 | 3.13 | 1.1× |
| `len(df.serialize())` | 4,960 | 1,889 | **62%** | 2.11 | 1.87 | 1.1× |
| `pl.DataFrame.deserialize(io.BytesIO(df.serialize()))` | 6,050 | 2,096 | **65%** | 3.93 | 3.72 | 1.1× |
| `df.to_arrow()` | 2,711 | 1,655 | **39%** | 0.93 | 0.72 | 1.3× |
| `df.to_pandas()` | 4,719 | 1,971 | **58%** | 1.12 | 1.26 | 0.9× |
| `df.select("id", "price", "qty").to_numpy()` | 2,788 | 509 | 82% | 0.79 | 0.37 | 2.1× |
| `df["price"].to_numpy()` | 2,020 | 179 | 91% | 0.74 | 0.15 | 4.8× |
| `df["price"].to_pandas()` | 2,177 | 178 | 92% | 0.70 | 0.14 | 4.9× |
| `df["price"].to_arrow()` | 2,026 | 180 | 91% | 0.68 | 0.13 | 5.3× |
| `df["price"].to_list()` | 2,564 | 757 | **70%** | 1.15 | 0.44 | 2.6× |
| `df.to_dict()` | 1,872 | 68 | 96% | 1.24 | 1.00 | 1.2× |
| `df.head(1_000_000).to_dicts()` | 2,464 | 756 | **69%** | 2.13 | 1.70 | 1.3× |
| `df.to_struct()` | 1,889 | 125 | 93% | 1.06 | 0.98 | 1.1× |
| `df.to_series(3)` | 1,870 | 33 | 98% | 0.64 | 0.16 | 4.1× |
| `df.to_init_repr()` | 1,873 | 10 | 99% | 0.62 | 0.04 | 15.0× |
| `df.head(1_000_000).rows()` | 2,220 | 510 | **77%** | 1.56 | 1.04 | 1.5× |
| `df.head(1_000_000).rows_by_key("key_low")` | 2,175 | 488 | **78%** | 1.50 | 1.13 | 1.3× |
| `sum(qty for (qty,) in df.select("qty").iter_rows())` | 1,872 | 105 | 94% | 2.45 | 2.08 | 1.2× |
| `sum(part["qty"].sum() for part in df.iter_slices(100_000))` | 1,870 | 155 | 92% | 0.60 | 1.17 | **0.5×** |
| `[column.null_count() for column in df.iter_columns()]` | 1,868 | 46 | 98% | 0.64 | 0.56 | 1.1× |
| `pl.from_arrow(df.to_arrow())` | 3,312 | 2,254 | **32%** | 1.50 | 1.25 | 1.2× |
| `pl.from_pandas(df.to_pandas())` | 4,910 | 2,281 | **54%** | 1.93 | 2.04 | 0.9× |
| `pl.from_numpy(df.select("id", "qty").to_numpy(), schema=["id", "qty"])` | 2,326 | 344 | 85% | 0.79 | 0.32 | 2.4× |
| `pl.from_dataframe(df.select("id", "price").to_arrow())` | 2,190 | 642 | **71%** | 0.75 | 0.34 | 2.2× |
| `pl.from_dict(df.to_dict())` | 1,887 | 108 | 94% | 1.09 | 0.77 | 1.4× |
| `pl.from_dicts(df.head(1_000_000).to_dicts())` | 2,547 | 757 | **70%** | 3.09 | 2.73 | 1.1× |
| `pl.from_records(df.head(1_000_000).rows(), orient="row")` | 2,285 | 511 | **78%** | 2.88 | 2.39 | 1.2× |
| `pl.json_normalize(df.select("id", "qty").head(1_000_000).to_dicts())` | 2,254 | 458 | **80%** | 2.03 | 1.42 | 1.4× |

</details>

<details>
<summary><b>DataFrames: rows and columns</b> (90)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `df.filter(pl.col("price") > 50)` | 2,126 | 49 | 98% | 0.80 | 0.55 | 1.4× |
| `df.filter(pl.col("category") == "category_7")` | 1,883 | 34 | 98% | 0.66 | 0.48 | 1.4× |
| `df.filter(pl.col("user").str.contains("99"))` | 1,947 | 52 | 97% | 0.76 | 0.63 | 1.2× |
| `df.filter(pl.col("price") > pl.col("price").mean())` | 2,290 | 64 | 97% | 0.95 | 0.67 | 1.4× |
| `df.filter(df["price"] > 50)` | 2,125 | 49 | 98% | 0.82 | 0.56 | 1.5× |
| `df.remove(pl.col("price") > 50)` | 3,022 | 98 | 97% | 1.18 | 0.75 | 1.6× |
| `df.select("id", "price")` | 1,875 | 35 | 98% | 0.67 | 0.25 | 2.7× |
| `df.select(total=pl.col("price") * pl.col("qty"))` | 2,027 | 31 | 98% | 0.68 | 0.16 | 4.1× |
| `df.select_seq(total=pl.col("price") * pl.col("qty"))` | 2,027 | 34 | 98% | 0.74 | 0.18 | 4.1× |
| `df.with_columns(total=pl.col("price") * pl.col("qty"))` | 2,043 | 163 | 92% | 1.15 | 0.88 | 1.3× |
| `df.with_columns_seq(total=pl.col("price") * pl.col("qty"))` | 2,037 | 157 | 92% | 1.15 | 0.78 | 1.5× |
| `df.with_row_index()` | 1,970 | 184 | 91% | 1.07 | 0.91 | 1.2× |
| `df.drop("user", "category")` | 1,874 | 59 | 97% | 0.77 | 0.42 | 1.9× |
| `df.drop_in_place("user")` | 1,874 | 69 | 96% | 0.86 | 0.33 | 2.6× |
| `df.get_column("price")` | 1,871 | 31 | 98% | 0.67 | 0.14 | 4.6× |
| `df.get_columns()` | 1,876 | 74 | 96% | 1.20 | 1.00 | 1.2× |
| `df.insert_column(0, (pl.col("qty") * 2).alias("double"))` | 1,970 | 132 | 93% | 1.08 | 0.76 | 1.4× |
| `df.replace_column(4, df["qty"] * 2)` | 1,965 | 203 | 90% | 1.09 | 0.94 | 1.2× |
| `df.hstack(df.select(double=pl.col("qty") * 2))` | 1,969 | 184 | 91% | 1.08 | 0.92 | 1.2× |
| `df.cast({"qty": pl.Float64, "id": pl.String})` | 2,284 | 118 | 95% | 1.98 | 0.87 | 2.3× |
| `df.match_to_schema(df.schema)` | 1,886 | 110 | 94% | 1.08 | 0.70 | 1.5× |
| `df.map_columns("price", lambda column: column * 2)` | 2,038 | 146 | 93% | 1.09 | 0.74 | 1.5× |
| `df.head(1_000_000).map_rows(lambda row: (row[0], row[4] * 2))` | 1,870 | 134 | 93% | 1.44 | 0.93 | 1.6× |
| `df.sort("price")` | 4,707 | 433 | 91% | 3.27 | 2.27 | 1.4× |
| `df.sort("key_high")` | 4,632 | 434 | 91% | 3.15 | 2.24 | 1.4× |
| `df.sort("user")` | 4,748 | 428 | 91% | 7.41 | 2.66 | 2.8× |
| `df.sort("key_low", "price", descending=[False, True])` | 4,941 | 420 | 92% | 3.42 | 2.59 | 1.3× |
| `df.select("price").sort("price")` | 2,174 | 61 | 97% | 0.97 | 0.19 | 5.1× |
| `df.is_sorted("ts")` | 1,869 | 24 | 99% | 0.69 | 0.13 | 5.1× |
| `df.top_k(100, by=["price", "id"])` | 4,157 | 76 | 98% | 1.66 | 0.44 | 3.8× |
| `df.bottom_k(100, by=["price", "id"])` | 4,152 | 79 | 98% | 1.68 | 0.51 | 3.3× |
| `df.reverse()` | 3,611 | 403 | 89% | 1.99 | 2.87 | **0.7×** |
| `df.head(1000)` | 1,869 | 11 | 99% | 0.64 | 0.02 | 27.7× |
| `df.tail(1000)` | 1,870 | 8 | 100% | 0.64 | 0.01 | 87.0× |
| `df.slice(df.height // 4, df.height // 2)` | 1,876 | 97 | 95% | 0.88 | 0.43 | 2.0× |
| `df.gather(np.arange(0, df.height, 3)[::-1])` | 2,509 | 316 | 87% | 1.64 | 1.47 | 1.1× |
| `df.gather_every(3)` | 2,415 | 235 | 90% | 0.96 | 0.86 | 1.1× |
| `df.row(1000)` | 1,870 | 9 | 99% | 0.69 | 0.01 | 49.4× |
| `df.row(by_predicate=pl.col("id") == 1000)` | 1,873 | 13 | 99% | 0.67 | 0.02 | 42.7× |
| `df.item(1000, "price")` | 1,865 | 7 | 100% | 0.62 | 0.01 | 83.7× |
| `df.sample(fraction=0.1, seed=1)` | 2,072 | 277 | 87% | 1.23 | 1.03 | 1.2× |
| `df.sample(fraction=1.0, shuffle=True, seed=1)` | 3,579 | 831 | **77%** | 5.74 | 3.90 | 1.5× |
| `df.shift(1)` | 1,888 | 147 | 92% | 1.02 | 0.75 | 1.4× |
| `df.unique("key_low")` | 3,364 | 62 | 98% | 0.93 | 0.63 | 1.5× |
| `df.unique("user", keep="first", maintain_order=True)` | 4,498 | 189 | 96% | 2.26 | 1.29 | 1.7× |
| `df.unique()` | 8,084 | 112 | 99% | 3.57 | 0.80 | 4.4× |
| `df.n_unique("user")` | 2,016 | 190 | 91% | 3.39 | 0.77 | 4.4× |
| `df.n_unique()` | 7,364 | 26 | 100% | 4.25 | 0.12 | 34.9× |
| `df.select("key_high", "qty").is_duplicated()` | 5,192 | 165 | 97% | 1.62 | 0.66 | 2.5× |
| `df.select("key_high", "qty").is_unique()` | 5,204 | 161 | 97% | 1.59 | 0.72 | 2.2× |
| `df.drop_nulls()` | 3,195 | 100 | 97% | 1.16 | 0.79 | 1.5× |
| `df.drop_nans()` | 1,890 | 186 | 90% | 0.99 | 0.72 | 1.4× |
| `df.fill_null(0)` | 2,043 | 123 | 94% | 1.04 | 0.73 | 1.4× |
| `df.fill_null(strategy="forward")` | 3,236 | 157 | 95% | 1.25 | 0.76 | 1.6× |
| `df.fill_nan(0)` | 1,894 | 133 | 93% | 1.01 | 0.71 | 1.4× |
| `df.select("id", "price").interpolate()` | 2,324 | 267 | 89% | 0.87 | 0.29 | 3.0× |
| `df.null_count()` | 1,870 | 47 | 97% | 0.63 | 0.49 | 1.3× |
| `df.count()` | 1,877 | 48 | 97% | 0.59 | 0.46 | 1.3× |
| `df.select("price", "qty").sum()` | 1,874 | 22 | 99% | 0.63 | 0.12 | 5.4× |
| `df.select("price", "qty").mean()` | 1,874 | 23 | 99% | 0.65 | 0.12 | 5.5× |
| `df.select("price", "qty").median()` | 1,902 | 116 | 94% | 0.66 | 0.22 | 3.0× |
| `df.min()` | 1,870 | 55 | 97% | 0.72 | 0.53 | 1.4× |
| `df.max()` | 1,872 | 58 | 97% | 0.83 | 0.58 | 1.4× |
| `df.select("price", "qty").std()` | 1,873 | 23 | 99% | 0.67 | 0.12 | 5.4× |
| `df.select("price", "qty").var()` | 1,869 | 24 | 99% | 0.72 | 0.14 | 5.1× |
| `df.select("price", "qty").quantile(0.9)` | 1,898 | 116 | 94% | 0.67 | 0.22 | 3.1× |
| `df.select("price", "qty").product()` | 2,025 | 91 | 95% | 0.73 | 0.19 | 3.8× |
| `df.select("price", "qty", "key_low").drop_nulls().corr()` | 3,317 | 485 | 85% | 1.17 | 0.59 | 2.0× |
| `df.describe()` | 2,053 | 121 | 94% | 1.03 | 0.94 | 1.1× |
| `df.select("price", "qty", "key_low").sum_horizontal()` | 2,040 | 54 | 97% | 0.68 | 0.18 | 3.9× |
| `df.select("price", "qty", "key_low").mean_horizontal()` | 2,043 | 49 | 98% | 0.73 | 0.22 | 3.3× |
| `df.select("price", "qty", "key_low").min_horizontal()` | 2,042 | 50 | 98% | 0.67 | 0.17 | 3.9× |
| `df.select("price", "qty", "key_low").max_horizontal()` | 2,038 | 51 | 98% | 0.68 | 0.19 | 3.5× |
| `df.select("price", "qty", "key_low").fold(lambda a, b: a + b)` | 2,335 | 45 | 98% | 0.85 | 0.18 | 4.8× |
| `df.hash_rows()` | 2,177 | 277 | 87% | 0.83 | 0.75 | 1.1× |
| `df.equals(pl.read_parquet("fact.parquet"))` | 3,673 | 131 | 96% | 1.51 | 0.99 | 1.5× |
| `df.estimated_size()` | 1,868 | 71 | 96% | 0.66 | 0.47 | 1.4× |
| `df.rechunk()` | 3,249 | 110 | 97% | 1.10 | 0.68 | 1.6× |
| `df.shrink_to_fit()` | 3,215 | 107 | 97% | 1.50 | 0.69 | 2.2× |
| `df.glimpse(return_type="string")` | 1,870 | 10 | 99% | 0.58 | 0.05 | 11.0× |
| `df.pivot("key_low", index="category", values="price", aggregate_function="mean")` | 2,847 | 250 | 91% | 3.81 | 0.68 | 5.6× |
| `df.unpivot(on=["price", "qty"], index="id")` | 3,231 | 48 | 99% | 1.22 | 0.43 | 2.8× |
| `df.select("price").unstack(step=df.height // 10)` | 1,874 | 188 | 90% | 0.64 | 0.16 | 4.0× |
| `df.select("price", "qty").head(1000).transpose()` | 1,875 | 10 | 99% | 0.61 | 0.02 | 35.0× |
| `df.select("category").to_dummies()` | 5,720 | 265 | 95% | 2.89 | 2.32 | 1.2× |
| `nested.select("id", "numbers").explode("numbers")` | 3,152 | 138 | 96% | 1.89 | 0.50 | 3.8× |
| `nested.select("id", "point").unnest("point")` | 2,421 | 149 | 94% | 1.20 | 0.47 | 2.6× |
| `df.select("ts", "price").unique("ts", keep="first", maintain_order=True).upsample("ts", every="1s")` | 4,042 | 223 | 94% | 3.73 | 1.67 | 2.2× |
| `df.partition_by("category")` | 4,713 | 425 | 91% | 2.90 | 2.93 | 1.0× |
| `df.sql("SELECT category, MAX(price) FROM self GROUP BY category ORDER BY category")` | 1,880 | 43 | 98% | 0.75 | 0.18 | 4.1× |

</details>

<details>
<summary><b>Joins, and putting tables together</b> (23)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `df.join(dim, on="key_high")` | 3,602 | 213 | 94% | 2.34 | 1.14 | 2.1× |
| `df.join(dim, on="key_high", how="left")` | 2,901 | 216 | 93% | 2.05 | 1.20 | 1.7× |
| `df.join(dim, on="key_high", how="right")` | 4,226 | 670 | 84% | 3.15 | 2.93 | 1.1× |
| `df.join(dim, on="key_high", how="full")` | 4,212 | 800 | 81% | 3.94 | 2.03 | 1.9× |
| `df.join(dim, on="key_high", how="semi")` | 3,345 | 186 | 94% | 1.79 | 0.91 | 2.0× |
| `df.join(dim, on="key_high", how="anti")` | 2,355 | 170 | 93% | 1.09 | 0.77 | 1.4× |
| `df.head(10_000).join(dim.head(1_000), how="cross")` | 2,909 | 104 | 96% | 0.99 | 0.18 | 5.4× |
| `df.join(df.group_by("user").len(), on="user")` | 4,411 | 504 | 89% | 4.33 | 2.53 | 1.7× |
| `df.join_asof(df.gather_every(10).select("ts", last="price"), on="ts")` | 2,261 | 447 | 80% | 1.58 | 2.05 | **0.8×** |
| `df.join_asof(df.gather_every(10).select("ts", "key_low", last="price"), on="ts", by="key_low")` | 2,310 | 450 | 81% | 1.89 | 2.43 | **0.8×** |
| `df.join_where(pl.DataFrame({"low": [0, 90], "high": [10, 100]}), pl.col("qty") >= pl.col("low"), pl.col("qty") < pl.col("high"))` | 3,646 | 955 | **74%** | 5.40 | 2.35 | 2.3× |
| `df.update(dim.select("key_high", price="weight"), on="key_high")` | 3,930 | 204 | 95% | 2.12 | 1.15 | 1.8× |
| `df.merge_sorted(df.gather_every(3), key="id")` | 4,666 | 911 | 80% | 3.45 | 3.10 | 1.1× |
| `df.vstack(df)` | 1,889 | 112 | 94% | 1.48 | 1.39 | 1.1× |
| `df.head(df.height // 2).extend(df.tail(df.height // 2))` | 2,622 | 135 | 95% | 1.33 | 0.81 | 1.6× |
| `pl.concat([df, df])` | 1,884 | 108 | 94% | 1.47 | 1.37 | 1.1× |
| `pl.concat([df, dim], how="diagonal")` | 1,963 | 148 | 92% | 1.31 | 0.89 | 1.5× |
| `pl.concat([df, dim], how="diagonal_relaxed")` | 1,967 | 149 | 92% | 1.28 | 0.89 | 1.4× |
| `pl.concat([df, df.select(double=pl.col("qty") * 2)], how="horizontal")` | 1,971 | 182 | 91% | 1.09 | 0.94 | 1.2× |
| `pl.concat([df.select("key_high", "price").unique("key_high", keep="first"), dim], how="align")` | 2,868 | 369 | 87% | 2.42 | 1.05 | 2.3× |
| `pl.union([df, df])` | 1,886 | 110 | 94% | 1.45 | 1.40 | 1.0× |
| `pl.merge_sorted([df, df.gather_every(3)], key="id")` | 4,666 | 910 | 81% | 3.44 | 3.17 | 1.1× |
| `pl.align_frames(df.select("id", "price"), df.gather_every(3).select("id", "qty"), on="id")` | 4,141 | 1,551 | **63%** | 3.54 | 3.19 | 1.1× |

</details>

<details>
<summary><b>Groups: methods of <code>group_by</code></b> (24)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `df.group_by("key_low").agg(pl.col("price").mean(), pl.col("qty").sum(), pl.len())` | 1,877 | 37 | 98% | 0.68 | 0.19 | 3.7× |
| `df.group_by("category").agg(pl.col("price").mean(), pl.col("qty").sum(), pl.len())` | 1,882 | 53 | 97% | 0.73 | 0.21 | 3.5× |
| `df.group_by("key_low", "category").agg(pl.col("price").mean(), pl.len())` | 4,347 | 272 | 94% | 1.38 | 0.50 | 2.8× |
| `df.group_by("user").agg(pl.col("price").mean(), pl.len())` | 4,494 | 224 | 95% | 2.58 | 1.03 | 2.5× |
| `df.group_by("key_low").all()` | 4,778 | 788 | 84% | 2.81 | 2.70 | 1.0× |
| `df.group_by("key_low").first()` | 3,359 | 80 | 98% | 0.75 | 0.58 | 1.3× |
| `df.group_by("key_low").last()` | 1,895 | 81 | 96% | 0.81 | 0.61 | 1.3× |
| `df.group_by("key_low").head(2)` | 3,366 | 54 | 98% | 0.92 | 0.49 | 1.9× |
| `df.group_by("key_low").tail(2)` | 3,365 | 63 | 98% | 0.90 | 0.50 | 1.8× |
| `df.group_by("key_low").len()` | 3,374 | 24 | 99% | 0.65 | 0.09 | 7.0× |
| `df.select("key_low", "price", "qty").group_by("key_low").sum()` | 1,874 | 36 | 98% | 0.68 | 0.19 | 3.5× |
| `df.select("key_low", "price", "qty").group_by("key_low").mean()` | 2,306 | 37 | 98% | 0.65 | 0.18 | 3.6× |
| `df.select("key_low", "price", "qty").group_by("key_low").median()` | 2,303 | 126 | 95% | 0.90 | 0.32 | 2.8× |
| `df.select("key_low", "price", "qty").group_by("key_low").quantile(0.9)` | 2,306 | 127 | 94% | 0.95 | 0.34 | 2.7× |
| `df.group_by("key_low").min()` | 1,894 | 77 | 96% | 0.82 | 0.65 | 1.3× |
| `df.group_by("key_low").max()` | 1,897 | 79 | 96% | 0.78 | 0.62 | 1.3× |
| `df.group_by("key_low").n_unique()` | 3,373 | 581 | 83% | 2.00 | 1.85 | 1.1× |
| `df.group_by("key_high").having(pl.len() > 6).agg(pl.col("price").sum())` | 3,806 | 141 | 96% | 1.64 | 0.53 | 3.1× |
| `df.group_by("key_low").map_groups(lambda group: group.head(1))` | 3,648 | 440 | 88% | 5.08 | 1.09 | 4.6× |
| `[(key, group["qty"].sum()) for (key,), group in df.group_by("category", maintain_order=True)]` | 3,863 | 146 | 96% | 1.70 | 0.40 | 4.3× |
| `df.group_by("key_low", maintain_order=True).agg(pl.col("price").max())` | 3,365 | 39 | 99% | 0.66 | 0.19 | 3.5× |
| `df.group_by_dynamic("ts", every="1h").agg(pl.col("price").max())` | 3,239 | 36 | 99% | 0.85 | 0.21 | 4.0× |
| `df.group_by_dynamic("ts", every="1d", group_by="category").agg(pl.col("price").max())` | 6,322 | 340 | 95% | 6.67 | 0.65 | 10.2× |
| `df.rolling("ts", period="1m").agg(pl.col("price").max())` | 3,547 | 157 | 96% | 1.83 | 0.77 | 2.4× |

</details>

<details>
<summary><b>Statistics of 500 groups, <code>df.group_by("key_low").agg(…)</code></b> (46)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").sum()` | 1,876 | 34 | 98% | 0.67 | 0.16 | 4.2× |
| `pl.col("price").mean()` | 1,873 | 34 | 98% | 0.63 | 0.16 | 3.9× |
| `pl.col("price").median()` | 3,366 | 97 | 97% | 0.95 | 0.27 | 3.5× |
| `pl.col("price").min()` | 3,362 | 36 | 99% | 0.68 | 0.16 | 4.1× |
| `pl.col("price").max()` | 1,873 | 36 | 98% | 0.63 | 0.16 | 3.9× |
| `pl.col("price").std()` | 3,370 | 35 | 99% | 0.93 | 0.16 | 5.8× |
| `pl.col("price").var()` | 3,368 | 35 | 99% | 0.93 | 0.17 | 5.4× |
| `pl.col("price").quantile(0.9)` | 3,368 | 97 | 97% | 0.95 | 0.27 | 3.5× |
| `pl.col("price").skew()` | 3,368 | 35 | 99% | 1.00 | 0.16 | 6.1× |
| `pl.col("price").kurtosis()` | 3,364 | 34 | 99% | 1.08 | 0.17 | 6.2× |
| `pl.col("price").product()` | 3,506 | 97 | 97% | 1.12 | 0.27 | 4.2× |
| `pl.col("price").count()` | 3,365 | 37 | 99% | 0.87 | 0.15 | 5.7× |
| `pl.col("price").null_count()` | 3,364 | 37 | 99% | 0.92 | 0.15 | 6.1× |
| `pl.col("price").has_nulls()` | 3,369 | 35 | 99% | 0.85 | 0.16 | 5.2× |
| `pl.col("price").n_unique()` | 3,366 | 144 | 96% | 1.20 | 0.42 | 2.9× |
| `pl.col("price").approx_n_unique()` | 3,505 | 96 | 97% | 1.14 | 0.29 | 3.9× |
| `pl.col("price").first()` | 1,871 | 33 | 98% | 0.63 | 0.16 | 4.1× |
| `pl.col("price").last()` | 1,872 | 34 | 98% | 0.63 | 0.17 | 3.8× |
| `pl.col("price").arg_min()` | 3,367 | 94 | 97% | 0.95 | 0.27 | 3.6× |
| `pl.col("price").arg_max()` | 3,364 | 95 | 97% | 0.94 | 0.27 | 3.4× |
| `pl.col("price").min_by("id")` | 3,368 | 47 | 99% | 0.92 | 0.21 | 4.3× |
| `pl.col("price").max_by("id")` | 3,370 | 52 | 98% | 0.90 | 0.25 | 3.7× |
| `pl.col("price").sort_by("ts").last()` | 3,363 | 45 | 99% | 0.93 | 0.26 | 3.6× |
| `pl.col("price").top_k(3)` | 3,513 | 97 | 97% | 1.17 | 0.31 | 3.7× |
| `pl.col("price").bottom_k(3)` | 3,506 | 97 | 97% | 1.15 | 0.31 | 3.7× |
| `pl.col("price").head(3)` | 3,368 | 31 | 99% | 0.85 | 0.14 | 6.0× |
| `pl.col("price").tail(3)` | 3,372 | 33 | 99% | 0.88 | 0.15 | 6.0× |
| `pl.col("price").implode()` | 3,650 | 176 | 95% | 1.20 | 0.42 | 2.8× |
| `pl.col("price").sort()` | 3,685 | 170 | 95% | 1.54 | 0.56 | 2.7× |
| `pl.col("price").cum_sum()` | 3,935 | 203 | 95% | 1.33 | 0.47 | 2.8× |
| `pl.col("price").rank()` | 3,871 | 181 | 95% | 1.87 | 0.70 | 2.7× |
| `pl.col("price").filter(pl.col("qty") > 50).sum()` | 1,877 | 87 | 95% | 0.69 | 0.19 | 3.7× |
| `(pl.col("price") * pl.col("qty")).sum()` | 3,658 | 36 | 99% | 1.18 | 0.18 | 6.7× |
| `(pl.col("qty") > 98).any()` | 3,365 | 28 | 99% | 0.90 | 0.11 | 8.0× |
| `(pl.col("qty") > 1).all()` | 3,371 | 27 | 99% | 0.88 | 0.11 | 8.1× |
| `pl.col("qty").mode().min()` | 3,426 | 71 | 98% | 1.03 | 0.22 | 4.7× |
| `pl.col("qty").entropy()` | 3,435 | 36 | 99% | 1.07 | 0.15 | 7.3× |
| `pl.col("qty").bitwise_and()` | 3,366 | 29 | 99% | 0.91 | 0.12 | 7.7× |
| `pl.col("qty").bitwise_or()` | 3,365 | 28 | 99% | 0.95 | 0.10 | 9.5× |
| `pl.col("qty").bitwise_xor()` | 3,368 | 29 | 99% | 0.93 | 0.11 | 8.3× |
| `pl.corr("price", "qty")` | 3,789 | 130 | 97% | 1.44 | 0.34 | 4.2× |
| `pl.cov("price", "qty")` | 3,791 | 131 | 97% | 1.44 | 0.34 | 4.2× |
| `pl.col("category").n_unique()` | 3,367 | 193 | 94% | 1.02 | 0.37 | 2.8× |
| `pl.col("category").max()` | 3,363 | 37 | 99% | 0.69 | 0.13 | 5.4× |
| `pl.col("category").first()` | 1,878 | 36 | 98% | 0.66 | 0.12 | 5.7× |
| `pl.len()` | 3,360 | 23 | 99% | 0.67 | 0.09 | 7.2× |

</details>

<details>
<summary><b>Statistics of 5 million groups, <code>df.group_by("key_high").agg(…)</code></b> (46)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").sum()` | 3,830 | 153 | 96% | 1.60 | 0.54 | 2.9× |
| `pl.col("price").mean()` | 3,837 | 160 | 96% | 1.56 | 0.55 | 2.8× |
| `pl.col("price").median()` | 3,791 | 147 | 96% | 1.76 | 0.62 | 2.8× |
| `pl.col("price").min()` | 3,784 | 145 | 96% | 1.57 | 0.54 | 2.9× |
| `pl.col("price").max()` | 3,830 | 147 | 96% | 1.60 | 0.54 | 3.0× |
| `pl.col("price").std()` | 3,813 | 154 | 96% | 1.57 | 0.56 | 2.8× |
| `pl.col("price").var()` | 3,813 | 161 | 96% | 1.52 | 0.56 | 2.7× |
| `pl.col("price").quantile(0.9)` | 3,833 | 148 | 96% | 1.74 | 0.60 | 2.9× |
| `pl.col("price").skew()` | 3,789 | 155 | 96% | 1.84 | 0.63 | 2.9× |
| `pl.col("price").kurtosis()` | 3,785 | 156 | 96% | 1.72 | 0.62 | 2.7× |
| `pl.col("price").product()` | 5,442 | 168 | 97% | 4.39 | 1.69 | 2.6× |
| `pl.col("price").count()` | 3,782 | 155 | 96% | 1.57 | 0.54 | 2.9× |
| `pl.col("price").null_count()` | 3,784 | 157 | 96% | 1.60 | 0.51 | 3.2× |
| `pl.col("price").has_nulls()` | 3,830 | 153 | 96% | 1.63 | 0.51 | 3.2× |
| `pl.col("price").n_unique()` | 3,854 | 154 | 96% | 1.84 | 0.58 | 3.2× |
| `pl.col("price").approx_n_unique()` | 5,414 | 148 | 97% | 56.53 | 2.11 | 26.8× |
| `pl.col("price").first()` | 3,829 | 152 | 96% | 1.73 | 0.55 | 3.1× |
| `pl.col("price").last()` | 3,831 | 151 | 96% | 1.64 | 0.54 | 3.0× |
| `pl.col("price").arg_min()` | 3,832 | 154 | 96% | 1.67 | 0.57 | 2.9× |
| `pl.col("price").arg_max()` | 3,840 | 150 | 96% | 1.66 | 0.57 | 2.9× |
| `pl.col("price").min_by("id")` | 3,779 | 200 | 95% | 1.86 | 0.68 | 2.7× |
| `pl.col("price").max_by("id")` | 3,786 | 202 | 95% | 1.81 | 0.74 | 2.4× |
| `pl.col("price").sort_by("ts").last()` | 3,835 | 253 | 93% | 1.89 | 0.76 | 2.5× |
| `pl.col("price").top_k(3)` | 3,836 | 253 | 93% | 8.67 | 2.55 | 3.4× |
| `pl.col("price").bottom_k(3)` | 3,794 | 246 | 94% | 8.69 | 2.44 | 3.6× |
| `pl.col("price").head(3)` | 3,835 | 227 | 94% | 2.02 | 0.69 | 2.9× |
| `pl.col("price").tail(3)` | 3,810 | 231 | 94% | 2.08 | 0.68 | 3.1× |
| `pl.col("price").implode()` | 3,896 | 227 | 94% | 1.96 | 0.70 | 2.8× |
| `pl.col("price").sort()` | 3,879 | 234 | 94% | 2.91 | 1.32 | 2.2× |
| `pl.col("price").cum_sum()` | 5,784 | 262 | 95% | 4.50 | 1.55 | 2.9× |
| `pl.col("price").rank()` | 5,738 | 229 | 96% | 5.70 | 2.93 | 1.9× |
| `pl.col("price").filter(pl.col("qty") > 50).sum()` | 3,852 | 191 | 95% | 1.68 | 0.69 | 2.5× |
| `(pl.col("price") * pl.col("qty")).sum()` | 4,114 | 191 | 95% | 1.71 | 0.57 | 3.0× |
| `(pl.col("qty") > 98).any()` | 3,836 | 122 | 97% | 1.62 | 0.41 | 4.0× |
| `(pl.col("qty") > 1).all()` | 3,759 | 118 | 97% | 1.62 | 0.39 | 4.1× |
| `pl.col("qty").mode().min()` | 5,461 | 129 | 98% | 5.37 | 1.97 | 2.7× |
| `pl.col("qty").entropy()` | 5,364 | 141 | 97% | 4.15 | 1.79 | 2.3× |
| `pl.col("qty").bitwise_and()` | 3,782 | 137 | 96% | 2.05 | 0.70 | 2.9× |
| `pl.col("qty").bitwise_or()` | 3,816 | 136 | 96% | 2.16 | 0.67 | 3.2× |
| `pl.col("qty").bitwise_xor()` | 3,839 | 133 | 97% | 2.05 | 0.67 | 3.1× |
| `pl.corr("price", "qty")` | 4,026 | 201 | 95% | 6.23 | 1.74 | 3.6× |
| `pl.cov("price", "qty")` | 3,999 | 206 | 95% | 6.20 | 1.71 | 3.6× |
| `pl.col("category").n_unique()` | 3,826 | 167 | 96% | 1.78 | 0.62 | 2.9× |
| `pl.col("category").max()` | 3,797 | 155 | 96% | 1.74 | 0.61 | 2.8× |
| `pl.col("category").first()` | 3,851 | 163 | 96% | 1.56 | 0.54 | 2.9× |
| `pl.len()` | 3,838 | 123 | 97% | 1.59 | 0.30 | 5.4× |

</details>

<details>
<summary><b>Window functions, <code>df.select(…)</code></b> (17)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").sum().over("key_low")` | 2,152 | 89 | 96% | 0.97 | 0.29 | 3.3× |
| `pl.col("price").mean().over("key_low")` | 2,152 | 87 | 96% | 0.95 | 0.28 | 3.4× |
| `pl.col("price").median().over("key_low")` | 2,151 | 158 | 93% | 0.95 | 0.54 | 1.8× |
| `pl.col("price").max().over("key_low")` | 2,152 | 88 | 96% | 0.87 | 0.29 | 3.1× |
| `pl.col("price").max().over("key_high")` | 2,681 | 490 | 82% | 1.51 | 0.75 | 2.0× |
| `pl.col("price").max().over("user")` | 3,099 | 512 | 83% | 1.96 | 1.47 | 1.3× |
| `pl.col("price").max().over("key_low", "category")` | 3,201 | 323 | 90% | 1.35 | 0.66 | 2.0× |
| `pl.col("price").first().over("key_low", order_by="id")` | 2,235 | 220 | 90% | 1.09 | 0.72 | 1.5× |
| `pl.col("price").rank().over("key_low")` | 2,596 | 185 | 93% | 2.12 | 1.24 | 1.7× |
| `pl.col("price").cum_sum().over("key_low")` | 2,582 | 235 | 91% | 1.54 | 0.76 | 2.0× |
| `pl.col("price").shift(1).over("key_low")` | 2,581 | 183 | 93% | 1.49 | 0.64 | 2.3× |
| `pl.col("price").diff().over("key_high")` | 2,680 | 283 | 89% | 12.07 | 3.92 | 3.1× |
| `pl.col("price").rolling_mean(10).over("key_low")` | 2,654 | 247 | 91% | 1.57 | 0.86 | 1.8× |
| `pl.col("price").n_unique().over("key_low")` | 2,152 | 155 | 93% | 1.32 | 0.51 | 2.6× |
| `pl.col("price").fill_null(strategy="forward").over("key_low")` | 2,578 | 168 | 93% | 1.38 | 0.53 | 2.6× |
| `pl.col("price") / pl.col("price").sum().over("key_low")` | 2,270 | 222 | 90% | 1.03 | 0.29 | 3.6× |
| `pl.len().over("key_low")` | 2,076 | 65 | 97% | 0.78 | 0.14 | 5.5× |

</details>

<details>
<summary><b>Expressions: arithmetic, <code>df.select(…)</code></b> (47)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price") + pl.col("qty")` | 2,027 | 36 | 98% | 0.67 | 0.17 | 3.9× |
| `pl.col("price") - pl.col("qty")` | 2,029 | 36 | 98% | 0.65 | 0.16 | 4.0× |
| `pl.col("price") * pl.col("qty")` | 2,025 | 36 | 98% | 0.65 | 0.16 | 4.1× |
| `pl.col("price") / pl.col("qty")` | 2,035 | 37 | 98% | 0.67 | 0.17 | 3.9× |
| `pl.col("price") // pl.col("qty")` | 2,032 | 37 | 98% | 0.67 | 0.17 | 3.8× |
| `pl.col("price").truncdiv(pl.col("qty"))` | 2,037 | 38 | 98% | 0.66 | 0.17 | 3.9× |
| `pl.col("id") % pl.col("qty")` | 2,038 | 36 | 98% | 0.68 | 0.16 | 4.2× |
| `pl.col("price") ** 2` | 2,025 | 36 | 98% | 0.67 | 0.16 | 4.2× |
| `-pl.col("price")` | 2,028 | 34 | 98% | 0.66 | 0.15 | 4.4× |
| `pl.col("price").abs()` | 2,030 | 34 | 98% | 0.66 | 0.16 | 4.3× |
| `pl.col("price").sign()` | 2,026 | 33 | 98% | 0.68 | 0.14 | 4.9× |
| `pl.col("price").sqrt()` | 2,031 | 33 | 98% | 0.69 | 0.16 | 4.2× |
| `pl.col("price").cbrt()` | 2,025 | 29 | 99% | 0.75 | 0.24 | 3.2× |
| `pl.col("qty").exp()` | 2,026 | 27 | 99% | 0.69 | 0.13 | 5.5× |
| `pl.col("price").log()` | 2,023 | 32 | 98% | 0.70 | 0.19 | 3.8× |
| `pl.col("price").log10()` | 2,028 | 32 | 98% | 0.69 | 0.18 | 3.9× |
| `pl.col("price").log1p()` | 2,030 | 33 | 98% | 0.73 | 0.22 | 3.4× |
| `pl.col("qty").x_log_y(pl.col("price"))` | 2,033 | 40 | 98% | 0.70 | 0.17 | 4.0× |
| `pl.col("price").round(1)` | 2,027 | 33 | 98% | 0.67 | 0.16 | 4.2× |
| `pl.col("price").round_sig_figs(2)` | 2,022 | 28 | 99% | 0.80 | 0.29 | 2.8× |
| `pl.col("price").floor()` | 2,028 | 33 | 98% | 0.65 | 0.15 | 4.3× |
| `pl.col("price").ceil()` | 2,022 | 35 | 98% | 0.66 | 0.16 | 4.2× |
| `pl.col("price").truncate(1)` | 2,026 | 33 | 98% | 0.66 | 0.16 | 4.2× |
| `pl.col("price").clip(1, 50)` | 2,033 | 35 | 98% | 0.68 | 0.16 | 4.1× |
| `pl.col("price").sin()` | 2,022 | 29 | 99% | 0.75 | 0.25 | 3.0× |
| `pl.col("price").cos()` | 2,024 | 29 | 99% | 0.77 | 0.26 | 3.0× |
| `pl.col("price").tan()` | 2,023 | 29 | 99% | 0.84 | 0.30 | 2.8× |
| `pl.col("price").cot()` | 2,022 | 28 | 99% | 0.81 | 0.29 | 2.8× |
| `(pl.col("qty") / 100).arcsin()` | 2,042 | 30 | 99% | 0.76 | 0.20 | 3.9× |
| `(pl.col("qty") / 100).arccos()` | 2,041 | 29 | 99% | 0.79 | 0.18 | 4.3× |
| `pl.col("price").arctan()` | 2,026 | 30 | 99% | 0.77 | 0.22 | 3.4× |
| `(pl.col("qty") / 100).sinh()` | 2,038 | 30 | 99% | 0.80 | 0.18 | 4.4× |
| `(pl.col("qty") / 100).cosh()` | 2,040 | 30 | 99% | 0.81 | 0.17 | 4.7× |
| `pl.col("price").tanh()` | 2,028 | 28 | 99% | 0.82 | 0.25 | 3.4× |
| `pl.col("price").arcsinh()` | 2,026 | 30 | 99% | 0.78 | 0.23 | 3.4× |
| `pl.col("qty").arccosh()` | 2,035 | 30 | 99% | 0.75 | 0.16 | 4.7× |
| `(pl.col("qty") / 100).arctanh()` | 2,040 | 29 | 99% | 0.82 | 0.21 | 3.8× |
| `pl.col("price").degrees()` | 2,027 | 31 | 98% | 0.68 | 0.15 | 4.7× |
| `pl.col("price").radians()` | 2,028 | 34 | 98% | 0.74 | 0.18 | 4.1× |
| `(pl.col("qty") / 100).erf()` | 2,039 | 31 | 98% | 0.76 | 0.13 | 5.7× |
| `(pl.col("qty") / 100).erfc()` | 2,037 | 30 | 99% | 0.75 | 0.14 | 5.3× |
| `pl.col("id").bitwise_count_ones()` | 1,950 | 26 | 99% | 0.67 | 0.14 | 4.7× |
| `pl.col("id").bitwise_count_zeros()` | 1,957 | 24 | 99% | 0.66 | 0.15 | 4.3× |
| `pl.col("id").bitwise_leading_ones()` | 1,948 | 26 | 99% | 0.67 | 0.16 | 4.1× |
| `pl.col("id").bitwise_leading_zeros()` | 1,952 | 25 | 99% | 0.67 | 0.16 | 4.2× |
| `pl.col("id").bitwise_trailing_ones()` | 1,952 | 25 | 99% | 0.67 | 0.14 | 4.8× |
| `pl.col("id").bitwise_trailing_zeros()` | 1,954 | 26 | 99% | 0.66 | 0.15 | 4.5× |

</details>

<details>
<summary><b>Expressions: comparisons and conditions, <code>df.select(…)</code></b> (27)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("qty") == 50` | 1,877 | 15 | 99% | 0.62 | 0.07 | 8.8× |
| `pl.col("qty") != 50` | 1,875 | 15 | 99% | 0.64 | 0.06 | 10.9× |
| `pl.col("price") < 50` | 1,877 | 21 | 99% | 0.63 | 0.15 | 4.2× |
| `pl.col("price") <= 50` | 1,871 | 21 | 99% | 0.63 | 0.15 | 4.0× |
| `pl.col("price") > 50` | 1,876 | 22 | 99% | 0.71 | 0.16 | 4.3× |
| `pl.col("price") >= 50` | 1,874 | 22 | 99% | 0.70 | 0.14 | 4.9× |
| `pl.col("price").eq_missing(pl.col("qty"))` | 1,881 | 24 | 99% | 0.69 | 0.15 | 4.6× |
| `pl.col("price").ne_missing(pl.col("qty"))` | 1,882 | 25 | 99% | 0.65 | 0.16 | 4.0× |
| `(pl.col("price") > 50) & (pl.col("qty") > 50)` | 1,883 | 25 | 99% | 0.63 | 0.17 | 3.7× |
| `(pl.col("price") > 50) \| (pl.col("qty") > 50)` | 1,880 | 25 | 99% | 0.63 | 0.16 | 4.0× |
| `(pl.col("price") > 50) ^ (pl.col("qty") > 50)` | 1,873 | 24 | 99% | 0.65 | 0.15 | 4.2× |
| `~(pl.col("price") > 50)` | 1,876 | 21 | 99% | 0.69 | 0.15 | 4.5× |
| `pl.col("price").is_between(10, 50)` | 1,878 | 22 | 99% | 0.65 | 0.15 | 4.4× |
| `pl.col("price").is_close(pl.col("qty"), abs_tol=0.5)` | 1,879 | 24 | 99% | 0.71 | 0.20 | 3.6× |
| `pl.col("key_low").is_in([1, 2, 3])` | 1,878 | 16 | 99% | 0.63 | 0.07 | 9.5× |
| `pl.col("category").is_in(["category_1", "category_2"])` | 1,881 | 18 | 99% | 0.64 | 0.09 | 7.1× |
| `pl.col("price").is_null()` | 1,878 | 21 | 99% | 0.63 | 0.13 | 4.9× |
| `pl.col("price").is_not_null()` | 1,871 | 21 | 99% | 0.61 | 0.13 | 4.6× |
| `pl.col("price").is_nan()` | 1,872 | 21 | 99% | 0.64 | 0.15 | 4.2× |
| `pl.col("price").is_not_nan()` | 1,878 | 23 | 99% | 0.64 | 0.14 | 4.6× |
| `pl.col("price").is_finite()` | 1,873 | 21 | 99% | 0.65 | 0.16 | 4.0× |
| `pl.col("price").is_infinite()` | 1,876 | 23 | 99% | 0.63 | 0.15 | 4.1× |
| `pl.col("user").is_duplicated()` | 2,106 | 190 | 91% | 4.54 | 0.92 | 4.9× |
| `pl.col("user").is_unique()` | 2,106 | 188 | 91% | 4.44 | 1.02 | 4.4× |
| `pl.col("user").is_first_distinct()` | 2,017 | 190 | 91% | 3.82 | 0.92 | 4.1× |
| `pl.col("user").is_last_distinct()` | 2,316 | 190 | 92% | 3.99 | 0.93 | 4.3× |
| `pl.when(pl.col("price") > 50).then("price").otherwise("qty")` | 2,044 | 39 | 98% | 0.70 | 0.19 | 3.7× |

</details>

<details>
<summary><b>Expressions: statistics of a column, <code>df.select(…)</code></b> (48)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").sum()` | 1,873 | 19 | 99% | 0.62 | 0.12 | 5.1× |
| `pl.col("price").mean()` | 1,871 | 19 | 99% | 0.63 | 0.11 | 5.6× |
| `pl.col("price").median()` | 1,893 | 56 | 97% | 0.63 | 0.12 | 5.2× |
| `pl.col("price").min()` | 1,876 | 22 | 99% | 0.62 | 0.11 | 5.9× |
| `pl.col("user").min()` | 1,874 | 43 | 98% | 0.64 | 0.20 | 3.2× |
| `pl.col("price").max()` | 1,875 | 22 | 99% | 0.61 | 0.11 | 5.4× |
| `pl.col("user").max()` | 1,874 | 40 | 98% | 0.62 | 0.19 | 3.3× |
| `pl.col("price").std()` | 1,869 | 19 | 99% | 0.63 | 0.12 | 5.1× |
| `pl.col("price").var()` | 1,871 | 20 | 99% | 0.63 | 0.12 | 5.4× |
| `pl.col("price").quantile(0.9)` | 1,891 | 55 | 97% | 0.61 | 0.12 | 4.9× |
| `pl.col("price").approx_quantile(0.9)` | 2,164 | 25 | 99% | 0.88 | 0.30 | 2.9× |
| `pl.col("price").skew()` | 1,873 | 20 | 99% | 0.69 | 0.13 | 5.2× |
| `pl.col("price").kurtosis()` | 1,872 | 20 | 99% | 0.71 | 0.13 | 5.4× |
| `pl.col("price").product()` | 1,873 | 30 | 98% | 0.65 | 0.18 | 3.7× |
| `pl.col("qty").entropy()` | 2,168 | 27 | 99% | 0.90 | 0.10 | 8.8× |
| `pl.col("price").count()` | 1,874 | 18 | 99% | 0.62 | 0.11 | 5.4× |
| `pl.col("price").len()` | 1,869 | 6 | 100% | 0.60 | 0.01 | 64.6× |
| `pl.col("price").null_count()` | 1,874 | 20 | 99% | 0.61 | 0.10 | 6.1× |
| `pl.col("price").has_nulls()` | 1,869 | 21 | 99% | 0.64 | 0.10 | 6.5× |
| `pl.col("price").is_empty()` | 1,872 | 21 | 99% | 0.62 | 0.11 | 5.8× |
| `pl.col("ts").is_sorted()` | 1,873 | 24 | 99% | 0.63 | 0.11 | 5.9× |
| `pl.col("price").n_unique()` | 2,022 | 42 | 98% | 0.93 | 0.19 | 5.0× |
| `pl.col("key_high").n_unique()` | 2,022 | 113 | 94% | 1.06 | 0.28 | 3.7× |
| `pl.col("user").n_unique()` | 2,012 | 174 | 91% | 3.46 | 0.69 | 5.0× |
| `pl.col("user").approx_n_unique()` | 1,872 | 62 | 97% | 0.75 | 0.30 | 2.5× |
| `pl.col("price").nan_min()` | 1,870 | 22 | 99% | 0.64 | 0.12 | 5.3× |
| `pl.col("price").nan_max()` | 1,870 | 21 | 99% | 0.67 | 0.11 | 5.9× |
| `pl.col("id").min_by("price")` | 1,872 | 27 | 99% | 0.62 | 0.18 | 3.4× |
| `pl.col("id").max_by("price")` | 1,872 | 25 | 99% | 0.63 | 0.18 | 3.5× |
| `pl.col("price").arg_min()` | 1,872 | 23 | 99% | 0.64 | 0.11 | 5.7× |
| `pl.col("price").arg_max()` | 1,869 | 24 | 99% | 0.62 | 0.12 | 5.2× |
| `pl.col("price").first()` | 1,871 | 8 | 100% | 0.60 | 0.01 | 70.8× |
| `pl.col("price").last()` | 1,869 | 7 | 100% | 0.60 | 0.01 | 52.7× |
| `pl.col("price").max().item()` | 1,870 | 20 | 99% | 0.66 | 0.11 | 5.9× |
| `pl.col("key_low").mode()` | 1,998 | 27 | 99% | 0.74 | 0.11 | 7.1× |
| `(pl.col("qty") > 98).any()` | 1,873 | 13 | 99% | 0.61 | 0.04 | 17.2× |
| `(pl.col("qty") > 0).all()` | 1,876 | 13 | 99% | 0.60 | 0.04 | 16.8× |
| `pl.col("qty").bitwise_and()` | 1,873 | 12 | 99% | 0.62 | 0.03 | 18.6× |
| `pl.col("qty").bitwise_or()` | 1,867 | 12 | 99% | 0.60 | 0.03 | 17.8× |
| `pl.col("qty").bitwise_xor()` | 1,872 | 12 | 99% | 0.62 | 0.04 | 15.5× |
| `pl.col("price").dot(pl.col("qty"))` | 2,028 | 24 | 99% | 0.70 | 0.12 | 6.0× |
| `pl.col("id").index_of(1000)` | 1,874 | 22 | 99% | 0.59 | 0.12 | 4.9× |
| `pl.col("id").search_sorted(1000)` | 1,872 | 170 | 91% | 0.60 | 0.12 | 5.1× |
| `pl.col("price").hist(bin_count=20)` | 1,870 | 171 | 91% | 0.74 | 0.26 | 2.8× |
| `pl.col("price").implode()` | 2,178 | 368 | 83% | 0.71 | 0.25 | 2.8× |
| `pl.corr("price", "qty")` | 2,022 | 26 | 99% | 0.72 | 0.12 | 5.8× |
| `pl.corr("price", "qty", method="spearman")` | 3,289 | 300 | 91% | 3.51 | 0.96 | 3.6× |
| `pl.cov("price", "qty")` | 2,023 | 27 | 99% | 0.75 | 0.13 | 5.6× |

</details>

<details>
<summary><b>Expressions: order and selection, <code>df.select(…)</code></b> (38)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").sort()` | 2,022 | 59 | 97% | 0.86 | 0.22 | 4.0× |
| `pl.col("user").sort()` | 2,470 | 336 | 86% | 3.70 | 1.31 | 2.8× |
| `pl.col("price").sort_by("key_high", "id")` | 3,493 | 231 | 93% | 3.12 | 0.99 | 3.2× |
| `pl.col("price").arg_sort()` | 2,471 | 174 | 93% | 1.60 | 0.57 | 2.8× |
| `pl.col("price").rank()` | 2,398 | 193 | 92% | 3.04 | 0.73 | 4.1× |
| `pl.col("price").rank("dense")` | 2,399 | 190 | 92% | 2.97 | 0.74 | 4.0× |
| `pl.col("price").top_k(100)` | 2,162 | 23 | 99% | 0.77 | 0.12 | 6.2× |
| `pl.col("price").bottom_k(100)` | 2,167 | 23 | 99% | 0.75 | 0.14 | 5.5× |
| `pl.col("id").top_k_by(["price", "id"], 100)` | 3,106 | 117 | 96% | 1.46 | 0.34 | 4.3× |
| `pl.col("id").bottom_k_by(["price", "id"], 100)` | 3,102 | 116 | 96% | 1.48 | 0.37 | 4.0× |
| `pl.col("key_high").unique()` | 2,048 | 117 | 94% | 0.95 | 0.37 | 2.6× |
| `pl.col("user").unique()` | 2,094 | 282 | 87% | 3.63 | 0.82 | 4.4× |
| `pl.col("user").unique(maintain_order=True)` | 2,031 | 223 | 89% | 3.51 | 0.91 | 3.8× |
| `pl.col("key_high").arg_unique()` | 2,017 | 138 | 93% | 1.24 | 0.37 | 3.3× |
| `pl.col("key_high").unique_counts()` | 2,198 | 138 | 94% | 3.04 | 0.42 | 7.2× |
| `pl.col("category").value_counts()` | 2,395 | 30 | 99% | 1.25 | 0.10 | 12.1× |
| `pl.col("key_high").value_counts()` | 2,332 | 124 | 95% | 2.70 | 0.36 | 7.4× |
| `pl.col("price").filter(pl.col("qty") > 50)` | 1,952 | 92 | 95% | 0.76 | 0.20 | 3.8× |
| `(pl.col("price") > 50).arg_true()` | 1,888 | 36 | 98% | 0.80 | 0.14 | 5.7× |
| `pl.col("price").head(1000)` | 1,869 | 8 | 100% | 0.68 | 0.01 | 89.6× |
| `pl.col("price").tail(1000)` | 1,874 | 7 | 100% | 0.66 | 0.01 | 44.7× |
| `pl.col("price").limit(1000)` | 1,870 | 8 | 100% | 0.61 | 0.01 | 56.4× |
| `pl.col("price").slice(1000, 1_000_000)` | 1,875 | 22 | 99% | 0.63 | 0.02 | 25.9× |
| `pl.col("price").get(1000)` | 1,873 | 21 | 99% | 0.61 | 0.03 | 22.7× |
| `pl.col("price").gather(pl.col("key_high"))` | 2,041 | 200 | 90% | 2.03 | 0.45 | 4.5× |
| `pl.col("price").gather_every(3)` | 1,947 | 76 | 96% | 0.75 | 0.15 | 4.9× |
| `pl.col("price").reverse()` | 2,018 | 89 | 96% | 0.83 | 0.30 | 2.7× |
| `pl.col("price").sample(fraction=0.1, seed=1)` | 1,959 | 151 | 92% | 0.83 | 0.21 | 4.0× |
| `pl.col("price").shuffle(seed=1)` | 2,038 | 189 | 91% | 2.43 | 0.69 | 3.5× |
| `pl.col("price").append(pl.col("qty").cast(pl.Float64))` | 2,029 | 212 | 90% | 0.73 | 0.34 | 2.2× |
| `pl.col("price").extend_constant(0.0, 1000)` | 1,869 | 72 | 96% | 0.65 | 0.23 | 2.9× |
| `pl.col("qty").repeat_by(3)` | 2,326 | 116 | 95% | 0.87 | 0.42 | 2.1× |
| `pl.col("id").reshape((-1, 4))` | 2,027 | 324 | 84% | 0.71 | 0.40 | 1.7× |
| `pl.col("qty").rle()` | 2,081 | 89 | 96% | 0.97 | 0.19 | 5.1× |
| `pl.col("qty").rle_id()` | 1,953 | 20 | 99% | 0.70 | 0.11 | 6.2× |
| `pl.col("price").peak_max()` | 2,043 | 29 | 99% | 0.80 | 0.18 | 4.5× |
| `pl.col("price").peak_min()` | 2,041 | 32 | 98% | 0.78 | 0.17 | 4.6× |
| `pl.col("qty").implode().explode()` | 1,948 | 110 | 94% | 0.66 | 0.15 | 4.4× |

</details>

<details>
<summary><b>Expressions: running and moving values, <code>df.select(…)</code></b> (39)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").cum_sum()` | 2,021 | 43 | 98% | 0.81 | 0.19 | 4.3× |
| `pl.col("price").cum_min()` | 2,023 | 45 | 98% | 0.86 | 0.20 | 4.3× |
| `pl.col("price").cum_max()` | 2,027 | 45 | 98% | 0.83 | 0.20 | 4.2× |
| `pl.col("price").cum_count()` | 1,947 | 35 | 98% | 0.67 | 0.15 | 4.5× |
| `pl.col("price").cum_prod()` | 2,027 | 43 | 98% | 0.83 | 0.20 | 4.1× |
| `pl.col("qty").head(10_000).cumulative_eval(pl.element().max())` | 1,873 | 9 | 100% | 0.61 | 0.01 | 43.5× |
| `pl.col("price").diff()` | 2,182 | 153 | 93% | 0.77 | 0.18 | 4.4× |
| `pl.col("price").pct_change()` | 2,250 | 207 | 91% | 0.85 | 0.27 | 3.1× |
| `pl.col("price").shift(1)` | 1,875 | 41 | 98% | 0.69 | 0.20 | 3.5× |
| `pl.col("price").max().rolling("ts", period="1m")` | 2,473 | 92 | 96% | 1.81 | 0.79 | 2.3× |
| `pl.col("price").rolling_sum(10, min_samples=1)` | 2,172 | 40 | 98% | 0.89 | 0.17 | 5.2× |
| `pl.col("price").rolling_mean(10, min_samples=1)` | 2,172 | 40 | 98% | 0.91 | 0.19 | 4.7× |
| `pl.col("price").rolling_median(10, min_samples=1)` | 2,113 | 39 | 98% | 5.06 | 1.36 | 3.7× |
| `pl.col("price").rolling_min(10, min_samples=1)` | 2,176 | 40 | 98% | 0.85 | 0.16 | 5.2× |
| `pl.col("price").rolling_max(10, min_samples=1)` | 2,178 | 41 | 98% | 0.84 | 0.17 | 5.0× |
| `pl.col("price").rolling_std(10, min_samples=1)` | 2,156 | 39 | 98% | 1.12 | 0.24 | 4.7× |
| `pl.col("price").rolling_var(10, min_samples=1)` | 2,162 | 41 | 98% | 1.05 | 0.23 | 4.6× |
| `pl.col("price").rolling_quantile(0.9, window_size=10, min_samples=1)` | 2,113 | 37 | 98% | 4.54 | 1.15 | 3.9× |
| `pl.col("price").rolling_skew(10, min_samples=1)` | 2,122 | 38 | 98% | 1.63 | 0.38 | 4.3× |
| `pl.col("price").rolling_kurtosis(10, min_samples=1)` | 2,140 | 40 | 98% | 1.31 | 0.28 | 4.6× |
| `pl.col("price").rolling_rank(10, min_samples=1)` | 2,113 | 38 | 98% | 5.25 | 1.34 | 3.9× |
| `pl.col("price").head(1_000_000).rolling_map(lambda s: s.max(), 10)` | 1,882 | 23 | 99% | 3.94 | 29.12 | **0.1×** |
| `pl.col("price").rolling_sum_by("ts", "1m")` | 2,275 | 205 | 91% | 1.56 | 0.64 | 2.5× |
| `pl.col("price").rolling_mean_by("ts", "1m")` | 2,277 | 197 | 91% | 1.50 | 0.61 | 2.5× |
| `pl.col("price").rolling_median_by("ts", "1m")` | 2,264 | 165 | 93% | 7.72 | 2.31 | 3.3× |
| `pl.col("price").rolling_min_by("ts", "1m")` | 2,270 | 163 | 93% | 1.76 | 0.64 | 2.8× |
| `pl.col("price").rolling_max_by("ts", "1m")` | 2,274 | 162 | 93% | 1.77 | 0.67 | 2.6× |
| `pl.col("price").rolling_std_by("ts", "1m")` | 2,273 | 205 | 91% | 1.70 | 0.66 | 2.6× |
| `pl.col("price").rolling_var_by("ts", "1m")` | 2,272 | 198 | 91% | 1.72 | 0.64 | 2.7× |
| `pl.col("price").rolling_quantile_by("ts", "1m", quantile=0.9)` | 2,264 | 163 | 93% | 7.43 | 2.12 | 3.5× |
| `pl.col("price").rolling_rank_by("ts", "1m")` | 2,266 | 164 | 93% | 8.34 | 2.44 | 3.4× |
| `pl.col("price").ewm_mean(span=10)` | 2,024 | 32 | 98% | 0.88 | 0.23 | 3.9× |
| `pl.col("price").ewm_std(span=10)` | 2,007 | 30 | 98% | 1.05 | 0.31 | 3.4× |
| `pl.col("price").ewm_var(span=10)` | 2,016 | 31 | 98% | 0.96 | 0.29 | 3.3× |
| `pl.col("price").ewm_sum(span=10)` | 2,025 | 32 | 98% | 0.86 | 0.20 | 4.2× |
| `pl.col("price").ewm_mean_by("ts", half_life="1m")` | 2,004 | 189 | 91% | 1.08 | 0.72 | 1.5× |
| `pl.col("price").ewm_sum_by("ts", half_life="1m")` | 2,002 | 198 | 90% | 1.08 | 0.73 | 1.5× |
| `pl.rolling_corr("price", "qty", window_size=10)` | 2,444 | 203 | 92% | 1.25 | 0.40 | 3.1× |
| `pl.rolling_cov("price", "qty", window_size=10)` | 2,450 | 203 | 92% | 1.15 | 0.34 | 3.4× |

</details>

<details>
<summary><b>Expressions: missing values, conversions and own functions, <code>df.select(…)</code></b> (24)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").fill_null(0)` | 2,029 | 34 | 98% | 0.66 | 0.16 | 4.1× |
| `pl.col("price").fill_null(pl.col("price").mean())` | 2,031 | 31 | 98% | 0.70 | 0.24 | 2.9× |
| `pl.col("price").fill_nan(0)` | 1,875 | 34 | 98% | 0.67 | 0.16 | 4.1× |
| `pl.col("price").forward_fill()` | 2,025 | 33 | 98% | 0.77 | 0.17 | 4.7× |
| `pl.col("price").backward_fill()` | 2,022 | 52 | 97% | 0.79 | 0.15 | 5.1× |
| `pl.col("price").interpolate()` | 2,019 | 52 | 97% | 0.77 | 0.16 | 4.9× |
| `pl.col("price").interpolate_by("ts")` | 2,171 | 160 | 93% | 0.89 | 0.44 | 2.0× |
| `pl.col("price").drop_nulls()` | 2,021 | 88 | 96% | 0.72 | 0.20 | 3.6× |
| `pl.col("price").drop_nans()` | 1,885 | 85 | 95% | 0.69 | 0.23 | 2.9× |
| `pl.col("price").cast(pl.Float32)` | 1,952 | 27 | 99% | 0.71 | 0.15 | 4.7× |
| `pl.col("id").cast(pl.String)` | 2,126 | 41 | 98% | 1.57 | 0.28 | 5.7× |
| `pl.col("category").cast(pl.Categorical)` | 1,949 | 41 | 98% | 0.87 | 0.23 | 3.7× |
| `pl.col("ts").to_physical()` | 1,873 | 29 | 98% | 0.66 | 0.17 | 3.8× |
| `pl.col("id").reinterpret(signed=False)` | 1,871 | 31 | 98% | 0.67 | 0.15 | 4.5× |
| `pl.col("key_low").replace({1: 1000, 2: 2000})` | 1,964 | 28 | 99% | 0.74 | 0.16 | 4.6× |
| `pl.col("key_low").replace_strict({1: 10, 2: 20}, default=0)` | 2,049 | 35 | 98% | 0.73 | 0.14 | 5.4× |
| `pl.col("price").cut([10, 20, 50])` | 1,897 | 28 | 99% | 0.75 | 0.28 | 2.7× |
| `pl.col("price").qcut([0.25, 0.5, 0.75])` | 2,067 | 264 | 87% | 1.37 | 0.90 | 1.5× |
| `pl.col("price").bin_intervals([10, 20, 50], labels=False)` | 1,952 | 33 | 98% | 0.68 | 0.20 | 3.4× |
| `pl.col("price").bin_quantiles(4, labels=False)` | 2,110 | 266 | 87% | 0.82 | 0.38 | 2.2× |
| `pl.col("price").bin_ranks(4, labels=False)` | 2,114 | 265 | 87% | 0.80 | 0.35 | 2.3× |
| `pl.col("user").hash()` | 2,026 | 43 | 98% | 0.72 | 0.25 | 2.9× |
| `pl.col("price").map_batches(lambda s: s * 2, return_dtype=pl.Float64)` | 2,023 | 34 | 98% | 0.71 | 0.16 | 4.6× |
| `pl.col("qty").map_elements(lambda n: n * 2 + 1, return_dtype=pl.Int64)` | 1,984 | 85 | 96% | 2.68 | 1.68 | 1.6× |

</details>

<details>
<summary><b>Text: <code>.str</code>, <code>text.select(…)</code></b> (49)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("words").str.contains("ab.c")` | 2,187 | 49 | 98% | 0.76 | 0.25 | 3.1× |
| `pl.col("words").str.contains("lemon", literal=True)` | 2,186 | 50 | 98% | 0.72 | 0.22 | 3.3× |
| `pl.col("words").str.contains_any(["lemon", "olive"])` | 2,186 | 51 | 98% | 0.75 | 0.21 | 3.5× |
| `pl.col("words").str.starts_with("lemon")` | 2,185 | 40 | 98% | 0.67 | 0.15 | 4.5× |
| `pl.col("words").str.ends_with("lemon")` | 2,187 | 43 | 98% | 0.66 | 0.17 | 4.0× |
| `pl.col("words").str.find("lemon")` | 2,225 | 48 | 98% | 0.74 | 0.21 | 3.5× |
| `pl.col("words").str.find_many(["lemon", "olive"])` | 2,269 | 60 | 97% | 0.82 | 0.28 | 3.0× |
| `pl.col("words").str.count_matches("[aeiou]")` | 2,205 | 50 | 98% | 1.39 | 0.83 | 1.7× |
| `pl.col("words").str.extract("([a-z]+)$")` | 2,339 | 64 | 97% | 0.88 | 0.34 | 2.6× |
| `pl.col("words").str.extract_all("[a-z]+")` | 3,006 | 161 | 95% | 1.67 | 1.03 | 1.6× |
| `pl.col("words").str.extract_groups("([a-z]+) ([a-z]+)")` | 2,486 | 76 | 97% | 1.07 | 0.58 | 1.8× |
| `pl.col("words").str.extract_many(["lemon", "olive"])` | 2,292 | 71 | 97% | 0.82 | 0.27 | 3.0× |
| `pl.col("words").str.replace("lemon", "lime")` | 2,538 | 84 | 97% | 0.89 | 0.33 | 2.7× |
| `pl.col("words").str.replace_all("[aeiou]", "_")` | 2,514 | 92 | 96% | 1.66 | 1.07 | 1.5× |
| `pl.col("words").str.replace_many({"lemon": "lime", "olive": "oil"})` | 2,538 | 88 | 97% | 0.89 | 0.35 | 2.6× |
| `pl.col("words").str.split(" ")` | 3,029 | 155 | 95% | 1.18 | 0.54 | 2.2× |
| `pl.col("words").str.split_exact(" ", 2)` | 2,669 | 93 | 97% | 1.03 | 0.41 | 2.5× |
| `pl.col("words").str.splitn(" ", 2)` | 2,670 | 101 | 96% | 0.98 | 0.32 | 3.0× |
| `pl.col("code").str.join(",")` | 2,878 | 718 | **75%** | 0.94 | 0.30 | 3.1× |
| `pl.col("words").str.head(5)` | 2,342 | 71 | 97% | 0.76 | 0.18 | 4.2× |
| `pl.col("words").str.tail(5)` | 2,337 | 70 | 97% | 0.77 | 0.19 | 4.2× |
| `pl.col("words").str.slice(3, 10)` | 2,338 | 70 | 97% | 0.77 | 0.20 | 3.9× |
| `pl.col("words").str.len_bytes()` | 2,223 | 42 | 98% | 0.69 | 0.15 | 4.7× |
| `pl.col("words").str.len_chars()` | 2,223 | 46 | 98% | 0.69 | 0.15 | 4.5× |
| `pl.col("words").str.to_lowercase()` | 2,541 | 83 | 97% | 0.86 | 0.29 | 2.9× |
| `pl.col("words").str.to_uppercase()` | 2,541 | 83 | 97% | 0.86 | 0.29 | 3.0× |
| `pl.col("words").str.to_titlecase()` | 2,534 | 84 | 97% | 1.01 | 0.52 | 1.9× |
| `pl.col("words").str.reverse()` | 2,513 | 92 | 96% | 1.86 | 1.35 | 1.4× |
| `pl.col("words").str.normalize()` | 2,514 | 87 | 97% | 1.64 | 1.09 | 1.5× |
| `pl.col("json").str.escape_regex()` | 2,585 | 87 | 97% | 0.93 | 0.36 | 2.6× |
| `pl.col("code").str.pad_start(20)` | 2,538 | 73 | 97% | 0.82 | 0.21 | 3.9× |
| `pl.col("code").str.pad_end(20)` | 2,536 | 76 | 97% | 0.84 | 0.22 | 3.8× |
| `pl.col("number").str.zfill(10)` | 2,341 | 46 | 98% | 0.82 | 0.25 | 3.3× |
| `pl.col("words").str.strip_chars("aeiou")` | 2,533 | 83 | 97% | 0.83 | 0.28 | 3.0× |
| `pl.col("words").str.strip_chars_start("aeiou")` | 2,535 | 84 | 97% | 0.83 | 0.26 | 3.2× |
| `pl.col("words").str.strip_chars_end("aeiou")` | 2,541 | 83 | 97% | 0.78 | 0.23 | 3.4× |
| `pl.col("words").str.strip_prefix("lemon ")` | 2,542 | 83 | 97% | 0.77 | 0.24 | 3.2× |
| `pl.col("words").str.strip_suffix(" lemon")` | 2,543 | 82 | 97% | 0.77 | 0.22 | 3.5× |
| `pl.col("words").str.encode("base64")` | 2,622 | 88 | 97% | 0.89 | 0.34 | 2.7× |
| `pl.col("hex").str.decode("hex")` | 2,332 | 106 | 95% | 1.13 | 0.38 | 3.0× |
| `pl.col("number").str.to_integer()` | 2,262 | 61 | 97% | 0.70 | 0.17 | 4.1× |
| `pl.col("amount").str.to_decimal(scale=2)` | 2,337 | 44 | 98% | 0.77 | 0.20 | 3.8× |
| `pl.col("day").str.to_date()` | 2,196 | 40 | 98% | 1.95 | 0.45 | 4.3× |
| `pl.col("stamp").str.to_datetime()` | 2,229 | 102 | 95% | 3.37 | 0.91 | 3.7× |
| `pl.col("clock").str.to_time()` | 2,235 | 90 | 96% | 2.06 | 0.54 | 3.8× |
| `pl.col("day").str.strptime(pl.Date, "%Y-%m-%d")` | 2,224 | 32 | 99% | 0.71 | 0.08 | 8.8× |
| `pl.col("json").str.json_decode(pl.Struct({"a": pl.Int64, "b": pl.String}))` | 2,638 | 121 | 95% | 1.39 | 0.99 | 1.4× |
| `pl.col("json").str.json_path_match("$.b")` | 2,310 | 65 | 97% | 1.82 | 1.30 | 1.4× |
| `pl.col("point").str.from_code_point()` | 2,340 | 98 | 96% | 0.97 | 0.32 | 3.1× |

</details>

<details>
<summary><b>Dates and times: <code>.dt</code>, <code>types.select(…)</code></b> (47)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("ts").dt.millennium()` | 1,728 | 26 | 99% | 0.82 | 0.20 | 4.2× |
| `pl.col("ts").dt.century()` | 1,732 | 26 | 98% | 0.81 | 0.20 | 4.0× |
| `pl.col("ts").dt.year()` | 1,733 | 26 | 99% | 0.77 | 0.20 | 3.9× |
| `pl.col("ts").dt.iso_year()` | 1,728 | 26 | 98% | 0.85 | 0.25 | 3.4× |
| `pl.col("ts").dt.quarter()` | 1,669 | 23 | 99% | 0.78 | 0.19 | 4.2× |
| `pl.col("ts").dt.month()` | 1,668 | 24 | 99% | 0.77 | 0.19 | 4.1× |
| `pl.col("ts").dt.week()` | 1,668 | 22 | 99% | 0.84 | 0.27 | 3.2× |
| `pl.col("ts").dt.weekday()` | 1,671 | 24 | 99% | 0.76 | 0.17 | 4.6× |
| `pl.col("ts").dt.day()` | 1,671 | 23 | 99% | 0.77 | 0.19 | 4.1× |
| `pl.col("ts").dt.ordinal_day()` | 1,690 | 23 | 99% | 0.81 | 0.23 | 3.6× |
| `pl.col("ts").dt.hour()` | 1,670 | 22 | 99% | 0.82 | 0.23 | 3.5× |
| `pl.col("ts").dt.minute()` | 1,668 | 22 | 99% | 0.82 | 0.24 | 3.5× |
| `pl.col("ts").dt.second()` | 1,669 | 22 | 99% | 0.83 | 0.23 | 3.5× |
| `pl.col("ts").dt.millisecond()` | 1,723 | 27 | 98% | 0.82 | 0.23 | 3.6× |
| `pl.col("ts").dt.microsecond()` | 1,726 | 27 | 98% | 0.83 | 0.23 | 3.6× |
| `pl.col("ts").dt.nanosecond()` | 1,729 | 25 | 99% | 0.82 | 0.24 | 3.4× |
| `pl.col("ts").dt.date()` | 1,734 | 28 | 98% | 0.76 | 0.18 | 4.3× |
| `pl.col("ts").dt.time()` | 1,805 | 30 | 98% | 0.79 | 0.18 | 4.5× |
| `pl.col("ts").dt.epoch("s")` | 1,813 | 33 | 98% | 0.77 | 0.18 | 4.3× |
| `pl.col("ts").dt.timestamp("ms")` | 1,806 | 32 | 98% | 0.77 | 0.17 | 4.5× |
| `pl.col("ts").dt.truncate("1h")` | 1,803 | 31 | 98% | 0.77 | 0.16 | 4.7× |
| `pl.col("ts").dt.round("1h")` | 1,805 | 31 | 98% | 0.77 | 0.17 | 4.6× |
| `pl.col("ts").dt.offset_by("1mo")` | 1,809 | 31 | 98% | 0.91 | 0.33 | 2.8× |
| `pl.col("ts").dt.month_start()` | 1,809 | 32 | 98% | 0.89 | 0.28 | 3.1× |
| `pl.col("ts").dt.month_end()` | 1,778 | 31 | 98% | 1.15 | 0.56 | 2.1× |
| `pl.col("ts").dt.days_in_month()` | 1,670 | 23 | 99% | 0.81 | 0.21 | 3.9× |
| `pl.col("ts").dt.is_leap_year()` | 1,653 | 22 | 99% | 0.85 | 0.21 | 4.0× |
| `pl.col("day").dt.is_business_day()` | 1,656 | 20 | 99% | 0.78 | 0.12 | 6.4× |
| `pl.col("day").dt.add_business_days(5, roll="forward")` | 1,732 | 25 | 99% | 0.82 | 0.18 | 4.6× |
| `pl.col("day").dt.combine(pl.col("clock"))` | 1,818 | 41 | 98% | 0.78 | 0.16 | 4.9× |
| `pl.col("ts").dt.replace(day=1)` | 1,772 | 35 | 98% | 1.29 | 0.70 | 1.9× |
| `pl.col("ts").dt.strftime("%Y-%m")` | 1,945 | 46 | 98% | 1.07 | 0.46 | 2.3× |
| `pl.col("ts").dt.to_string("%d.%m.%Y")` | 1,937 | 44 | 98% | 1.13 | 0.59 | 1.9× |
| `pl.col("ts").dt.cast_time_unit("ms")` | 1,807 | 31 | 98% | 0.80 | 0.18 | 4.5× |
| `pl.col("ts").dt.replace_time_zone("UTC")` | 1,654 | 34 | 98% | 0.77 | 0.16 | 4.7× |
| `pl.col("zoned").dt.convert_time_zone("Asia/Taipei")` | 1,653 | 35 | 98% | 0.76 | 0.18 | 4.3× |
| `pl.col("zoned").dt.base_utc_offset()` | 1,803 | 30 | 98% | 0.89 | 0.30 | 3.0× |
| `pl.col("zoned").dt.dst_offset()` | 1,795 | 31 | 98% | 0.91 | 0.29 | 3.1× |
| `pl.col("wait").dt.total_days()` | 1,807 | 35 | 98% | 0.76 | 0.15 | 5.0× |
| `pl.col("wait").dt.total_hours()` | 1,806 | 37 | 98% | 0.75 | 0.15 | 5.0× |
| `pl.col("wait").dt.total_minutes()` | 1,803 | 33 | 98% | 0.76 | 0.16 | 4.6× |
| `pl.col("wait").dt.total_seconds()` | 1,797 | 38 | 98% | 0.76 | 0.16 | 4.9× |
| `pl.col("wait").dt.total_milliseconds()` | 1,810 | 35 | 98% | 0.76 | 0.16 | 4.8× |
| `pl.col("wait").dt.total_microseconds()` | 1,650 | 36 | 98% | 0.74 | 0.15 | 5.0× |
| `pl.col("wait").dt.total_nanoseconds()` | 1,807 | 35 | 98% | 0.77 | 0.15 | 5.0× |
| `pl.date_diff("day", pl.date(2025, 1, 1), "day")` | 1,815 | 33 | 98% | 0.76 | 0.13 | 5.7× |
| `pl.business_day_count(pl.date(2025, 1, 1), "day")` | 1,731 | 24 | 99% | 0.79 | 0.16 | 4.8× |

</details>

<details>
<summary><b>Lists: <code>.list</code>, <code>nested.select(…)</code></b> (44)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("numbers").list.len()` | 2,460 | 56 | 98% | 1.07 | 0.19 | 5.7× |
| `pl.col("numbers").list.sum()` | 2,497 | 57 | 98% | 1.11 | 0.22 | 5.0× |
| `pl.col("numbers").list.mean()` | 2,495 | 57 | 98% | 1.13 | 0.23 | 5.0× |
| `pl.col("numbers").list.median()` | 2,490 | 60 | 98% | 1.42 | 0.57 | 2.5× |
| `pl.col("numbers").list.min()` | 2,493 | 57 | 98% | 1.18 | 0.26 | 4.6× |
| `pl.col("numbers").list.max()` | 2,498 | 61 | 98% | 1.15 | 0.23 | 4.9× |
| `pl.col("numbers").list.std()` | 2,495 | 60 | 98% | 1.42 | 0.62 | 2.3× |
| `pl.col("numbers").list.var()` | 2,491 | 62 | 98% | 1.36 | 0.56 | 2.4× |
| `pl.col("numbers").list.arg_min()` | 2,458 | 57 | 98% | 1.31 | 0.48 | 2.7× |
| `pl.col("numbers").list.arg_max()` | 2,456 | 50 | 98% | 1.31 | 0.48 | 2.8× |
| `pl.col("numbers").list.n_unique()` | 2,472 | 62 | 97% | 1.21 | 0.34 | 3.5× |
| `pl.col("flags").list.any()` | 2,445 | 32 | 99% | 1.11 | 0.12 | 9.0× |
| `pl.col("flags").list.all()` | 2,424 | 34 | 99% | 1.07 | 0.11 | 10.0× |
| `pl.col("numbers").list.first()` | 2,500 | 61 | 98% | 1.11 | 0.20 | 5.4× |
| `pl.col("numbers").list.last()` | 2,508 | 63 | 98% | 1.12 | 0.22 | 5.1× |
| `pl.col("numbers").list.get(0)` | 2,517 | 61 | 98% | 1.10 | 0.24 | 4.7× |
| `pl.col("numbers").list.head(1).list.item()` | 2,519 | 69 | 97% | 1.14 | 0.27 | 4.3× |
| `pl.col("numbers").list.head(2)` | 2,645 | 76 | 97% | 1.19 | 0.26 | 4.6× |
| `pl.col("numbers").list.tail(2)` | 2,645 | 76 | 97% | 1.18 | 0.26 | 4.6× |
| `pl.col("numbers").list.slice(1, 2)` | 2,631 | 74 | 97% | 1.15 | 0.25 | 4.6× |
| `pl.col("numbers").list.gather([0, -1])` | 2,672 | 88 | 97% | 1.15 | 0.29 | 4.0× |
| `pl.col("numbers").list.gather_every(2)` | 2,734 | 156 | 94% | 2.59 | 1.76 | 1.5× |
| `pl.col("numbers").list.sample(1, seed=1)` | 2,650 | 159 | 94% | 2.67 | 1.92 | 1.4× |
| `nested.head(500_000).select(pl.col("numbers").list.sort())` | 2,533 | 170 | 93% | 1.19 | 0.28 | 4.3× |
| `pl.col("numbers").list.reverse()` | 2,816 | 105 | 96% | 1.37 | 0.40 | 3.4× |
| `pl.col("numbers").list.unique(maintain_order=True)` | 2,805 | 109 | 96% | 1.50 | 0.55 | 2.7× |
| `pl.col("numbers").list.shift(1)` | 2,873 | 192 | 93% | 3.30 | 2.47 | 1.3× |
| `pl.col("numbers").list.diff()` | 2,744 | 93 | 97% | 3.82 | 3.89 | 1.0× |
| `pl.col("numbers").list.drop_nulls()` | 2,809 | 137 | 95% | 1.84 | 1.10 | 1.7× |
| `pl.col("numbers").list.contains(5)` | 2,413 | 54 | 98% | 1.15 | 0.24 | 4.7× |
| `pl.col("numbers").list.count_matches(5)` | 2,451 | 56 | 98% | 1.18 | 0.21 | 5.5× |
| `pl.col("numbers").list.concat(pl.col("numbers"))` | 3,037 | 136 | 96% | 1.38 | 0.31 | 4.4× |
| `pl.col("names").list.join(",")` | 2,731 | 84 | 97% | 1.61 | 0.62 | 2.6× |
| `pl.col("numbers").list.set_union([1, 2, 3])` | 2,991 | 143 | 95% | 1.61 | 0.65 | 2.5× |
| `pl.col("numbers").list.set_intersection([1, 2, 3])` | 2,504 | 76 | 97% | 1.35 | 0.41 | 3.3× |
| `pl.col("numbers").list.set_difference([1, 2, 3])` | 2,741 | 91 | 97% | 1.43 | 0.49 | 2.9× |
| `pl.col("numbers").list.set_symmetric_difference([1, 2, 3])` | 2,995 | 139 | 95% | 1.46 | 0.53 | 2.8× |
| `pl.col("numbers").list.eval(pl.element() * 2)` | 2,697 | 93 | 97% | 1.17 | 0.23 | 5.1× |
| `pl.col("numbers").list.agg(pl.element().max())` | 2,501 | 65 | 97% | 1.39 | 0.53 | 2.6× |
| `pl.col("numbers").list.filter(pl.element() > 50)` | 2,676 | 94 | 97% | 1.34 | 0.39 | 3.5× |
| `pl.col("numbers").list.explode()` | 2,753 | 118 | 96% | 1.31 | 0.32 | 4.1× |
| `pl.col("numbers").list.gather([0, 0]).list.to_array(2)` | 2,593 | 110 | 96% | 1.13 | 0.45 | 2.5× |
| `pl.col("numbers").list.to_struct(["a", "b"])` | 2,575 | 63 | 98% | 1.14 | 0.25 | 4.6× |
| `pl.col("pairs").list.to_map()` | 2,427 | 150 | 94% | 1.29 | 0.51 | 2.5× |

</details>

<details>
<summary><b>Arrays: <code>.arr</code>, <code>nested.select(…)</code></b> (32)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("vector").arr.len()` | 2,418 | 45 | 98% | 1.08 | 0.18 | 5.9× |
| `pl.col("vector").arr.sum()` | 2,501 | 54 | 98% | 1.11 | 0.22 | 5.2× |
| `pl.col("vector").arr.mean()` | 2,487 | 54 | 98% | 1.31 | 0.52 | 2.5× |
| `pl.col("vector").arr.median()` | 2,494 | 53 | 98% | 1.39 | 0.61 | 2.3× |
| `pl.col("vector").arr.min()` | 2,502 | 53 | 98% | 1.13 | 0.21 | 5.3× |
| `pl.col("vector").arr.max()` | 2,498 | 51 | 98% | 1.10 | 0.21 | 5.2× |
| `pl.col("vector").arr.std()` | 2,487 | 52 | 98% | 1.49 | 0.59 | 2.5× |
| `pl.col("vector").arr.var()` | 2,492 | 51 | 98% | 1.42 | 0.60 | 2.4× |
| `pl.col("vector").arr.arg_min()` | 2,457 | 51 | 98% | 1.33 | 0.50 | 2.7× |
| `pl.col("vector").arr.arg_max()` | 2,451 | 53 | 98% | 1.33 | 0.51 | 2.6× |
| `pl.col("vector").arr.n_unique()` | 2,463 | 52 | 98% | 1.23 | 0.33 | 3.7× |
| `pl.col("bits").arr.any()` | 2,434 | 20 | 99% | 1.08 | 0.09 | 11.7× |
| `pl.col("bits").arr.all()` | 2,424 | 20 | 99% | 1.07 | 0.08 | 13.5× |
| `pl.col("vector").arr.first()` | 2,495 | 53 | 98% | 1.13 | 0.19 | 5.9× |
| `pl.col("vector").arr.last()` | 2,500 | 54 | 98% | 1.10 | 0.21 | 5.3× |
| `pl.col("vector").arr.get(0)` | 2,501 | 55 | 98% | 1.12 | 0.19 | 6.0× |
| `pl.col("vector").arr.head(2)` | 2,671 | 75 | 97% | 1.17 | 0.24 | 4.9× |
| `pl.col("vector").arr.tail(2)` | 2,671 | 73 | 97% | 1.14 | 0.24 | 4.7× |
| `pl.col("vector").arr.slice(1, 2)` | 2,669 | 75 | 97% | 1.17 | 0.23 | 5.0× |
| `nested.head(500_000).select(pl.col("vector").arr.sort())` | 2,588 | 167 | 94% | 1.17 | 0.30 | 3.9× |
| `pl.col("vector").arr.reverse()` | 2,784 | 97 | 97% | 1.31 | 0.34 | 3.9× |
| `pl.col("vector").arr.unique(maintain_order=True)` | 2,864 | 114 | 96% | 1.46 | 0.53 | 2.7× |
| `pl.col("vector").arr.shift(1)` | 2,897 | 226 | 92% | 3.47 | 2.95 | 1.2× |
| `pl.col("vector").arr.contains(5.0)` | 2,428 | 49 | 98% | 1.11 | 0.22 | 5.0× |
| `pl.col("vector").arr.count_matches(5.0)` | 2,462 | 48 | 98% | 1.04 | 0.18 | 5.6× |
| `pl.col("vector").arr.dot(pl.col("vector"))` | 2,506 | 51 | 98% | 1.08 | 0.19 | 5.6× |
| `pl.col("letters").arr.join(",")` | 2,576 | 61 | 98% | 1.33 | 0.51 | 2.6× |
| `pl.col("vector").arr.eval(pl.element() * 2)` | 2,724 | 80 | 97% | 1.13 | 0.21 | 5.3× |
| `pl.col("vector").arr.agg(pl.element().max())` | 2,495 | 55 | 98% | 1.43 | 0.59 | 2.4× |
| `pl.col("vector").arr.explode()` | 2,792 | 118 | 96% | 1.24 | 0.33 | 3.8× |
| `pl.col("vector").arr.to_list()` | 2,506 | 80 | 97% | 1.13 | 0.25 | 4.6× |
| `pl.col("vector").arr.to_struct()` | 2,736 | 71 | 97% | 1.14 | 0.23 | 5.0× |

</details>

<details>
<summary><b>Structs, maps, categories and binary data: <code>.struct</code>, <code>.map</code>, <code>.cat</code>, <code>.bin</code></b> (33)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `nested.select(pl.col("point").struct.field("x"))` | 2,422 | 28 | 99% | 1.08 | 0.09 | 11.6× |
| `nested.select(pl.col("point").struct.unnest())` | 2,430 | 60 | 98% | 1.12 | 0.19 | 5.7× |
| `nested.select(pl.col("point").struct.drop(["x"]))` | 2,420 | 55 | 98% | 1.12 | 0.19 | 6.0× |
| `nested.select(pl.col("point").struct.eval(pl.field("x") * 2))` | 2,498 | 31 | 99% | 1.08 | 0.10 | 11.0× |
| `nested.select(pl.col("point").struct.with_fields(z=1))` | 2,459 | 62 | 97% | 1.13 | 0.19 | 6.1× |
| `nested.select(pl.col("point").struct.rename_fields(["a", "b", "c"]))` | 2,427 | 61 | 97% | 1.10 | 0.18 | 6.0× |
| `nested.select(pl.col("point").struct.json_encode())` | 2,958 | 110 | 96% | 1.47 | 0.51 | 2.9× |
| `nested.select(pl.col("pairs").list.to_map().map.get("a"))` | 2,510 | 81 | 97% | 1.25 | 0.38 | 3.3× |
| `nested.select(pl.col("pairs").list.to_map().map.contains_key("a"))` | 2,429 | 80 | 97% | 1.23 | 0.36 | 3.4× |
| `nested.select(pl.col("pairs").list.to_map().map.keys())` | 2,436 | 159 | 93% | 1.24 | 0.46 | 2.7× |
| `nested.select(pl.col("pairs").list.to_map().map.values())` | 2,427 | 101 | 96% | 1.20 | 0.34 | 3.5× |
| `nested.select(pl.col("pairs").list.to_map().map.entries())` | 2,432 | 153 | 94% | 1.29 | 0.51 | 2.5× |
| `nested.select(pl.col("pairs").list.to_map().map.len())` | 2,473 | 74 | 97% | 1.21 | 0.31 | 3.9× |
| `types.select(pl.col("grade").cat.physical())` | 1,649 | 21 | 99% | 0.73 | 0.09 | 8.0× |
| `types.select(pl.col("grade").cat.starts_with("grade 1"))` | 1,656 | 18 | 99% | 0.74 | 0.09 | 7.8× |
| `types.select(pl.col("grade").cat.ends_with("1"))` | 1,647 | 17 | 99% | 0.75 | 0.09 | 8.1× |
| `types.select(pl.col("grade").cat.slice(6))` | 1,958 | 45 | 98% | 0.84 | 0.12 | 7.0× |
| `types.select(pl.col("grade").cat.len_bytes())` | 1,732 | 23 | 99% | 0.75 | 0.09 | 8.7× |
| `types.select(pl.col("grade").cat.len_chars())` | 1,730 | 22 | 99% | 0.74 | 0.09 | 8.0× |
| `types.select(pl.col("grade").cat.physical().cat.to(pl.Categorical))` | 1,649 | 35 | 98% | 0.84 | 0.24 | 3.5× |
| `types.select(pl.col("raw").bin.size())` | 1,725 | 36 | 98% | 0.75 | 0.20 | 3.8× |
| `types.select(pl.col("raw").bin.get(0))` | 1,672 | 31 | 98% | 0.76 | 0.22 | 3.4× |
| `types.select(pl.col("raw").bin.head(4))` | 1,959 | 49 | 97% | 0.88 | 0.26 | 3.4× |
| `types.select(pl.col("raw").bin.tail(4))` | 1,961 | 51 | 97% | 0.88 | 0.26 | 3.4× |
| `types.select(pl.col("raw").bin.slice(1, 4))` | 1,957 | 50 | 97% | 0.89 | 0.27 | 3.3× |
| `types.select(pl.col("raw").bin.contains(b"\x00"))` | 1,653 | 30 | 98% | 0.78 | 0.22 | 3.5× |
| `types.select(pl.col("raw").bin.starts_with(b"\x00"))` | 1,653 | 33 | 98% | 0.75 | 0.21 | 3.6× |
| `types.select(pl.col("raw").bin.ends_with(b"\x00"))` | 1,656 | 32 | 98% | 0.74 | 0.21 | 3.5× |
| `types.select(pl.col("raw").bin.find(b"\x00"))` | 1,725 | 35 | 98% | 0.77 | 0.20 | 3.8× |
| `types.select(pl.col("raw").bin.find_many([b"\x00", b"\x01"]))` | 1,947 | 51 | 97% | 1.16 | 0.58 | 2.0× |
| `types.select(pl.col("raw").bin.encode("hex"))` | 2,272 | 65 | 97% | 0.99 | 0.44 | 2.3× |
| `types.select(pl.col("raw").bin.encode("hex").cast(pl.Binary).bin.decode("hex"))` | 1,910 | 220 | 88% | 1.72 | 1.02 | 1.7× |
| `types.select(pl.col("raw").bin.reinterpret(dtype=pl.Int64))` | 1,807 | 37 | 98% | 0.77 | 0.22 | 3.4× |

</details>

<details>
<summary><b>Single columns: <code>df["price"]</code></b> (32)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `(df["price"] * df["qty"]).sum()` | 2,177 | 26 | 99% | 0.70 | 0.13 | 5.5× |
| `df["price"] > 50` | 1,879 | 21 | 99% | 0.63 | 0.15 | 4.3× |
| `df["price"].sum()` | 1,867 | 25 | 99% | 0.60 | 0.11 | 5.5× |
| `df["price"].mean()` | 1,873 | 23 | 99% | 0.61 | 0.12 | 5.0× |
| `df["price"].median()` | 1,894 | 52 | 97% | 0.62 | 0.12 | 5.0× |
| `df["price"].std()` | 1,870 | 24 | 99% | 0.63 | 0.13 | 4.7× |
| `df["price"].max()` | 1,866 | 20 | 99% | 0.61 | 0.11 | 5.6× |
| `df["user"].n_unique()` | 2,019 | 173 | 91% | 3.17 | 0.60 | 5.3× |
| `df["category"].unique()` | 1,875 | 40 | 98% | 0.76 | 0.13 | 6.0× |
| `df["category"].value_counts()` | 2,408 | 35 | 99% | 1.08 | 0.13 | 8.3× |
| `df["price"].sort()` | 2,021 | 60 | 97% | 0.83 | 0.20 | 4.1× |
| `df["price"].rank()` | 2,400 | 193 | 92% | 3.01 | 0.74 | 4.0× |
| `df["price"].filter(df["qty"] > 50)` | 1,952 | 105 | 95% | 0.65 | 0.19 | 3.4× |
| `df["price"].fill_null(0)` | 2,029 | 32 | 98% | 0.68 | 0.15 | 4.5× |
| `df["price"].shift(1)` | 1,874 | 41 | 98% | 0.62 | 0.18 | 3.4× |
| `df["price"].cum_sum()` | 2,022 | 44 | 98% | 0.78 | 0.17 | 4.7× |
| `df["price"].rolling_mean(10, min_samples=1)` | 2,173 | 40 | 98% | 0.88 | 0.18 | 4.9× |
| `df["price"].cast(pl.Float32)` | 1,951 | 27 | 99% | 0.70 | 0.13 | 5.5× |
| `df["category"].str.to_uppercase()` | 2,116 | 31 | 99% | 1.62 | 0.10 | 16.8× |
| `df["ts"].dt.month()` | 1,887 | 22 | 99% | 0.79 | 0.19 | 4.1× |
| `df["ts"].dt.min()` | 1,869 | 20 | 99% | 0.60 | 0.12 | 4.9× |
| `df["ts"].dt.max()` | 1,871 | 20 | 99% | 0.60 | 0.12 | 4.8× |
| `df["price"].describe()` | 2,033 | 62 | 97% | 0.67 | 0.15 | 4.6× |
| `df["price"].equals(df["qty"])` | 1,870 | 26 | 99% | 0.61 | 0.12 | 5.1× |
| `df["price"].extend(df["price"])` | 2,183 | 173 | 92% | 0.79 | 0.21 | 3.7× |
| `df["price"].zip_with(df["qty"] > 50, df["price"] * 2)` | 2,183 | 37 | 98% | 0.75 | 0.16 | 4.6× |
| `df["price"].set(df["qty"] > 50, 0.0)` | 2,028 | 38 | 98% | 0.66 | 0.15 | 4.3× |
| `df["price"].scatter([1, 2, 3], 0.0)` | 2,028 | 92 | 95% | 0.67 | 0.20 | 3.4× |
| `df["qty"].shrink_dtype()` | 1,892 | 16 | 99% | 0.66 | 0.10 | 6.6× |
| `df["category"].to_dummies()` | 5,722 | 261 | 95% | 2.76 | 2.17 | 1.3× |
| `df["price"].to_frame()` | 1,874 | 30 | 98% | 0.62 | 0.14 | 4.5× |
| `df["price"].new_from_index(7, 20_000_000)` | 2,026 | 26 | 99% | 0.68 | 0.09 | 7.7× |

</details>

<details>
<summary><b>Functions</b> (45)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `df.select(pl.all_horizontal(pl.col("price", "qty") > 50))` | 1,880 | 30 | 98% | 0.61 | 0.15 | 4.1× |
| `df.select(pl.any_horizontal(pl.col("price", "qty") > 50))` | 1,881 | 31 | 98% | 0.61 | 0.15 | 4.2× |
| `df.select(pl.sum_horizontal("price", "qty"))` | 2,033 | 35 | 98% | 0.66 | 0.16 | 4.0× |
| `df.select(pl.mean_horizontal("price", "qty"))` | 2,045 | 39 | 98% | 0.68 | 0.20 | 3.4× |
| `df.select(pl.min_horizontal("price", "qty"))` | 2,032 | 36 | 98% | 0.64 | 0.15 | 4.2× |
| `df.select(pl.max_horizontal("price", "qty"))` | 2,031 | 36 | 98% | 0.63 | 0.16 | 4.1× |
| `df.select(pl.cum_sum_horizontal("price", "qty"))` | 2,030 | 42 | 98% | 0.67 | 0.18 | 3.8× |
| `df.select(pl.fold(pl.lit(0.0), lambda a, b: a + b, [pl.col("price", "qty")]))` | 2,183 | 38 | 98% | 0.79 | 0.19 | 4.2× |
| `df.select(pl.reduce(lambda a, b: a + b, [pl.col("price", "qty")]))` | 2,178 | 36 | 98% | 0.73 | 0.17 | 4.4× |
| `df.select(pl.cum_fold(pl.lit(0.0), lambda a, b: a + b, [pl.col("price", "qty")]))` | 2,176 | 48 | 98% | 0.79 | 0.20 | 3.9× |
| `df.select(pl.cum_reduce(lambda a, b: a + b, [pl.col("price", "qty")]))` | 2,178 | 47 | 98% | 0.76 | 0.18 | 4.3× |
| `df.select(pl.map_batches(["price", "qty"], lambda s: s[0] * s[1], return_dtype=pl.Float64))` | 2,180 | 36 | 98% | 0.74 | 0.16 | 4.6× |
| `df.group_by("key_low").agg(pl.map_groups(["price", "qty"], lambda s: (s[0] * s[1]).max(), return_dtype=pl.Float64, returns_scalar=True))` | 3,573 | 775 | **78%** | 1.28 | 0.70 | 1.8× |
| `df.select(pl.coalesce("price", "qty"))` | 2,038 | 39 | 98% | 0.63 | 0.16 | 3.9× |
| `df.select(pl.arctan2("price", "qty"))` | 2,034 | 34 | 98% | 0.75 | 0.26 | 2.9× |
| `df.select(pl.arg_sort_by("key_low", "id"))` | 3,533 | 145 | 96% | 1.68 | 0.57 | 3.0× |
| `df.select(pl.arg_where(pl.col("price") > 50))` | 1,885 | 35 | 98% | 0.67 | 0.12 | 5.5× |
| `df.select(pl.concat_str("category", "qty", separator="-"))` | 2,429 | 79 | 97% | 1.30 | 0.42 | 3.1× |
| `df.select(pl.format("{}: {}", "category", "qty"))` | 2,451 | 79 | 97% | 1.31 | 0.42 | 3.1× |
| `df.select(pl.concat_list("price", "qty"))` | 2,361 | 172 | 93% | 0.84 | 0.54 | 1.6× |
| `df.select(pl.list("price", "qty"))` | 2,353 | 161 | 93% | 0.82 | 0.56 | 1.5× |
| `df.select(pl.concat_arr("key_low", "qty"))` | 2,030 | 105 | 95% | 0.68 | 0.37 | 1.9× |
| `df.select(pl.struct("price", "qty"))` | 1,875 | 41 | 98% | 0.64 | 0.17 | 3.7× |
| `df.select(pl.from_epoch("id", time_unit="s"))` | 2,029 | 31 | 98% | 0.65 | 0.19 | 3.5× |
| `types.select(pl.date(2025, pl.col("ts").dt.month(), 1))` | 1,747 | 38 | 98% | 0.95 | 0.39 | 2.5× |
| `types.select(pl.datetime(2025, pl.col("ts").dt.month(), 1))` | 1,817 | 41 | 98% | 0.94 | 0.35 | 2.7× |
| `types.select(pl.time(pl.col("ts").dt.hour(), 30))` | 1,816 | 43 | 98% | 1.01 | 0.44 | 2.3× |
| `df.select(pl.duration(hours="qty"))` | 2,038 | 56 | 97% | 0.64 | 0.16 | 4.1× |
| `df.select(pl.row_index())` | 1,949 | 78 | 96% | 0.61 | 0.10 | 6.0× |
| `df.select(pl.int_range(pl.len()))` | 2,026 | 81 | 96% | 0.66 | 0.12 | 5.6× |
| `df.select(pl.int_ranges(0, pl.col("qty") % 5))` | 2,347 | 101 | 96% | 0.80 | 0.34 | 2.4× |
| `df.select(pl.linear_space(0, 1, pl.len()))` | 2,028 | 88 | 96% | 0.67 | 0.12 | 5.7× |
| `df.select(pl.linear_spaces(0, "qty", 3))` | 2,430 | 154 | 94% | 1.94 | 1.52 | 1.3× |
| `df.select(pl.repeat(1, pl.len()))` | 1,875 | 9 | 100% | 0.61 | 0.04 | 14.9× |
| `df.select(pl.ones(pl.len()))` | 1,874 | 11 | 99% | 0.64 | 0.07 | 9.8× |
| `df.select(pl.zeros(pl.len()))` | 1,872 | 11 | 99% | 0.63 | 0.08 | 7.7× |
| `pl.date_range(pl.date(1, 1, 1), pl.date(9999, 1, 1), eager=True)` | 78 | 24 | **69%** | 0.05 | 0.05 | 1.2× |
| `types.head(1_000_000).select(pl.date_ranges("day", pl.col("day") + pl.duration(days=3)))` | 1,719 | 97 | 94% | 0.79 | 0.19 | 4.2× |
| `pl.datetime_range(pl.datetime(2025, 1, 1), pl.datetime(2025, 8, 1), "1s", eager=True)` | 146 | 79 | **46%** | 0.10 | 0.11 | 0.9× |
| `types.head(1_000_000).select(pl.datetime_ranges("ts", pl.col("ts") + pl.duration(hours=3), "1h"))` | 1,698 | 98 | 94% | 0.78 | 0.19 | 4.1× |
| `pl.time_range(interval="10ms", eager=True)` | 75 | 72 | **5%** | 0.07 | 0.09 | 0.8× |
| `types.head(1_000_000).select(pl.time_ranges(pl.time(0), "clock", "1h"))` | 1,818 | 210 | 88% | 0.84 | 0.29 | 2.8× |
| `pl.select(pl.int_range(20_000_000).alias("n"))` | 161 | 78 | **52%** | 0.08 | 0.11 | 0.7× |
| `pl.sql("SELECT key_low, SUM(qty) FROM df GROUP BY key_low ORDER BY key_low", eager=True)` | 1,879 | 30 | 98% | 0.65 | 0.09 | 6.9× |
| `df.select(pl.sql_expr("price * qty AS total"))` | 2,029 | 37 | 98% | 0.65 | 0.16 | 4.2× |

</details>

<details>
<summary><b>Lazy queries</b> (19)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.scan_parquet("fact.parquet").collect()` | 1,888 | 395 | 79% | 1.03 | 1.14 | 0.9× |
| `pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50).collect()` | 364 | 135 | 63% | 0.59 | 0.60 | 1.0× |
| `pl.scan_parquet("fact.parquet").sort("price", "id").collect()` | 4,591 | 770 | 83% | 3.64 | 2.67 | 1.4× |
| `pl.scan_parquet("fact.parquet").group_by("key_high").agg(pl.col("price").max()).collect()` | 630 | 196 | 69% | 0.53 | 0.57 | 0.9× |
| `pl.scan_parquet("fact.parquet").join(pl.scan_parquet("dim.parquet"), on="key_high").collect()` | 2,042 | 655 | 68% | 1.36 | 1.55 | **0.9×** |
| `pl.scan_csv("fact.csv").filter(pl.col("price") > 50).collect()` | 1,184 | 184 | 84% | 0.82 | 0.79 | 1.0× |
| `pl.scan_ndjson("fact.ndjson").filter(pl.col("price") > 50).collect()` | 1,147 | 370 | 68% | 1.04 | 1.19 | 0.9× |
| `pl.scan_ipc("fact.arrow").filter(pl.col("price") > 50).collect()` | 1,375 | 178 | 87% | 0.75 | 0.81 | 0.9× |
| `pl.scan_lines("fact.csv").select(pl.len()).collect()` | 303 | 33 | 89% | 0.20 | 0.19 | 1.1× |
| `pl.collect_all([df.lazy().select(pl.col("price").max()), df.lazy().select(pl.col("qty").max())])` | 1,873 | 24 | 99% | 0.62 | 0.12 | 5.3× |
| `df.lazy().filter(pl.col("price") > 50).collect()` | 2,069 | 140 | 93% | 0.78 | 0.61 | 1.3× |
| `sum(part.height for part in pl.scan_parquet("fact.parquet").collect_batches())` | 141 | 67 | 52% | 0.49 | 0.46 | 1.1× |
| `df.lazy().map_batches(lambda part: part.head(1000)).collect()` | 1,872 | 11 | 99% | 0.59 | 0.02 | 29.9× |
| `df.lazy().filter(pl.col("price") > 50).cache().select(pl.len()).collect()` | 1,868 | 21 | 99% | 0.59 | 0.11 | 5.4× |
| `pl.scan_parquet("fact.parquet").sink_batches(lambda part: None)` | 129 | 57 | 56% | 0.48 | 0.46 | 1.0× |
| `pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50).sink_parquet("out.parquet")` | 74 | 55 | 25% | 0.73 | 0.74 | 1.0× |
| `pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50).sink_csv("out.csv")` | 64 | 45 | 29% | 0.74 | 0.79 | 0.9× |
| `pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50).sink_ndjson("out.ndjson")` | 78 | 58 | 26% | 0.88 | 1.10 | **0.8×** |
| `pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50).sink_ipc("out.arrow")` | 68 | 44 | 36% | 0.50 | 0.50 | 1.0× |

</details>

<details>
<summary><b>Whole programs</b> (40)</summary>

| Program | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `read_all` | 1,891 | 113 | 94% | 0.99 | 0.71 | 1.4× |
| `filter_sum` | 2,564 | 28 | 99% | 0.72 | 0.16 | 4.7× |
| `filter_rows` | 1,935 | 59 | 97% | 0.68 | 0.53 | 1.3× |
| `with_columns` | 2,340 | 61 | 97% | 1.12 | 0.40 | 2.8× |
| `group_low` | 1,886 | 56 | 97% | 0.75 | 0.21 | 3.5× |
| `group_high` | 3,806 | 191 | 95% | 1.62 | 0.61 | 2.6× |
| `group_high_string` | 4,484 | 305 | 93% | 2.61 | 1.10 | 2.4× |
| `group_median` | 3,366 | 99 | 97% | 0.97 | 0.26 | 3.7× |
| `sort_float` | 4,713 | 463 | 90% | 4.16 | 2.15 | 1.9× |
| `sort_string` | 4,708 | 461 | 90% | 6.10 | 2.43 | 2.5× |
| `top_k` | 4,899 | 77 | 98% | 6.21 | 0.42 | 14.8× |
| `join_group` | 3,619 | 257 | 93% | 1.99 | 0.44 | 4.5× |
| `join_left` | 2,933 | 234 | 92% | 1.88 | 1.16 | 1.6× |
| `window_mean` | 2,218 | 91 | 96% | 1.02 | 0.35 | 2.9× |
| `unique` | 3,308 | 165 | 95% | 1.17 | 0.44 | 2.7× |
| `duplicates` | 4,500 | 191 | 96% | 4.02 | 1.26 | 3.2× |
| `by_day` | 3,241 | 49 | 98% | 0.86 | 0.22 | 3.8× |
| `files_filter` | 1,938 | 50 | 97% | 0.71 | 0.47 | 1.5× |
| `files_concat` | 2,974 | 203 | 93% | 1.09 | 0.22 | 4.9× |
| `lazy_from_eager` | 2,568 | 105 | 96% | 0.76 | 0.30 | 2.5× |
| `csv_group` | 2,593 | 203 | 92% | 1.03 | 0.88 | 1.2× |
| `csv_session` | 2,790 | 209 | 93% | 4.30 | 3.50 | 1.2× |
| `ipc_session` | 2,430 | 165 | 93% | 1.33 | 0.70 | 1.9× |
| `session` | 3,953 | 206 | 95% | 1.91 | 1.64 | 1.2× |
| `session_derived` | 3,600 | 338 | 91% | 2.30 | 1.13 | 2.0× |
| `in_memory` | 2,790 | 1,461 | **48%** | 3.26 | 2.30 | 1.4× |
| `cleanup` | 4,564 | 215 | 95% | 1.27 | 1.57 | **0.8×** |
| `features` | 4,885 | 507 | 90% | 4.09 | 1.73 | 2.4× |
| `first_rows` | 2,777 | 56 | 98% | 0.88 | 0.17 | 5.1× |
| `describe` | 2,037 | 110 | 95% | 0.93 | 0.77 | 1.2× |
| `pivot` | 2,814 | 251 | 91% | 3.74 | 0.67 | 5.5× |
| `reshape` | 7,342 | 141 | 98% | 2.63 | 0.84 | 3.1× |
| `groups` | 2,962 | 517 | 83% | 2.85 | 2.07 | 1.4× |
| `chunks` | 2,098 | 235 | 89% | 0.70 | 1.08 | **0.6×** |
| `series_filter` | 2,584 | 49 | 98% | 0.93 | 0.45 | 2.1× |
| `series_values` | 3,004 | 184 | 94% | 5.11 | 1.42 | 3.6× |
| `lazy_filter_sum` | 36 | 26 | 28% | 0.13 | 0.14 | 0.9× |
| `lazy_group_high` | 719 | 220 | 69% | 0.58 | 0.66 | 0.9× |
| `lazy_sort` | 4,439 | 773 | 83% | 3.42 | 2.56 | 1.3× |
| `lazy_join_group` | 428 | 121 | 72% | 0.40 | 0.37 | 1.1× |

</details>

<details>
<summary><b>The 22 queries of TPC-H</b> (22)</summary>

| Program | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `tpch_1` | 4,672 | 197 | 96% | 1.01 | 0.46 | 2.2× |
| `tpch_2` | 392 | 118 | **70%** | 0.16 | 0.19 | 0.8× |
| `tpch_3` | 4,319 | 142 | 97% | 1.12 | 0.35 | 3.2× |
| `tpch_4` | 4,442 | 68 | 98% | 0.88 | 0.11 | 7.8× |
| `tpch_5` | 10,027 | 382 | 96% | 2.56 | 0.73 | 3.5× |
| `tpch_6` | 2,941 | 170 | 94% | 0.64 | 0.66 | 1.0× |
| `tpch_7` | 3,608 | 208 | 94% | 1.01 | 0.73 | 1.4× |
| `tpch_8` | out of memory | 359 | | | 1.12 | |
| `tpch_9` | out of memory | 247 | | | 0.88 | |
| `tpch_10` | 13,276 | 265 | 98% | 3.61 | 0.48 | 7.6× |
| `tpch_11` | 1,040 | 49 | 95% | 0.33 | 0.14 | 2.4× |
| `tpch_12` | 7,390 | 62 | 99% | 2.30 | 0.14 | 16.1× |
| `tpch_13` | 1,688 | 206 | 88% | 0.55 | 0.28 | 2.0× |
| `tpch_14` | 7,386 | 114 | 98% | 2.38 | 0.15 | 15.5× |
| `tpch_15` | 2,745 | 52 | 98% | 0.60 | 0.15 | 3.9× |
| `tpch_16` | 1,004 | 145 | 86% | 0.33 | 0.13 | 2.6× |
| `tpch_17` | 3,245 | 186 | 94% | 0.70 | 0.43 | 1.6× |
| `tpch_18` | 5,481 | 466 | 92% | 1.31 | 0.45 | 2.9× |
| `tpch_19` | 7,461 | 104 | 99% | 2.41 | 0.17 | 13.9× |
| `tpch_20` | 3,804 | 152 | 96% | 0.89 | 0.28 | 3.2× |
| `tpch_21` | 11,554 | 250 | 98% | 3.85 | 1.16 | 3.3× |
| `tpch_22` | 649 | 112 | 83% | 0.25 | 0.17 | 1.5× |

</details>

<!-- comparison: end -->

The results of all operations were compared as well. They are identical to the last bit, except for
sums of floats and what is computed from them (see
[below](#differences-from-polars)), and two that differ between two runs of Polars too:
`approx_quantile`, and the numbers that `cat.physical` returns.

## Differences from Polars

- When memory runs low, Polars writes intermediate data to disk. Peregrine never does: it
  compresses the data and keeps it in memory. It ignores `POLARS_OOC_SPILL_DIR` and
  `POLARS_OOC_DISK_BUDGET_MB`.
- `df.lazy().explain()` shows a scan of the file instead of a DataFrame if `df` was not read
  into memory. Damaged data in a Parquet file is noticed by the first operation that reads it.
- Sums, means and variances of floats can differ in the last digits, as they do between
  Polars' own engines and numbers of threads, because the order of the additions differs.
  The same goes for `cum_sum` and rolling statistics, such as `rolling_skew` and `rolling_corr`.
  Everything else that can follow a `group_by` gives the same result, also which of several rows
  with the same value `min_by`, `arg_max` or `sort_by(...).last()` pick.
  `python -m acceptance group-by` [checks this](acceptance/README.md#running).
- Polars returns the groups of a `group_by` in another order each time, unless the key is sorted
  or `maintain_order=True` is set. Where the order is the same each time, Peregrine returns the
  same: the groups of a sorted key, two groups of a boolean key, and the values of `unique()` and
  `value_counts(sort=True)`. With a few groups that are not sorted, Polars often returns the
  same order each time on one computer, and another one on a computer with more or fewer cores.
  Peregrine does not follow that.
- Where Polars leaves the row order open, it can differ if a DataFrame was not read into memory.
  This affects rows with equal keys if `top_k` and `bottom_k` go by text or by a sorted column,
  `join_where`, and joins on two columns that are both flagged as sorted. Pass
  `maintain_order="left"` to joins that rely on it. A descending sort can order equal keys
  differently after `pl.concat` of several filtered DataFrames that each have one row or none left.
  `df.select(pl.col("a").top_k(100))` and `df["a"].top_k(100)` return the values in order, while
  Polars does that only for a few of them.
- The numbers that `to_physical` returns for a categorical column depend on the order in which
  categories are first seen. If several files are read, this can be another file than in Polars.
- `reverse` keeps the type of a list column in which all lists are null. Polars makes it
  `List(Null)`.
- The streaming engine of Polars does not notice when `rolling` gets unsorted data from
  `pl.concat`, and gives a result. Peregrine raises the error that the other engine raises.
- If a sort follows another one, the optimizer of Polars drops the first, also if the second goes by
  a value that depends on the order of the rows, such as `pl.col("a").cum_sum()`. A `LazyFrame` then
  gives another result than a `DataFrame`. Peregrine keeps both sorts.
- A `LazyFrame` that reads a Parquet file and compares an enum with a text that is none of its
  categories raises an error in Polars. In Peregrine no row matches, as in a `DataFrame`.
- `pl.scan_parquet(...).filter(-pl.col("a") > 0)` can lose rows in Polars, and so can filters on
  `pl.col("a") * 2`, `pl.col("a") + 100` and the like, and `top_k` of them, if some of the integers
  overflow: `-pl.col("a")` does for -128 in an `Int8` column. Polars then skips parts of the file
  that have matching rows. Peregrine reads them.
- The streaming engine of Polars stops with an error or gives other values or types than the other
  engine for some operations: `peak_max` of a decimal or enum, `shift` with a fill value of another
  type, `interpolate` of a boolean column, and `cum_prod` of a literal, or of a column with a zero
  before large numbers. In Peregrine, both engines give the same.
- Polars takes a sorted column for sorted after `cast(..., wrap_numerical=True)`, even if values
  wrapped around, so that a later sort does nothing. Peregrine sorts it.
- After `group_by_dynamic` with `group_by` and `label="datapoint"`, Polars takes the column of times
  for sorted, although they are only sorted within each group. A later sort by it does nothing, and
  a second `group_by_dynamic` loses rows. Peregrine sorts them.
- `group_by` with a Series of one row as the only key and `len()` as the only result counts one
  row in a `LazyFrame` of Polars, and all rows in a `DataFrame`. Peregrine always counts all rows.
- `df.select(pl.int_ranges(0, 3))`, and other functions that make lists of constants only, give one
  row. Polars repeats it for each part of a DataFrame that was read in several parts.
- `read_csv` and `scan_csv` also take a `separator` of several characters, such as `||`. Polars
  raises an error.
- `pl.__version__` is the version of Peregrine. Programs that compare it with a version of Polars
  should use `pl.__polars_version__`, or `pereg.as_polars`.
- There is no 64-bit runtime (`polars[rt64]`), so a frame holds at most 4.29 billion rows.
- The GPU engine and Polars Cloud are not available.

## Releases

There are wheels for Linux on x86-64 and ARM, and for Windows on x86-64. Processors of the x86-64
kind need AVX2, as those since about 2015 have. A wheel works with Python 3.10 and all later
versions, except builds without the GIL. Those for Linux need glibc 2.17 or later, as in every
distribution since 2014, but not Alpine.

Peregrine has version numbers of its own, starting with 0.0.1. `pl.__version__` is that of Peregrine,
and `pl.__polars_version__` that of the Polars it is based on. With `pereg.as_polars`,
`polars.__version__` is the latter, as many packages refuse old versions of Polars. The very first
release still had the number of Polars, 2.2.0. It is older than 0.0.1 and has been withdrawn, so pip
no longer installs it. Where it is installed already, `pip install 'pereg<2'` replaces it.

[CI](https://github.com/g21589/Peregrine/actions/workflows/ci.yml) checks every pull request. If it
changes the package, this builds the wheels, runs the tests of Polars with them, and keeps them with
the run. To release a version:

1. Change it in `py-polars/pyproject.toml`, in a pull request. PyPI does not take a version twice.
2. Start [Publish](https://github.com/g21589/Peregrine/actions/workflows/publish.yml) on `main` with
   `release`, or push the tag: `git tag 0.0.7 && git push origin 0.0.7`.

This builds and tests the wheels, installs them on every version of Python, tags the commit, uploads
the wheels to PyPI, installs them again from there, and adds them to a
[release on GitHub](https://github.com/g21589/Peregrine/releases). Without `release`, it only builds
and tests, on any branch.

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
the next merge needs. Last, change `POLARS_VERSION` in `acceptance/__init__.py` and the versions of
Polars that the workflows and `acceptance/` install.

## License

[MIT](LICENSE), like Polars, whose makers wrote most of the code. Peregrine is an independent project,
not affiliated with or endorsed by them. Report problems with it
[in this repository](https://github.com/g21589/Peregrine/issues), not to Polars.
