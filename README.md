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
- Going through the rows, with `iter_rows`, `iter_slices` or slices in a loop, reads some of them at
  a time, and only the columns that the program uses. If a program takes rows from all over the place
  many times, the contents are read into memory.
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
- `join_where` compares the rows of a file with each range if there are at most 32 of them, and keeps
  none. With more ranges it sorts the rows. `align_frames` sorts the DataFrames by their keys and
  goes through them together.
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
and `pereg` 0.0.6 plus [the changes since](https://github.com/g21589/Peregrine/pull/45). Each
operation is one line of code, measured on its own together with reading the table that it uses:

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
  January 2027. [`acceptance/`](acceptance/README.md#running) runs it again.

<!-- comparison: start -->

| | Memory saved (median) | Save 80% or more | Speed (median) | Slower |
|---|--:|--:|--:|--:|
| Reading files | 87% | 8 of 12 | 1.2× | 0 of 12 |
| Writing files, and converting to and from other formats | 91% | 20 of 34 | 1.3× | 0 of 34 |
| DataFrames: rows and columns | 96% | 89 of 90 | 2.1× | 0 of 90 |
| Joins, and putting tables together | 92% | 23 of 23 | 1.7× | 0 of 23 |
| Groups: methods of `group_by` | 96% | 24 of 24 | 3.0× | 0 of 24 |
| Statistics of 500 groups, `df.group_by("key_low").agg(…)` | 98% | 46 of 46 | 4.1× | 0 of 46 |
| Statistics of 5 million groups, `df.group_by("key_high").agg(…)` | 96% | 46 of 46 | 3.0× | 0 of 46 |
| Window functions, `df.select(…)` | 93% | 17 of 17 | 2.3× | 0 of 17 |
| Expressions: arithmetic, `df.select(…)` | 98% | 47 of 47 | 4.0× | 0 of 47 |
| Expressions: comparisons and conditions, `df.select(…)` | 99% | 27 of 27 | 4.2× | 0 of 27 |
| Expressions: statistics of a column, `df.select(…)` | 99% | 48 of 48 | 4.7× | 0 of 48 |
| Expressions: order and selection, `df.select(…)` | 95% | 38 of 38 | 4.1× | 0 of 38 |
| Expressions: running and moving values, `df.select(…)` | 98% | 39 of 39 | 3.7× | 0 of 39 |
| Expressions: missing values, conversions and own functions, `df.select(…)` | 98% | 24 of 24 | 3.5× | 0 of 24 |
| Text: `.str`, `text.select(…)` | 97% | 48 of 49 | 3.1× | 0 of 49 |
| Dates and times: `.dt`, `types.select(…)` | 98% | 47 of 47 | 3.9× | 0 of 47 |
| Lists: `.list`, `nested.select(…)` | 97% | 44 of 44 | 3.8× | 0 of 44 |
| Arrays: `.arr`, `nested.select(…)` | 98% | 32 of 32 | 4.8× | 0 of 32 |
| Structs, maps, categories and binary data: `.struct`, `.map`, `.cat`, `.bin` | 98% | 33 of 33 | 3.7× | 0 of 33 |
| Single columns: `df["price"]` | 98% | 32 of 32 | 4.4× | 0 of 32 |
| Functions | 98% | 40 of 45 | 3.7× | 0 of 45 |
| Lazy queries | 79% | no goal | 1.0× | 1 of 19 |
| Whole programs | 95% | 35 of 36 | 2.3× | 0 of 40 |
| The 22 queries of TPC-H | 96% | 19 of 20 | 3.2× | 0 of 20 |
| **All single operations, except lazy queries** | 97% | 772 of 797 | 3.6× | 0 of 797 |

2 operations save less than half of the memory that Polars takes, the least first:

- `pl.from_arrow(df.to_arrow())`
- `df.to_arrow()`

No operation takes 1.5 times as long as with Polars, and more than 50 ms longer.

All results:

<details>
<summary><b>Reading files</b> (12)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.read_parquet("fact.parquet")` | 1,888 | 107 | 94% | 0.85 | 0.57 | 1.5× |
| `pl.read_parquet("fact.parquet", columns=["id", "price"])` | 332 | 44 | 87% | 0.22 | 0.21 | 1.0× |
| `pl.read_parquet("fact_parts/*.parquet")` | 1,885 | 116 | 94% | 0.87 | 0.57 | 1.5× |
| `pl.read_csv("fact.csv")` | 1,777 | 228 | 87% | 0.93 | 0.91 | 1.0× |
| `pl.read_csv("fact.csv", columns=["id", "price"])` | 613 | 113 | 82% | 0.36 | 0.38 | 1.0× |
| `pl.read_ipc("fact.arrow")` | 2,431 | 122 | 95% | 0.90 | 0.70 | 1.3× |
| `pl.read_ipc_stream("fact.arrows")` | 1,750 | 383 | **78%** | 2.43 | 2.35 | 1.0× |
| `pl.read_ndjson("fact.ndjson")` | 1,562 | 171 | 89% | 0.88 | 0.74 | 1.2× |
| `pl.read_json("fact.json")` | 3,050 | 151 | 95% | 2.45 | 0.91 | 2.7× |
| `pl.read_lines("fact.csv")` | 1,338 | 430 | **68%** | 1.13 | 1.11 | 1.0× |
| `pl.read_avro("fact.avro")` | 824 | 174 | **79%** | 1.21 | 0.56 | 2.2× |
| `pl.read_database("SELECT * FROM fact", sqlite3.connect("fact.sqlite"))` | 1,094 | 295 | **73%** | 4.42 | 3.84 | 1.2× |

</details>

<details>
<summary><b>Writing files, and converting to and from other formats</b> (34)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `df.write_parquet("out.parquet")` | 1,902 | 71 | 96% | 1.96 | 1.74 | 1.1× |
| `df.write_csv("out.csv")` | 1,878 | 118 | 94% | 2.18 | 1.83 | 1.2× |
| `df.write_ipc("out.arrow")` | 1,883 | 141 | 93% | 1.27 | 0.98 | 1.3× |
| `df.write_ipc_stream("out.arrows")` | 3,309 | 218 | 93% | 1.51 | 0.95 | 1.6× |
| `df.write_ndjson("out.ndjson")` | 1,885 | 142 | 92% | 2.84 | 2.54 | 1.1× |
| `df.write_json("out.json")` | 1,907 | 167 | 91% | 6.76 | 6.29 | 1.1× |
| `df.write_avro("out.avro")` | 1,905 | 150 | 92% | 2.65 | 2.35 | 1.1× |
| `len(df.serialize())` | 4,956 | 1,902 | **62%** | 1.71 | 1.31 | 1.3× |
| `pl.DataFrame.deserialize(io.BytesIO(df.serialize()))` | 5,648 | 2,098 | **63%** | 3.19 | 2.54 | 1.3× |
| `df.to_arrow()` | 2,721 | 1,658 | **39%** | 0.77 | 0.57 | 1.4× |
| `df.to_pandas()` | 4,821 | 1,959 | **59%** | 0.96 | 0.96 | 1.0× |
| `df.select("id", "price", "qty").to_numpy()` | 2,792 | 508 | 82% | 0.65 | 0.29 | 2.3× |
| `df["price"].to_numpy()` | 2,020 | 180 | 91% | 0.60 | 0.13 | 4.6× |
| `df["price"].to_pandas()` | 2,180 | 180 | 92% | 0.56 | 0.10 | 5.5× |
| `df["price"].to_arrow()` | 2,027 | 182 | 91% | 0.59 | 0.12 | 4.9× |
| `df["price"].to_list()` | 2,589 | 757 | **71%** | 0.90 | 0.36 | 2.5× |
| `df.to_dict()` | 1,887 | 71 | 96% | 0.93 | 0.72 | 1.3× |
| `df.head(1_000_000).to_dicts()` | 2,466 | 765 | **69%** | 1.72 | 1.26 | 1.4× |
| `df.to_struct()` | 1,883 | 133 | 93% | 0.86 | 0.69 | 1.2× |
| `df.to_series(3)` | 1,875 | 32 | 98% | 0.56 | 0.14 | 4.1× |
| `df.to_init_repr()` | 1,870 | 10 | 99% | 0.52 | 0.02 | 31.1× |
| `df.head(1_000_000).rows()` | 2,245 | 516 | **77%** | 1.27 | 0.83 | 1.5× |
| `df.head(1_000_000).rows_by_key("key_low")` | 2,195 | 463 | **79%** | 1.17 | 0.80 | 1.5× |
| `sum(qty for (qty,) in df.select("qty").iter_rows())` | 1,869 | 22 | 99% | 1.76 | 1.46 | 1.2× |
| `sum(part["qty"].sum() for part in df.iter_slices(100_000))` | 1,873 | 20 | 99% | 0.50 | 0.04 | 11.7× |
| `[column.null_count() for column in df.iter_columns()]` | 1,872 | 46 | 98% | 0.49 | 0.40 | 1.2× |
| `pl.from_arrow(df.to_arrow())` | 3,334 | 2,254 | **32%** | 1.15 | 0.97 | 1.2× |
| `pl.from_pandas(df.to_pandas())` | 5,139 | 2,285 | **56%** | 1.57 | 1.62 | 1.0× |
| `pl.from_numpy(df.select("id", "qty").to_numpy(), schema=["id", "qty"])` | 2,330 | 346 | 85% | 0.67 | 0.25 | 2.7× |
| `pl.from_dataframe(df.select("id", "price").to_arrow())` | 2,189 | 642 | **71%** | 0.63 | 0.29 | 2.1× |
| `pl.from_dict(df.to_dict())` | 1,890 | 110 | 94% | 0.82 | 0.54 | 1.5× |
| `pl.from_dicts(df.head(1_000_000).to_dicts())` | 2,549 | 768 | **70%** | 2.42 | 2.01 | 1.2× |
| `pl.from_records(df.head(1_000_000).rows(), orient="row")` | 2,288 | 518 | **77%** | 2.10 | 1.73 | 1.2× |
| `pl.json_normalize(df.select("id", "qty").head(1_000_000).to_dicts())` | 2,259 | 471 | **79%** | 1.48 | 1.02 | 1.5× |

</details>

<details>
<summary><b>DataFrames: rows and columns</b> (90)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `df.filter(pl.col("price") > 50)` | 2,128 | 50 | 98% | 0.64 | 0.40 | 1.6× |
| `df.filter(pl.col("category") == "category_7")` | 1,885 | 34 | 98% | 0.52 | 0.35 | 1.5× |
| `df.filter(pl.col("user").str.contains("99"))` | 1,948 | 53 | 97% | 0.61 | 0.43 | 1.4× |
| `df.filter(pl.col("price") > pl.col("price").mean())` | 2,292 | 61 | 97% | 0.71 | 0.48 | 1.5× |
| `df.filter(df["price"] > 50)` | 2,126 | 48 | 98% | 0.66 | 0.41 | 1.6× |
| `df.remove(pl.col("price") > 50)` | 3,026 | 100 | 97% | 0.94 | 0.55 | 1.7× |
| `df.select("id", "price")` | 1,875 | 44 | 98% | 0.56 | 0.19 | 2.9× |
| `df.select(total=pl.col("price") * pl.col("qty"))` | 2,031 | 36 | 98% | 0.56 | 0.15 | 3.7× |
| `df.select_seq(total=pl.col("price") * pl.col("qty"))` | 2,025 | 34 | 98% | 0.59 | 0.14 | 4.2× |
| `df.with_columns(total=pl.col("price") * pl.col("qty"))` | 2,053 | 157 | 92% | 0.86 | 0.61 | 1.4× |
| `df.with_columns_seq(total=pl.col("price") * pl.col("qty"))` | 2,045 | 156 | 92% | 0.88 | 0.58 | 1.5× |
| `df.with_row_index()` | 1,973 | 181 | 91% | 0.85 | 0.67 | 1.3× |
| `df.drop("user", "category")` | 1,874 | 59 | 97% | 0.58 | 0.31 | 1.9× |
| `df.drop_in_place("user")` | 1,876 | 72 | 96% | 0.66 | 0.25 | 2.7× |
| `df.get_column("price")` | 1,872 | 31 | 98% | 0.51 | 0.13 | 3.9× |
| `df.get_columns()` | 1,885 | 76 | 96% | 0.88 | 0.68 | 1.3× |
| `df.insert_column(0, (pl.col("qty") * 2).alias("double"))` | 1,971 | 155 | 92% | 0.81 | 0.56 | 1.4× |
| `df.replace_column(4, df["qty"] * 2)` | 1,968 | 214 | 89% | 0.82 | 0.65 | 1.3× |
| `df.hstack(df.select(double=pl.col("qty") * 2))` | 1,974 | 213 | 89% | 0.82 | 0.67 | 1.2× |
| `df.cast({"qty": pl.Float64, "id": pl.String})` | 2,298 | 142 | 94% | 1.56 | 0.61 | 2.5× |
| `df.match_to_schema(df.schema)` | 1,894 | 109 | 94% | 0.79 | 0.51 | 1.5× |
| `df.map_columns("price", lambda column: column * 2)` | 2,038 | 150 | 93% | 0.82 | 0.55 | 1.5× |
| `df.head(1_000_000).map_rows(lambda row: (row[0], row[4] * 2))` | 1,870 | 136 | 93% | 1.11 | 0.69 | 1.6× |
| `df.sort("price")` | 4,693 | 433 | 91% | 2.54 | 1.62 | 1.6× |
| `df.sort("key_high")` | 4,712 | 435 | 91% | 2.47 | 1.62 | 1.5× |
| `df.sort("user")` | 4,860 | 429 | 91% | 5.66 | 1.92 | 3.0× |
| `df.sort("key_low", "price", descending=[False, True])` | 4,941 | 437 | 91% | 2.90 | 2.04 | 1.4× |
| `df.select("price").sort("price")` | 2,178 | 57 | 97% | 0.81 | 0.17 | 4.8× |
| `df.is_sorted("ts")` | 1,872 | 25 | 99% | 0.55 | 0.12 | 4.6× |
| `df.top_k(100, by=["price", "id"])` | 4,172 | 82 | 98% | 1.40 | 0.35 | 3.9× |
| `df.bottom_k(100, by=["price", "id"])` | 4,168 | 78 | 98% | 1.41 | 0.36 | 3.9× |
| `df.reverse()` | 3,664 | 395 | 89% | 1.35 | 1.37 | 1.0× |
| `df.head(1000)` | 1,872 | 11 | 99% | 0.52 | 0.01 | 36.7× |
| `df.tail(1000)` | 1,872 | 9 | 100% | 0.52 | 0.01 | 48.8× |
| `df.slice(df.height // 4, df.height // 2)` | 1,871 | 109 | 94% | 0.69 | 0.32 | 2.1× |
| `df.gather(np.arange(0, df.height, 3)[::-1])` | 2,515 | 322 | 87% | 1.38 | 1.10 | 1.3× |
| `df.gather_every(3)` | 2,398 | 103 | 96% | 0.72 | 0.50 | 1.4× |
| `df.row(1000)` | 1,869 | 10 | 99% | 0.49 | 0.01 | 45.0× |
| `df.row(by_predicate=pl.col("id") == 1000)` | 1,874 | 12 | 99% | 0.53 | 0.01 | 39.8× |
| `df.item(1000, "price")` | 1,876 | 7 | 100% | 0.52 | 0.01 | 57.1× |
| `df.sample(fraction=0.1, seed=1)` | 2,105 | 278 | 87% | 0.92 | 0.73 | 1.3× |
| `df.sample(fraction=1.0, shuffle=True, seed=1)` | 3,579 | 845 | **76%** | 4.06 | 2.93 | 1.4× |
| `df.shift(1)` | 1,899 | 134 | 93% | 0.92 | 0.61 | 1.5× |
| `df.unique("key_low")` | 3,374 | 64 | 98% | 0.78 | 0.55 | 1.4× |
| `df.unique("user", keep="first", maintain_order=True)` | 4,496 | 189 | 96% | 2.12 | 1.11 | 1.9× |
| `df.unique()` | 7,817 | 112 | 99% | 3.30 | 0.67 | 4.9× |
| `df.n_unique("user")` | 2,019 | 189 | 91% | 2.88 | 0.63 | 4.6× |
| `df.n_unique()` | 7,364 | 25 | 100% | 4.29 | 0.13 | 33.1× |
| `df.select("key_high", "qty").is_duplicated()` | 5,230 | 165 | 97% | 1.49 | 0.57 | 2.6× |
| `df.select("key_high", "qty").is_unique()` | 5,169 | 165 | 97% | 1.52 | 0.55 | 2.8× |
| `df.drop_nulls()` | 3,190 | 101 | 97% | 1.04 | 0.67 | 1.5× |
| `df.drop_nans()` | 1,893 | 197 | 90% | 0.89 | 0.62 | 1.4× |
| `df.fill_null(0)` | 2,045 | 148 | 93% | 0.89 | 0.59 | 1.5× |
| `df.fill_null(strategy="forward")` | 3,241 | 188 | 94% | 1.07 | 0.65 | 1.7× |
| `df.fill_nan(0)` | 1,891 | 148 | 92% | 0.88 | 0.61 | 1.4× |
| `df.select("id", "price").interpolate()` | 2,329 | 260 | 89% | 0.75 | 0.24 | 3.1× |
| `df.null_count()` | 1,871 | 52 | 97% | 0.52 | 0.40 | 1.3× |
| `df.count()` | 1,872 | 55 | 97% | 0.52 | 0.39 | 1.3× |
| `df.select("price", "qty").sum()` | 1,873 | 24 | 99% | 0.54 | 0.11 | 5.0× |
| `df.select("price", "qty").mean()` | 1,874 | 24 | 99% | 0.55 | 0.12 | 4.7× |
| `df.select("price", "qty").median()` | 1,903 | 115 | 94% | 0.53 | 0.18 | 3.0× |
| `df.min()` | 1,873 | 50 | 97% | 0.63 | 0.43 | 1.5× |
| `df.max()` | 1,874 | 56 | 97% | 0.68 | 0.47 | 1.5× |
| `df.select("price", "qty").std()` | 1,873 | 25 | 99% | 0.54 | 0.13 | 4.3× |
| `df.select("price", "qty").var()` | 1,869 | 23 | 99% | 0.57 | 0.12 | 4.6× |
| `df.select("price", "qty").quantile(0.9)` | 1,897 | 115 | 94% | 0.57 | 0.17 | 3.3× |
| `df.select("price", "qty").product()` | 2,027 | 93 | 95% | 0.61 | 0.16 | 3.9× |
| `df.select("price", "qty", "key_low").drop_nulls().corr()` | 3,328 | 491 | 85% | 1.05 | 0.48 | 2.2× |
| `df.describe()` | 2,044 | 133 | 93% | 0.85 | 0.78 | 1.1× |
| `df.select("price", "qty", "key_low").sum_horizontal()` | 2,040 | 53 | 97% | 0.60 | 0.16 | 3.7× |
| `df.select("price", "qty", "key_low").mean_horizontal()` | 2,045 | 51 | 98% | 0.62 | 0.19 | 3.2× |
| `df.select("price", "qty", "key_low").min_horizontal()` | 2,042 | 51 | 98% | 0.58 | 0.16 | 3.6× |
| `df.select("price", "qty", "key_low").max_horizontal()` | 2,044 | 52 | 97% | 0.59 | 0.15 | 3.9× |
| `df.select("price", "qty", "key_low").fold(lambda a, b: a + b)` | 2,342 | 43 | 98% | 0.71 | 0.16 | 4.3× |
| `df.hash_rows()` | 2,179 | 279 | 87% | 0.67 | 0.62 | 1.1× |
| `df.equals(pl.read_parquet("fact.parquet"))` | 3,691 | 137 | 96% | 1.36 | 0.80 | 1.7× |
| `df.estimated_size()` | 1,873 | 73 | 96% | 0.58 | 0.40 | 1.4× |
| `df.rechunk()` | 3,243 | 109 | 97% | 1.04 | 0.57 | 1.8× |
| `df.shrink_to_fit()` | 3,219 | 107 | 97% | 1.35 | 0.56 | 2.4× |
| `df.glimpse(return_type="string")` | 1,871 | 10 | 99% | 0.51 | 0.02 | 30.0× |
| `df.pivot("key_low", index="category", values="price", aggregate_function="mean")` | 2,860 | 249 | 91% | 3.18 | 0.57 | 5.6× |
| `df.unpivot(on=["price", "qty"], index="id")` | 3,238 | 55 | 98% | 1.11 | 0.35 | 3.2× |
| `df.select("price").unstack(step=df.height // 10)` | 1,873 | 188 | 90% | 0.56 | 0.13 | 4.2× |
| `df.select("price", "qty").head(1000).transpose()` | 1,873 | 10 | 99% | 0.52 | 0.01 | 60.4× |
| `df.select("category").to_dummies()` | 5,728 | 255 | 96% | 2.49 | 1.83 | 1.4× |
| `nested.select("id", "numbers").explode("numbers")` | 3,151 | 140 | 96% | 1.59 | 0.40 | 4.0× |
| `nested.select("id", "point").unnest("point")` | 2,430 | 150 | 94% | 1.00 | 0.41 | 2.4× |
| `df.select("ts", "price").unique("ts", keep="first", maintain_order=True).upsample("ts", every="1s")` | 4,172 | 225 | 95% | 3.12 | 1.41 | 2.2× |
| `df.partition_by("category")` | 4,770 | 429 | 91% | 2.42 | 1.98 | 1.2× |
| `df.sql("SELECT category, MAX(price) FROM self GROUP BY category ORDER BY category")` | 1,883 | 42 | 98% | 0.62 | 0.16 | 3.8× |

</details>

<details>
<summary><b>Joins, and putting tables together</b> (23)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `df.join(dim, on="key_high")` | 3,676 | 211 | 94% | 1.71 | 0.86 | 2.0× |
| `df.join(dim, on="key_high", how="left")` | 2,906 | 219 | 92% | 1.53 | 0.88 | 1.7× |
| `df.join(dim, on="key_high", how="right")` | 4,369 | 674 | 85% | 2.66 | 2.19 | 1.2× |
| `df.join(dim, on="key_high", how="full")` | 4,279 | 799 | 81% | 2.91 | 1.57 | 1.8× |
| `df.join(dim, on="key_high", how="semi")` | 3,380 | 180 | 95% | 1.42 | 0.72 | 2.0× |
| `df.join(dim, on="key_high", how="anti")` | 2,349 | 169 | 93% | 1.02 | 0.61 | 1.7× |
| `df.head(10_000).join(dim.head(1_000), how="cross")` | 2,912 | 105 | 96% | 0.84 | 0.16 | 5.2× |
| `df.join(df.group_by("user").len(), on="user")` | 4,510 | 505 | 89% | 3.72 | 1.94 | 1.9× |
| `df.join_asof(df.gather_every(10).select("ts", last="price"), on="ts")` | 2,247 | 208 | 91% | 1.36 | 0.99 | 1.4× |
| `df.join_asof(df.gather_every(10).select("ts", "key_low", last="price"), on="ts", by="key_low")` | 2,335 | 243 | 90% | 1.48 | 1.31 | 1.1× |
| `df.join_where(pl.DataFrame({"low": [0, 90], "high": [10, 100]}), pl.col("qty") >= pl.col("low"), pl.col("qty") < pl.col("high"))` | 3,692 | 162 | 96% | 4.37 | 0.54 | 8.1× |
| `df.update(dim.select("key_high", price="weight"), on="key_high")` | 3,987 | 193 | 95% | 1.62 | 0.80 | 2.0× |
| `df.merge_sorted(df.gather_every(3), key="id")` | 4,667 | 835 | 82% | 2.96 | 2.34 | 1.3× |
| `df.vstack(df)` | 1,891 | 122 | 94% | 1.20 | 1.11 | 1.1× |
| `df.head(df.height // 2).extend(df.tail(df.height // 2))` | 2,629 | 148 | 94% | 1.16 | 0.62 | 1.9× |
| `pl.concat([df, df])` | 1,892 | 120 | 94% | 1.20 | 1.08 | 1.1× |
| `pl.concat([df, dim], how="diagonal")` | 1,966 | 152 | 92% | 1.00 | 0.66 | 1.5× |
| `pl.concat([df, dim], how="diagonal_relaxed")` | 1,969 | 155 | 92% | 1.04 | 0.67 | 1.5× |
| `pl.concat([df, df.select(double=pl.col("qty") * 2)], how="horizontal")` | 1,973 | 178 | 91% | 0.89 | 0.73 | 1.2× |
| `pl.concat([df.select("key_high", "price").unique("key_high", keep="first"), dim], how="align")` | 2,876 | 357 | 88% | 2.03 | 0.85 | 2.4× |
| `pl.union([df, df])` | 1,889 | 113 | 94% | 1.21 | 1.09 | 1.1× |
| `pl.merge_sorted([df, df.gather_every(3)], key="id")` | 4,669 | 913 | 80% | 2.93 | 2.46 | 1.2× |
| `pl.align_frames(df.select("id", "price"), df.gather_every(3).select("id", "qty"), on="id")` | 4,080 | 420 | 90% | 3.02 | 1.21 | 2.5× |

</details>

<details>
<summary><b>Groups: methods of <code>group_by</code></b> (24)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `df.group_by("key_low").agg(pl.col("price").mean(), pl.col("qty").sum(), pl.len())` | 1,881 | 37 | 98% | 0.60 | 0.16 | 3.7× |
| `df.group_by("category").agg(pl.col("price").mean(), pl.col("qty").sum(), pl.len())` | 1,885 | 50 | 97% | 0.63 | 0.18 | 3.5× |
| `df.group_by("key_low", "category").agg(pl.col("price").mean(), pl.len())` | 4,462 | 224 | 95% | 1.20 | 0.36 | 3.3× |
| `df.group_by("user").agg(pl.col("price").mean(), pl.len())` | 4,512 | 219 | 95% | 2.31 | 0.85 | 2.7× |
| `df.group_by("key_low").all()` | 4,790 | 789 | 84% | 2.57 | 2.17 | 1.2× |
| `df.group_by("key_low").first()` | 1,896 | 79 | 96% | 0.71 | 0.48 | 1.5× |
| `df.group_by("key_low").last()` | 1,897 | 82 | 96% | 0.70 | 0.53 | 1.3× |
| `df.group_by("key_low").head(2)` | 3,374 | 56 | 98% | 0.83 | 0.43 | 1.9× |
| `df.group_by("key_low").tail(2)` | 3,371 | 59 | 98% | 0.82 | 0.45 | 1.8× |
| `df.group_by("key_low").len()` | 3,366 | 24 | 99% | 0.59 | 0.09 | 6.2× |
| `df.select("key_low", "price", "qty").group_by("key_low").sum()` | 1,872 | 37 | 98% | 0.59 | 0.16 | 3.6× |
| `df.select("key_low", "price", "qty").group_by("key_low").mean()` | 2,306 | 37 | 98% | 0.86 | 0.17 | 5.1× |
| `df.select("key_low", "price", "qty").group_by("key_low").median()` | 2,307 | 127 | 95% | 0.77 | 0.28 | 2.7× |
| `df.select("key_low", "price", "qty").group_by("key_low").quantile(0.9)` | 2,312 | 127 | 95% | 0.78 | 0.29 | 2.6× |
| `df.group_by("key_low").min()` | 1,895 | 78 | 96% | 0.70 | 0.53 | 1.3× |
| `df.group_by("key_low").max()` | 1,898 | 80 | 96% | 0.70 | 0.53 | 1.3× |
| `df.group_by("key_low").n_unique()` | 3,374 | 582 | 83% | 1.79 | 1.49 | 1.2× |
| `df.group_by("key_high").having(pl.len() > 6).agg(pl.col("price").sum())` | 3,909 | 141 | 96% | 1.42 | 0.44 | 3.3× |
| `df.group_by("key_low").map_groups(lambda group: group.head(1))` | 3,650 | 435 | 88% | 4.28 | 0.90 | 4.8× |
| `[(key, group["qty"].sum()) for (key,), group in df.group_by("category", maintain_order=True)]` | 3,881 | 146 | 96% | 1.45 | 0.34 | 4.2× |
| `df.group_by("key_low", maintain_order=True).agg(pl.col("price").max())` | 3,366 | 39 | 99% | 0.59 | 0.16 | 3.7× |
| `df.group_by_dynamic("ts", every="1h").agg(pl.col("price").max())` | 3,242 | 36 | 99% | 0.75 | 0.19 | 3.9× |
| `df.group_by_dynamic("ts", every="1d", group_by="category").agg(pl.col("price").max())` | 6,347 | 351 | 94% | 5.27 | 0.56 | 9.4× |
| `df.rolling("ts", period="1m").agg(pl.col("price").max())` | 3,577 | 158 | 96% | 1.61 | 0.64 | 2.5× |

</details>

<details>
<summary><b>Statistics of 500 groups, <code>df.group_by("key_low").agg(…)</code></b> (46)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").sum()` | 1,876 | 34 | 98% | 0.57 | 0.15 | 3.8× |
| `pl.col("price").mean()` | 1,878 | 34 | 98% | 0.58 | 0.15 | 3.8× |
| `pl.col("price").median()` | 3,370 | 97 | 97% | 0.82 | 0.25 | 3.3× |
| `pl.col("price").min()` | 3,368 | 36 | 99% | 0.56 | 0.15 | 3.8× |
| `pl.col("price").max()` | 1,876 | 37 | 98% | 0.57 | 0.16 | 3.6× |
| `pl.col("price").std()` | 3,370 | 34 | 99% | 0.87 | 0.16 | 5.4× |
| `pl.col("price").var()` | 3,367 | 34 | 99% | 0.93 | 0.15 | 6.2× |
| `pl.col("price").quantile(0.9)` | 3,369 | 96 | 97% | 0.90 | 0.24 | 3.7× |
| `pl.col("price").skew()` | 3,371 | 35 | 99% | 0.85 | 0.16 | 5.5× |
| `pl.col("price").kurtosis()` | 3,369 | 35 | 99% | 0.94 | 0.16 | 6.0× |
| `pl.col("price").product()` | 3,510 | 96 | 97% | 1.02 | 0.24 | 4.3× |
| `pl.col("price").count()` | 3,374 | 36 | 99% | 0.84 | 0.14 | 6.0× |
| `pl.col("price").null_count()` | 3,369 | 36 | 99% | 0.84 | 0.14 | 6.1× |
| `pl.col("price").has_nulls()` | 3,371 | 35 | 99% | 0.80 | 0.14 | 5.9× |
| `pl.col("price").n_unique()` | 3,374 | 143 | 96% | 1.04 | 0.37 | 2.8× |
| `pl.col("price").approx_n_unique()` | 3,513 | 96 | 97% | 1.03 | 0.26 | 4.0× |
| `pl.col("price").first()` | 1,875 | 32 | 98% | 0.59 | 0.15 | 4.0× |
| `pl.col("price").last()` | 1,874 | 34 | 98% | 0.58 | 0.16 | 3.7× |
| `pl.col("price").arg_min()` | 3,368 | 95 | 97% | 0.84 | 0.24 | 3.5× |
| `pl.col("price").arg_max()` | 3,369 | 98 | 97% | 0.88 | 0.23 | 3.8× |
| `pl.col("price").min_by("id")` | 3,363 | 45 | 99% | 0.89 | 0.20 | 4.5× |
| `pl.col("price").max_by("id")` | 3,373 | 51 | 98% | 0.82 | 0.22 | 3.7× |
| `pl.col("price").sort_by("ts").last()` | 3,371 | 45 | 99% | 0.88 | 0.23 | 3.9× |
| `pl.col("price").top_k(3)` | 3,503 | 97 | 97% | 1.11 | 0.27 | 4.1× |
| `pl.col("price").bottom_k(3)` | 3,512 | 99 | 97% | 1.10 | 0.28 | 4.0× |
| `pl.col("price").head(3)` | 3,375 | 32 | 99% | 0.85 | 0.14 | 6.2× |
| `pl.col("price").tail(3)` | 3,371 | 33 | 99% | 0.78 | 0.13 | 5.8× |
| `pl.col("price").implode()` | 3,658 | 179 | 95% | 1.06 | 0.38 | 2.8× |
| `pl.col("price").sort()` | 3,681 | 167 | 95% | 1.39 | 0.48 | 2.9× |
| `pl.col("price").cum_sum()` | 3,955 | 203 | 95% | 1.23 | 0.42 | 3.0× |
| `pl.col("price").rank()` | 3,882 | 180 | 95% | 1.71 | 0.62 | 2.7× |
| `pl.col("price").filter(pl.col("qty") > 50).sum()` | 1,877 | 61 | 97% | 0.59 | 0.17 | 3.4× |
| `(pl.col("price") * pl.col("qty")).sum()` | 3,659 | 38 | 99% | 0.63 | 0.16 | 3.9× |
| `(pl.col("qty") > 98).any()` | 3,372 | 27 | 99% | 0.84 | 0.10 | 8.8× |
| `(pl.col("qty") > 1).all()` | 3,371 | 28 | 99% | 0.84 | 0.10 | 8.0× |
| `pl.col("qty").mode().min()` | 3,434 | 72 | 98% | 0.94 | 0.19 | 5.0× |
| `pl.col("qty").entropy()` | 3,437 | 36 | 99% | 0.96 | 0.13 | 7.4× |
| `pl.col("qty").bitwise_and()` | 3,372 | 29 | 99% | 0.84 | 0.10 | 8.1× |
| `pl.col("qty").bitwise_or()` | 3,371 | 29 | 99% | 0.82 | 0.11 | 7.7× |
| `pl.col("qty").bitwise_xor()` | 3,368 | 29 | 99% | 0.81 | 0.11 | 7.4× |
| `pl.corr("price", "qty")` | 3,797 | 129 | 97% | 1.29 | 0.30 | 4.4× |
| `pl.cov("price", "qty")` | 3,797 | 133 | 97% | 1.24 | 0.30 | 4.1× |
| `pl.col("category").n_unique()` | 3,377 | 195 | 94% | 0.90 | 0.31 | 2.9× |
| `pl.col("category").max()` | 1,879 | 39 | 98% | 0.58 | 0.11 | 5.4× |
| `pl.col("category").first()` | 1,882 | 36 | 98% | 0.57 | 0.11 | 5.2× |
| `pl.len()` | 1,876 | 23 | 99% | 0.57 | 0.10 | 5.9× |

</details>

<details>
<summary><b>Statistics of 5 million groups, <code>df.group_by("key_high").agg(…)</code></b> (46)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").sum()` | 3,862 | 156 | 96% | 1.41 | 0.46 | 3.0× |
| `pl.col("price").mean()` | 3,859 | 152 | 96% | 1.36 | 0.46 | 3.0× |
| `pl.col("price").median()` | 3,859 | 149 | 96% | 1.39 | 0.51 | 2.7× |
| `pl.col("price").min()` | 3,857 | 143 | 96% | 1.38 | 0.45 | 3.1× |
| `pl.col("price").max()` | 3,799 | 144 | 96% | 1.39 | 0.47 | 3.0× |
| `pl.col("price").std()` | 3,844 | 157 | 96% | 1.42 | 0.49 | 2.9× |
| `pl.col("price").var()` | 3,864 | 155 | 96% | 1.41 | 0.50 | 2.8× |
| `pl.col("price").quantile(0.9)` | 3,848 | 144 | 96% | 1.49 | 0.52 | 2.9× |
| `pl.col("price").skew()` | 3,800 | 164 | 96% | 1.56 | 0.53 | 2.9× |
| `pl.col("price").kurtosis()` | 3,863 | 160 | 96% | 1.47 | 0.52 | 2.8× |
| `pl.col("price").product()` | 5,438 | 167 | 97% | 3.88 | 1.37 | 2.8× |
| `pl.col("price").count()` | 3,802 | 150 | 96% | 1.38 | 0.43 | 3.2× |
| `pl.col("price").null_count()` | 3,861 | 146 | 96% | 1.30 | 0.42 | 3.1× |
| `pl.col("price").has_nulls()` | 3,850 | 143 | 96% | 1.30 | 0.45 | 2.9× |
| `pl.col("price").n_unique()` | 3,857 | 157 | 96% | 1.54 | 0.50 | 3.1× |
| `pl.col("price").approx_n_unique()` | 5,414 | 152 | 97% | 46.20 | 1.75 | 26.4× |
| `pl.col("price").first()` | 3,851 | 151 | 96% | 1.38 | 0.47 | 2.9× |
| `pl.col("price").last()` | 3,855 | 152 | 96% | 1.31 | 0.44 | 3.0× |
| `pl.col("price").arg_min()` | 3,859 | 148 | 96% | 1.34 | 0.49 | 2.8× |
| `pl.col("price").arg_max()` | 3,854 | 147 | 96% | 1.30 | 0.45 | 2.9× |
| `pl.col("price").min_by("id")` | 3,846 | 201 | 95% | 1.45 | 0.60 | 2.4× |
| `pl.col("price").max_by("id")` | 3,803 | 202 | 95% | 1.46 | 0.59 | 2.5× |
| `pl.col("price").sort_by("ts").last()` | 3,904 | 254 | 93% | 1.48 | 0.63 | 2.3× |
| `pl.col("price").top_k(3)` | 3,852 | 256 | 93% | 6.39 | 1.97 | 3.2× |
| `pl.col("price").bottom_k(3)` | 3,899 | 242 | 94% | 6.71 | 2.13 | 3.2× |
| `pl.col("price").head(3)` | 3,920 | 230 | 94% | 1.76 | 0.59 | 3.0× |
| `pl.col("price").tail(3)` | 3,925 | 230 | 94% | 1.74 | 0.57 | 3.0× |
| `pl.col("price").implode()` | 3,906 | 226 | 94% | 1.66 | 0.59 | 2.8× |
| `pl.col("price").sort()` | 3,879 | 234 | 94% | 2.47 | 1.08 | 2.3× |
| `pl.col("price").cum_sum()` | 5,794 | 266 | 95% | 3.76 | 1.17 | 3.2× |
| `pl.col("price").rank()` | 5,738 | 222 | 96% | 4.56 | 2.18 | 2.1× |
| `pl.col("price").filter(pl.col("qty") > 50).sum()` | 3,888 | 194 | 95% | 1.41 | 0.57 | 2.5× |
| `(pl.col("price") * pl.col("qty")).sum()` | 4,083 | 189 | 95% | 1.35 | 0.49 | 2.7× |
| `(pl.col("qty") > 98).any()` | 3,863 | 112 | 97% | 1.32 | 0.34 | 3.9× |
| `(pl.col("qty") > 1).all()` | 3,864 | 121 | 97% | 1.32 | 0.34 | 3.8× |
| `pl.col("qty").mode().min()` | 5,452 | 133 | 98% | 4.23 | 1.59 | 2.7× |
| `pl.col("qty").entropy()` | 5,356 | 138 | 97% | 3.43 | 1.45 | 2.4× |
| `pl.col("qty").bitwise_and()` | 3,848 | 129 | 97% | 1.69 | 0.56 | 3.0× |
| `pl.col("qty").bitwise_or()` | 3,850 | 135 | 97% | 1.81 | 0.57 | 3.2× |
| `pl.col("qty").bitwise_xor()` | 3,822 | 137 | 96% | 1.66 | 0.54 | 3.1× |
| `pl.corr("price", "qty")` | 4,090 | 200 | 95% | 4.97 | 1.42 | 3.5× |
| `pl.cov("price", "qty")` | 4,018 | 206 | 95% | 5.01 | 1.38 | 3.6× |
| `pl.col("category").n_unique()` | 3,804 | 160 | 96% | 1.53 | 0.49 | 3.1× |
| `pl.col("category").max()` | 3,856 | 155 | 96% | 1.45 | 0.53 | 2.7× |
| `pl.col("category").first()` | 3,899 | 164 | 96% | 1.34 | 0.44 | 3.1× |
| `pl.len()` | 3,848 | 121 | 97% | 1.27 | 0.26 | 4.9× |

</details>

<details>
<summary><b>Window functions, <code>df.select(…)</code></b> (17)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").sum().over("key_low")` | 2,156 | 87 | 96% | 0.79 | 0.25 | 3.2× |
| `pl.col("price").mean().over("key_low")` | 2,155 | 86 | 96% | 0.78 | 0.26 | 3.1× |
| `pl.col("price").median().over("key_low")` | 2,154 | 159 | 93% | 0.82 | 0.44 | 1.9× |
| `pl.col("price").max().over("key_low")` | 2,155 | 86 | 96% | 0.76 | 0.24 | 3.1× |
| `pl.col("price").max().over("key_high")` | 2,686 | 455 | 83% | 1.28 | 0.58 | 2.2× |
| `pl.col("price").max().over("user")` | 3,152 | 530 | 83% | 1.67 | 1.14 | 1.5× |
| `pl.col("price").max().over("key_low", "category")` | 3,212 | 320 | 90% | 1.14 | 0.53 | 2.2× |
| `pl.col("price").first().over("key_low", order_by="id")` | 2,241 | 220 | 90% | 0.88 | 0.59 | 1.5× |
| `pl.col("price").rank().over("key_low")` | 2,637 | 193 | 93% | 1.80 | 1.05 | 1.7× |
| `pl.col("price").cum_sum().over("key_low")` | 2,637 | 243 | 91% | 1.26 | 0.58 | 2.2× |
| `pl.col("price").shift(1).over("key_low")` | 2,594 | 175 | 93% | 1.23 | 0.53 | 2.3× |
| `pl.col("price").diff().over("key_high")` | 2,776 | 286 | 90% | 9.20 | 3.04 | 3.0× |
| `pl.col("price").rolling_mean(10).over("key_low")` | 2,648 | 247 | 91% | 1.36 | 0.72 | 1.9× |
| `pl.col("price").n_unique().over("key_low")` | 2,156 | 152 | 93% | 1.15 | 0.43 | 2.7× |
| `pl.col("price").fill_null(strategy="forward").over("key_low")` | 2,589 | 164 | 94% | 1.20 | 0.46 | 2.6× |
| `pl.col("price") / pl.col("price").sum().over("key_low")` | 2,280 | 224 | 90% | 0.83 | 0.24 | 3.5× |
| `pl.len().over("key_low")` | 2,079 | 65 | 97% | 0.66 | 0.15 | 4.4× |

</details>

<details>
<summary><b>Expressions: arithmetic, <code>df.select(…)</code></b> (47)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price") + pl.col("qty")` | 2,026 | 36 | 98% | 0.58 | 0.14 | 4.1× |
| `pl.col("price") - pl.col("qty")` | 2,029 | 36 | 98% | 0.59 | 0.15 | 3.9× |
| `pl.col("price") * pl.col("qty")` | 2,030 | 36 | 98% | 0.58 | 0.15 | 3.9× |
| `pl.col("price") / pl.col("qty")` | 2,040 | 36 | 98% | 0.58 | 0.15 | 4.0× |
| `pl.col("price") // pl.col("qty")` | 2,036 | 39 | 98% | 0.58 | 0.16 | 3.7× |
| `pl.col("price").truncdiv(pl.col("qty"))` | 2,037 | 36 | 98% | 0.59 | 0.15 | 4.0× |
| `pl.col("id") % pl.col("qty")` | 2,040 | 36 | 98% | 0.58 | 0.15 | 3.8× |
| `pl.col("price") ** 2` | 2,032 | 34 | 98% | 0.57 | 0.14 | 4.1× |
| `-pl.col("price")` | 2,028 | 33 | 98% | 0.59 | 0.14 | 4.1× |
| `pl.col("price").abs()` | 2,029 | 34 | 98% | 0.58 | 0.14 | 4.2× |
| `pl.col("price").sign()` | 2,028 | 34 | 98% | 0.56 | 0.14 | 4.0× |
| `pl.col("price").sqrt()` | 2,030 | 34 | 98% | 0.57 | 0.14 | 4.1× |
| `pl.col("price").cbrt()` | 2,025 | 28 | 99% | 0.66 | 0.20 | 3.3× |
| `pl.col("qty").exp()` | 2,028 | 27 | 99% | 0.62 | 0.10 | 6.1× |
| `pl.col("price").log()` | 2,028 | 32 | 98% | 0.62 | 0.16 | 3.9× |
| `pl.col("price").log10()` | 2,029 | 33 | 98% | 0.62 | 0.16 | 3.9× |
| `pl.col("price").log1p()` | 2,028 | 30 | 99% | 0.63 | 0.20 | 3.1× |
| `pl.col("qty").x_log_y(pl.col("price"))` | 2,035 | 41 | 98% | 0.61 | 0.16 | 3.7× |
| `pl.col("price").round(1)` | 2,023 | 34 | 98% | 0.61 | 0.15 | 4.0× |
| `pl.col("price").round_sig_figs(2)` | 2,030 | 29 | 99% | 0.71 | 0.26 | 2.7× |
| `pl.col("price").floor()` | 2,033 | 33 | 98% | 0.59 | 0.14 | 4.2× |
| `pl.col("price").ceil()` | 2,031 | 34 | 98% | 0.60 | 0.15 | 4.1× |
| `pl.col("price").truncate(1)` | 2,029 | 34 | 98% | 0.61 | 0.15 | 4.1× |
| `pl.col("price").clip(1, 50)` | 2,032 | 33 | 98% | 0.58 | 0.15 | 3.8× |
| `pl.col("price").sin()` | 2,027 | 30 | 99% | 0.69 | 0.23 | 3.0× |
| `pl.col("price").cos()` | 2,033 | 30 | 99% | 0.70 | 0.22 | 3.2× |
| `pl.col("price").tan()` | 2,024 | 29 | 99% | 0.70 | 0.27 | 2.6× |
| `pl.col("price").cot()` | 2,028 | 29 | 99% | 0.73 | 0.26 | 2.8× |
| `(pl.col("qty") / 100).arcsin()` | 2,039 | 30 | 99% | 0.67 | 0.17 | 3.9× |
| `(pl.col("qty") / 100).arccos()` | 2,041 | 31 | 98% | 0.68 | 0.18 | 3.8× |
| `pl.col("price").arctan()` | 2,029 | 32 | 98% | 0.64 | 0.18 | 3.6× |
| `(pl.col("qty") / 100).sinh()` | 2,041 | 31 | 98% | 0.67 | 0.16 | 4.2× |
| `(pl.col("qty") / 100).cosh()` | 2,041 | 30 | 99% | 0.62 | 0.14 | 4.3× |
| `pl.col("price").tanh()` | 2,028 | 32 | 98% | 0.64 | 0.19 | 3.3× |
| `pl.col("price").arcsinh()` | 2,025 | 31 | 98% | 0.64 | 0.18 | 3.6× |
| `pl.col("qty").arccosh()` | 2,031 | 30 | 99% | 0.64 | 0.13 | 4.9× |
| `(pl.col("qty") / 100).arctanh()` | 2,042 | 31 | 98% | 0.68 | 0.18 | 3.7× |
| `pl.col("price").degrees()` | 2,027 | 34 | 98% | 0.60 | 0.14 | 4.2× |
| `pl.col("price").radians()` | 2,029 | 34 | 98% | 0.61 | 0.14 | 4.3× |
| `(pl.col("qty") / 100).erf()` | 2,042 | 30 | 99% | 0.62 | 0.12 | 5.1× |
| `(pl.col("qty") / 100).erfc()` | 2,047 | 30 | 99% | 0.63 | 0.14 | 4.6× |
| `pl.col("id").bitwise_count_ones()` | 1,954 | 27 | 99% | 0.57 | 0.14 | 4.1× |
| `pl.col("id").bitwise_count_zeros()` | 1,952 | 26 | 99% | 0.56 | 0.13 | 4.2× |
| `pl.col("id").bitwise_leading_ones()` | 1,954 | 26 | 99% | 0.56 | 0.13 | 4.3× |
| `pl.col("id").bitwise_leading_zeros()` | 1,951 | 27 | 99% | 0.56 | 0.13 | 4.3× |
| `pl.col("id").bitwise_trailing_ones()` | 1,955 | 26 | 99% | 0.56 | 0.14 | 4.1× |
| `pl.col("id").bitwise_trailing_zeros()` | 1,952 | 27 | 99% | 0.55 | 0.14 | 4.1× |

</details>

<details>
<summary><b>Expressions: comparisons and conditions, <code>df.select(…)</code></b> (27)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("qty") == 50` | 1,878 | 15 | 99% | 0.54 | 0.07 | 8.1× |
| `pl.col("qty") != 50` | 1,876 | 14 | 99% | 0.55 | 0.06 | 8.7× |
| `pl.col("price") < 50` | 1,874 | 22 | 99% | 0.54 | 0.13 | 4.0× |
| `pl.col("price") <= 50` | 1,872 | 22 | 99% | 0.53 | 0.12 | 4.3× |
| `pl.col("price") > 50` | 1,875 | 22 | 99% | 0.54 | 0.13 | 4.2× |
| `pl.col("price") >= 50` | 1,877 | 23 | 99% | 0.55 | 0.12 | 4.5× |
| `pl.col("price").eq_missing(pl.col("qty"))` | 1,882 | 26 | 99% | 0.56 | 0.14 | 4.0× |
| `pl.col("price").ne_missing(pl.col("qty"))` | 1,885 | 26 | 99% | 0.55 | 0.13 | 4.1× |
| `(pl.col("price") > 50) & (pl.col("qty") > 50)` | 1,881 | 26 | 99% | 0.54 | 0.14 | 4.0× |
| `(pl.col("price") > 50) \| (pl.col("qty") > 50)` | 1,885 | 24 | 99% | 0.55 | 0.14 | 3.8× |
| `(pl.col("price") > 50) ^ (pl.col("qty") > 50)` | 1,879 | 24 | 99% | 0.54 | 0.14 | 3.9× |
| `~(pl.col("price") > 50)` | 1,877 | 22 | 99% | 0.54 | 0.12 | 4.4× |
| `pl.col("price").is_between(10, 50)` | 1,879 | 23 | 99% | 0.55 | 0.14 | 4.0× |
| `pl.col("price").is_close(pl.col("qty"), abs_tol=0.5)` | 1,878 | 27 | 99% | 0.58 | 0.16 | 3.6× |
| `pl.col("key_low").is_in([1, 2, 3])` | 1,877 | 16 | 99% | 0.53 | 0.06 | 9.7× |
| `pl.col("category").is_in(["category_1", "category_2"])` | 1,876 | 18 | 99% | 0.57 | 0.08 | 6.8× |
| `pl.col("price").is_null()` | 1,875 | 22 | 99% | 0.53 | 0.12 | 4.4× |
| `pl.col("price").is_not_null()` | 1,872 | 22 | 99% | 0.54 | 0.12 | 4.5× |
| `pl.col("price").is_nan()` | 1,875 | 21 | 99% | 0.54 | 0.13 | 4.1× |
| `pl.col("price").is_not_nan()` | 1,877 | 23 | 99% | 0.52 | 0.13 | 4.0× |
| `pl.col("price").is_finite()` | 1,878 | 23 | 99% | 0.53 | 0.13 | 4.2× |
| `pl.col("price").is_infinite()` | 1,875 | 22 | 99% | 0.53 | 0.12 | 4.3× |
| `pl.col("user").is_duplicated()` | 2,112 | 189 | 91% | 3.30 | 0.69 | 4.8× |
| `pl.col("user").is_unique()` | 2,115 | 187 | 91% | 3.25 | 0.69 | 4.7× |
| `pl.col("user").is_first_distinct()` | 2,032 | 190 | 91% | 2.58 | 0.66 | 3.9× |
| `pl.col("user").is_last_distinct()` | 2,366 | 188 | 92% | 2.61 | 0.65 | 4.0× |
| `pl.when(pl.col("price") > 50).then("price").otherwise("qty")` | 2,049 | 40 | 98% | 0.55 | 0.16 | 3.5× |

</details>

<details>
<summary><b>Expressions: statistics of a column, <code>df.select(…)</code></b> (48)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").sum()` | 1,870 | 19 | 99% | 0.48 | 0.11 | 4.3× |
| `pl.col("price").mean()` | 1,874 | 19 | 99% | 0.49 | 0.10 | 4.8× |
| `pl.col("price").median()` | 1,897 | 55 | 97% | 0.50 | 0.12 | 4.2× |
| `pl.col("price").min()` | 1,870 | 21 | 99% | 0.50 | 0.10 | 5.0× |
| `pl.col("user").min()` | 1,872 | 40 | 98% | 0.51 | 0.16 | 3.1× |
| `pl.col("price").max()` | 1,871 | 20 | 99% | 0.48 | 0.10 | 4.9× |
| `pl.col("user").max()` | 1,874 | 44 | 98% | 0.51 | 0.16 | 3.2× |
| `pl.col("price").std()` | 1,874 | 20 | 99% | 0.51 | 0.12 | 4.3× |
| `pl.col("price").var()` | 1,872 | 20 | 99% | 0.52 | 0.12 | 4.5× |
| `pl.col("price").quantile(0.9)` | 1,889 | 57 | 97% | 0.49 | 0.12 | 4.0× |
| `pl.col("price").approx_quantile(0.9)` | 2,169 | 21 | 99% | 0.72 | 0.24 | 2.9× |
| `pl.col("price").skew()` | 1,872 | 20 | 99% | 0.57 | 0.13 | 4.4× |
| `pl.col("price").kurtosis()` | 1,867 | 21 | 99% | 0.57 | 0.12 | 4.9× |
| `pl.col("price").product()` | 1,872 | 32 | 98% | 0.51 | 0.13 | 4.0× |
| `pl.col("qty").entropy()` | 2,178 | 26 | 99% | 0.68 | 0.09 | 7.8× |
| `pl.col("price").count()` | 1,873 | 21 | 99% | 0.50 | 0.10 | 4.9× |
| `pl.col("price").len()` | 1,874 | 6 | 100% | 0.51 | 0.00 | 133.1× |
| `pl.col("price").null_count()` | 1,875 | 20 | 99% | 0.50 | 0.09 | 5.4× |
| `pl.col("price").has_nulls()` | 1,872 | 21 | 99% | 0.50 | 0.11 | 4.4× |
| `pl.col("price").is_empty()` | 1,872 | 20 | 99% | 0.49 | 0.10 | 4.8× |
| `pl.col("ts").is_sorted()` | 1,872 | 25 | 99% | 0.52 | 0.12 | 4.3× |
| `pl.col("price").n_unique()` | 2,024 | 41 | 98% | 0.70 | 0.15 | 4.6× |
| `pl.col("key_high").n_unique()` | 2,014 | 114 | 94% | 0.79 | 0.23 | 3.5× |
| `pl.col("user").n_unique()` | 2,028 | 174 | 91% | 2.56 | 0.52 | 5.0× |
| `pl.col("user").approx_n_unique()` | 1,871 | 60 | 97% | 0.63 | 0.22 | 2.8× |
| `pl.col("price").nan_min()` | 1,871 | 21 | 99% | 0.54 | 0.11 | 4.8× |
| `pl.col("price").nan_max()` | 1,874 | 20 | 99% | 0.53 | 0.11 | 4.7× |
| `pl.col("id").min_by("price")` | 1,873 | 28 | 98% | 0.51 | 0.15 | 3.3× |
| `pl.col("id").max_by("price")` | 1,875 | 28 | 99% | 0.54 | 0.15 | 3.6× |
| `pl.col("price").arg_min()` | 1,871 | 25 | 99% | 0.51 | 0.11 | 4.7× |
| `pl.col("price").arg_max()` | 1,873 | 24 | 99% | 0.51 | 0.11 | 4.7× |
| `pl.col("price").first()` | 1,872 | 8 | 100% | 0.50 | 0.01 | 92.3× |
| `pl.col("price").last()` | 1,872 | 7 | 100% | 0.50 | 0.01 | 59.4× |
| `pl.col("price").max().item()` | 1,870 | 20 | 99% | 0.50 | 0.11 | 4.7× |
| `pl.col("key_low").mode()` | 2,002 | 28 | 99% | 0.60 | 0.10 | 6.3× |
| `(pl.col("qty") > 98).any()` | 1,877 | 11 | 99% | 0.48 | 0.03 | 17.0× |
| `(pl.col("qty") > 0).all()` | 1,875 | 13 | 99% | 0.49 | 0.02 | 19.7× |
| `pl.col("qty").bitwise_and()` | 1,872 | 12 | 99% | 0.49 | 0.03 | 18.3× |
| `pl.col("qty").bitwise_or()` | 1,871 | 11 | 99% | 0.51 | 0.03 | 16.8× |
| `pl.col("qty").bitwise_xor()` | 1,873 | 12 | 99% | 0.52 | 0.02 | 21.7× |
| `pl.col("price").dot(pl.col("qty"))` | 2,030 | 25 | 99% | 0.57 | 0.12 | 4.9× |
| `pl.col("id").index_of(1000)` | 1,874 | 23 | 99% | 0.48 | 0.11 | 4.3× |
| `pl.col("id").search_sorted(1000)` | 1,873 | 170 | 91% | 0.48 | 0.12 | 4.2× |
| `pl.col("price").hist(bin_count=20)` | 1,874 | 170 | 91% | 0.59 | 0.23 | 2.6× |
| `pl.col("price").implode()` | 2,175 | 369 | 83% | 0.64 | 0.22 | 2.9× |
| `pl.corr("price", "qty")` | 2,024 | 25 | 99% | 0.63 | 0.13 | 5.0× |
| `pl.corr("price", "qty", method="spearman")` | 3,423 | 290 | 92% | 2.92 | 0.77 | 3.8× |
| `pl.cov("price", "qty")` | 2,023 | 26 | 99% | 0.66 | 0.13 | 5.2× |

</details>

<details>
<summary><b>Expressions: order and selection, <code>df.select(…)</code></b> (38)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").sort()` | 2,027 | 59 | 97% | 0.73 | 0.19 | 3.9× |
| `pl.col("user").sort()` | 2,472 | 326 | 87% | 2.95 | 0.99 | 3.0× |
| `pl.col("price").sort_by("key_high", "id")` | 3,500 | 234 | 93% | 2.58 | 0.73 | 3.5× |
| `pl.col("price").arg_sort()` | 2,476 | 174 | 93% | 1.34 | 0.44 | 3.0× |
| `pl.col("price").rank()` | 2,417 | 190 | 92% | 2.22 | 0.58 | 3.8× |
| `pl.col("price").rank("dense")` | 2,420 | 191 | 92% | 2.30 | 0.57 | 4.0× |
| `pl.col("price").top_k(100)` | 2,165 | 24 | 99% | 0.64 | 0.12 | 5.5× |
| `pl.col("price").bottom_k(100)` | 2,168 | 23 | 99% | 0.62 | 0.12 | 5.0× |
| `pl.col("id").top_k_by(["price", "id"], 100)` | 3,113 | 118 | 96% | 1.22 | 0.30 | 4.1× |
| `pl.col("id").bottom_k_by(["price", "id"], 100)` | 3,118 | 116 | 96% | 1.23 | 0.30 | 4.1× |
| `pl.col("key_high").unique()` | 2,057 | 122 | 94% | 0.80 | 0.30 | 2.7× |
| `pl.col("user").unique()` | 2,095 | 282 | 87% | 2.71 | 0.65 | 4.2× |
| `pl.col("user").unique(maintain_order=True)` | 2,053 | 216 | 89% | 2.57 | 0.65 | 3.9× |
| `pl.col("key_high").arg_unique()` | 2,024 | 139 | 93% | 0.90 | 0.28 | 3.2× |
| `pl.col("key_high").unique_counts()` | 2,241 | 138 | 94% | 2.02 | 0.30 | 6.7× |
| `pl.col("category").value_counts()` | 2,420 | 27 | 99% | 0.92 | 0.11 | 8.8× |
| `pl.col("key_high").value_counts()` | 2,318 | 123 | 95% | 1.92 | 0.26 | 7.3× |
| `pl.col("price").filter(pl.col("qty") > 50)` | 1,953 | 93 | 95% | 0.53 | 0.15 | 3.5× |
| `(pl.col("price") > 50).arg_true()` | 1,889 | 35 | 98% | 0.56 | 0.12 | 4.8× |
| `pl.col("price").head(1000)` | 1,876 | 8 | 100% | 0.49 | 0.01 | 89.4× |
| `pl.col("price").tail(1000)` | 1,873 | 8 | 100% | 0.49 | 0.01 | 82.1× |
| `pl.col("price").limit(1000)` | 1,871 | 8 | 100% | 0.47 | 0.00 | 98.4× |
| `pl.col("price").slice(1000, 1_000_000)` | 1,875 | 22 | 99% | 0.49 | 0.02 | 22.7× |
| `pl.col("price").get(1000)` | 1,872 | 18 | 99% | 0.48 | 0.02 | 22.7× |
| `pl.col("price").gather(pl.col("key_high"))` | 2,073 | 198 | 90% | 1.10 | 0.35 | 3.1× |
| `pl.col("price").gather_every(3)` | 1,948 | 30 | 98% | 0.58 | 0.11 | 5.1× |
| `pl.col("price").reverse()` | 2,030 | 88 | 96% | 0.66 | 0.26 | 2.5× |
| `pl.col("price").sample(fraction=0.1, seed=1)` | 1,963 | 151 | 92% | 0.65 | 0.19 | 3.4× |
| `pl.col("price").shuffle(seed=1)` | 2,039 | 187 | 91% | 1.76 | 0.44 | 4.0× |
| `pl.col("price").append(pl.col("qty").cast(pl.Float64))` | 2,025 | 208 | 90% | 0.58 | 0.28 | 2.1× |
| `pl.col("price").extend_constant(0.0, 1000)` | 1,874 | 74 | 96% | 0.56 | 0.17 | 3.3× |
| `pl.col("qty").repeat_by(3)` | 2,328 | 117 | 95% | 0.71 | 0.30 | 2.3× |
| `pl.col("id").reshape((-1, 4))` | 2,026 | 324 | 84% | 0.59 | 0.34 | 1.7× |
| `pl.col("qty").rle()` | 2,091 | 88 | 96% | 0.79 | 0.16 | 5.1× |
| `pl.col("qty").rle_id()` | 1,949 | 20 | 99% | 0.60 | 0.10 | 6.3× |
| `pl.col("price").peak_max()` | 2,045 | 33 | 98% | 0.64 | 0.14 | 4.6× |
| `pl.col("price").peak_min()` | 2,047 | 33 | 98% | 0.65 | 0.15 | 4.3× |
| `pl.col("qty").implode().explode()` | 1,947 | 106 | 95% | 0.55 | 0.13 | 4.2× |

</details>

<details>
<summary><b>Expressions: running and moving values, <code>df.select(…)</code></b> (39)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").cum_sum()` | 2,028 | 43 | 98% | 0.66 | 0.15 | 4.3× |
| `pl.col("price").cum_min()` | 2,024 | 45 | 98% | 0.63 | 0.17 | 3.7× |
| `pl.col("price").cum_max()` | 2,028 | 46 | 98% | 0.64 | 0.17 | 3.8× |
| `pl.col("price").cum_count()` | 1,952 | 35 | 98% | 0.55 | 0.13 | 4.4× |
| `pl.col("price").cum_prod()` | 2,028 | 44 | 98% | 0.67 | 0.16 | 4.2× |
| `pl.col("qty").head(10_000).cumulative_eval(pl.element().max())` | 1,875 | 9 | 100% | 0.50 | 0.01 | 87.7× |
| `pl.col("price").diff()` | 2,185 | 149 | 93% | 0.63 | 0.16 | 3.9× |
| `pl.col("price").pct_change()` | 2,226 | 206 | 91% | 0.71 | 0.21 | 3.4× |
| `pl.col("price").shift(1)` | 1,876 | 42 | 98% | 0.50 | 0.16 | 3.2× |
| `pl.col("price").max().rolling("ts", period="1m")` | 2,506 | 89 | 96% | 1.39 | 0.58 | 2.4× |
| `pl.col("price").rolling_sum(10, min_samples=1)` | 2,177 | 39 | 98% | 0.70 | 0.15 | 4.8× |
| `pl.col("price").rolling_mean(10, min_samples=1)` | 2,182 | 40 | 98% | 0.72 | 0.15 | 4.8× |
| `pl.col("price").rolling_median(10, min_samples=1)` | 2,113 | 37 | 98% | 3.75 | 0.94 | 4.0× |
| `pl.col("price").rolling_min(10, min_samples=1)` | 2,179 | 40 | 98% | 0.64 | 0.13 | 5.0× |
| `pl.col("price").rolling_max(10, min_samples=1)` | 2,180 | 42 | 98% | 0.67 | 0.14 | 4.9× |
| `pl.col("price").rolling_std(10, min_samples=1)` | 2,172 | 39 | 98% | 0.84 | 0.18 | 4.6× |
| `pl.col("price").rolling_var(10, min_samples=1)` | 2,173 | 40 | 98% | 0.86 | 0.17 | 4.9× |
| `pl.col("price").rolling_quantile(0.9, window_size=10, min_samples=1)` | 2,113 | 37 | 98% | 3.47 | 0.86 | 4.0× |
| `pl.col("price").rolling_skew(10, min_samples=1)` | 2,142 | 39 | 98% | 1.24 | 0.29 | 4.3× |
| `pl.col("price").rolling_kurtosis(10, min_samples=1)` | 2,160 | 39 | 98% | 1.02 | 0.23 | 4.5× |
| `pl.col("price").rolling_rank(10, min_samples=1)` | 2,113 | 38 | 98% | 3.96 | 0.99 | 4.0× |
| `pl.col("price").head(1_000_000).rolling_map(lambda s: s.max(), 10)` | 1,883 | 23 | 99% | 3.04 | 2.47 | 1.2× |
| `pl.col("price").rolling_sum_by("ts", "1m")` | 2,291 | 199 | 91% | 1.24 | 0.47 | 2.6× |
| `pl.col("price").rolling_mean_by("ts", "1m")` | 2,292 | 195 | 91% | 1.27 | 0.47 | 2.7× |
| `pl.col("price").rolling_median_by("ts", "1m")` | 2,264 | 165 | 93% | 6.01 | 1.81 | 3.3× |
| `pl.col("price").rolling_min_by("ts", "1m")` | 2,276 | 164 | 93% | 1.45 | 0.51 | 2.8× |
| `pl.col("price").rolling_max_by("ts", "1m")` | 2,278 | 163 | 93% | 1.42 | 0.52 | 2.7× |
| `pl.col("price").rolling_std_by("ts", "1m")` | 2,284 | 201 | 91% | 1.38 | 0.52 | 2.7× |
| `pl.col("price").rolling_var_by("ts", "1m")` | 2,284 | 200 | 91% | 1.38 | 0.53 | 2.6× |
| `pl.col("price").rolling_quantile_by("ts", "1m", quantile=0.9)` | 2,264 | 163 | 93% | 5.66 | 1.61 | 3.5× |
| `pl.col("price").rolling_rank_by("ts", "1m")` | 2,267 | 166 | 93% | 6.22 | 1.77 | 3.5× |
| `pl.col("price").ewm_mean(span=10)` | 2,023 | 33 | 98% | 0.71 | 0.17 | 4.2× |
| `pl.col("price").ewm_std(span=10)` | 2,026 | 32 | 98% | 0.72 | 0.23 | 3.2× |
| `pl.col("price").ewm_var(span=10)` | 2,024 | 32 | 98% | 0.72 | 0.21 | 3.4× |
| `pl.col("price").ewm_sum(span=10)` | 2,028 | 33 | 98% | 0.65 | 0.15 | 4.4× |
| `pl.col("price").ewm_mean_by("ts", half_life="1m")` | 2,016 | 186 | 91% | 0.89 | 0.57 | 1.6× |
| `pl.col("price").ewm_sum_by("ts", half_life="1m")` | 2,018 | 179 | 91% | 0.85 | 0.56 | 1.5× |
| `pl.rolling_corr("price", "qty", window_size=10)` | 2,466 | 205 | 92% | 0.98 | 0.30 | 3.2× |
| `pl.rolling_cov("price", "qty", window_size=10)` | 2,463 | 205 | 92% | 0.96 | 0.30 | 3.2× |

</details>

<details>
<summary><b>Expressions: missing values, conversions and own functions, <code>df.select(…)</code></b> (24)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").fill_null(0)` | 2,034 | 33 | 98% | 0.54 | 0.14 | 4.0× |
| `pl.col("price").fill_null(pl.col("price").mean())` | 2,034 | 30 | 99% | 0.62 | 0.20 | 3.1× |
| `pl.col("price").fill_nan(0)` | 1,876 | 34 | 98% | 0.53 | 0.13 | 4.0× |
| `pl.col("price").forward_fill()` | 2,030 | 34 | 98% | 0.61 | 0.14 | 4.3× |
| `pl.col("price").backward_fill()` | 2,027 | 54 | 97% | 0.61 | 0.14 | 4.3× |
| `pl.col("price").interpolate()` | 2,027 | 55 | 97% | 0.62 | 0.14 | 4.5× |
| `pl.col("price").interpolate_by("ts")` | 2,171 | 159 | 93% | 0.73 | 0.35 | 2.1× |
| `pl.col("price").drop_nulls()` | 2,022 | 92 | 95% | 0.55 | 0.16 | 3.3× |
| `pl.col("price").drop_nans()` | 1,883 | 92 | 95% | 0.55 | 0.19 | 2.9× |
| `pl.col("price").cast(pl.Float32)` | 1,948 | 28 | 99% | 0.52 | 0.13 | 4.1× |
| `pl.col("id").cast(pl.String)` | 2,148 | 40 | 98% | 1.18 | 0.22 | 5.4× |
| `pl.col("category").cast(pl.Categorical)` | 1,953 | 41 | 98% | 0.68 | 0.20 | 3.3× |
| `pl.col("ts").to_physical()` | 1,878 | 32 | 98% | 0.51 | 0.14 | 3.6× |
| `pl.col("id").reinterpret(signed=False)` | 1,876 | 30 | 98% | 0.51 | 0.13 | 3.9× |
| `pl.col("key_low").replace({1: 1000, 2: 2000})` | 1,963 | 29 | 99% | 0.54 | 0.13 | 4.1× |
| `pl.col("key_low").replace_strict({1: 10, 2: 20}, default=0)` | 2,050 | 35 | 98% | 0.59 | 0.14 | 4.3× |
| `pl.col("price").cut([10, 20, 50])` | 1,898 | 29 | 98% | 0.59 | 0.22 | 2.7× |
| `pl.col("price").qcut([0.25, 0.5, 0.75])` | 2,092 | 261 | 88% | 1.01 | 0.65 | 1.5× |
| `pl.col("price").bin_intervals([10, 20, 50], labels=False)` | 1,953 | 35 | 98% | 0.53 | 0.18 | 3.0× |
| `pl.col("price").bin_quantiles(4, labels=False)` | 2,114 | 266 | 87% | 0.65 | 0.30 | 2.2× |
| `pl.col("price").bin_ranks(4, labels=False)` | 2,113 | 265 | 87% | 0.61 | 0.29 | 2.1× |
| `pl.col("user").hash()` | 2,026 | 44 | 98% | 0.54 | 0.19 | 2.8× |
| `pl.col("price").map_batches(lambda s: s * 2, return_dtype=pl.Float64)` | 2,027 | 34 | 98% | 0.58 | 0.14 | 4.2× |
| `pl.col("qty").map_elements(lambda n: n * 2 + 1, return_dtype=pl.Int64)` | 1,985 | 86 | 96% | 1.77 | 1.22 | 1.5× |

</details>

<details>
<summary><b>Text: <code>.str</code>, <code>text.select(…)</code></b> (49)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("words").str.contains("ab.c")` | 2,188 | 52 | 98% | 0.62 | 0.19 | 3.3× |
| `pl.col("words").str.contains("lemon", literal=True)` | 2,189 | 47 | 98% | 0.59 | 0.17 | 3.4× |
| `pl.col("words").str.contains_any(["lemon", "olive"])` | 2,188 | 46 | 98% | 0.61 | 0.19 | 3.3× |
| `pl.col("words").str.starts_with("lemon")` | 2,187 | 39 | 98% | 0.53 | 0.13 | 4.0× |
| `pl.col("words").str.ends_with("lemon")` | 2,185 | 40 | 98% | 0.54 | 0.14 | 3.9× |
| `pl.col("words").str.find("lemon")` | 2,229 | 46 | 98% | 0.60 | 0.17 | 3.4× |
| `pl.col("words").str.find_many(["lemon", "olive"])` | 2,274 | 61 | 97% | 0.66 | 0.23 | 2.9× |
| `pl.col("words").str.count_matches("[aeiou]")` | 2,217 | 54 | 98% | 1.05 | 0.63 | 1.7× |
| `pl.col("words").str.extract("([a-z]+)$")` | 2,341 | 66 | 97% | 0.70 | 0.27 | 2.6× |
| `pl.col("words").str.extract_all("[a-z]+")` | 3,022 | 156 | 95% | 1.33 | 0.75 | 1.8× |
| `pl.col("words").str.extract_groups("([a-z]+) ([a-z]+)")` | 2,492 | 78 | 97% | 0.87 | 0.37 | 2.4× |
| `pl.col("words").str.extract_many(["lemon", "olive"])` | 2,294 | 66 | 97% | 0.64 | 0.20 | 3.2× |
| `pl.col("words").str.replace("lemon", "lime")` | 2,540 | 84 | 97% | 0.73 | 0.26 | 2.9× |
| `pl.col("words").str.replace_all("[aeiou]", "_")` | 2,525 | 88 | 97% | 1.31 | 0.82 | 1.6× |
| `pl.col("words").str.replace_many({"lemon": "lime", "olive": "oil"})` | 2,540 | 88 | 97% | 0.72 | 0.26 | 2.8× |
| `pl.col("words").str.split(" ")` | 3,035 | 162 | 95% | 0.95 | 0.36 | 2.7× |
| `pl.col("words").str.split_exact(" ", 2)` | 2,673 | 94 | 96% | 0.85 | 0.31 | 2.7× |
| `pl.col("words").str.splitn(" ", 2)` | 2,673 | 97 | 96% | 0.75 | 0.24 | 3.1× |
| `pl.col("code").str.join(",")` | 2,886 | 731 | **75%** | 0.78 | 0.28 | 2.8× |
| `pl.col("words").str.head(5)` | 2,343 | 71 | 97% | 0.62 | 0.16 | 3.9× |
| `pl.col("words").str.tail(5)` | 2,345 | 67 | 97% | 0.61 | 0.15 | 4.2× |
| `pl.col("words").str.slice(3, 10)` | 2,343 | 70 | 97% | 0.63 | 0.16 | 3.8× |
| `pl.col("words").str.len_bytes()` | 2,225 | 51 | 98% | 0.55 | 0.13 | 4.2× |
| `pl.col("words").str.len_chars()` | 2,225 | 48 | 98% | 0.56 | 0.13 | 4.3× |
| `pl.col("words").str.to_lowercase()` | 2,537 | 83 | 97% | 0.68 | 0.23 | 2.9× |
| `pl.col("words").str.to_uppercase()` | 2,539 | 85 | 97% | 0.70 | 0.23 | 3.1× |
| `pl.col("words").str.to_titlecase()` | 2,543 | 85 | 97% | 0.81 | 0.34 | 2.4× |
| `pl.col("words").str.reverse()` | 2,523 | 90 | 96% | 1.41 | 0.89 | 1.6× |
| `pl.col("words").str.normalize()` | 2,527 | 86 | 97% | 1.26 | 0.74 | 1.7× |
| `pl.col("json").str.escape_regex()` | 2,587 | 88 | 97% | 0.76 | 0.29 | 2.6× |
| `pl.col("code").str.pad_start(20)` | 2,540 | 72 | 97% | 0.64 | 0.17 | 3.7× |
| `pl.col("code").str.pad_end(20)` | 2,538 | 73 | 97% | 0.65 | 0.18 | 3.7× |
| `pl.col("number").str.zfill(10)` | 2,344 | 45 | 98% | 0.68 | 0.22 | 3.1× |
| `pl.col("words").str.strip_chars("aeiou")` | 2,537 | 82 | 97% | 0.69 | 0.23 | 3.0× |
| `pl.col("words").str.strip_chars_start("aeiou")` | 2,539 | 86 | 97% | 0.64 | 0.21 | 3.1× |
| `pl.col("words").str.strip_chars_end("aeiou")` | 2,544 | 80 | 97% | 0.64 | 0.19 | 3.4× |
| `pl.col("words").str.strip_prefix("lemon ")` | 2,543 | 82 | 97% | 0.64 | 0.19 | 3.4× |
| `pl.col("words").str.strip_suffix(" lemon")` | 2,543 | 81 | 97% | 0.64 | 0.19 | 3.5× |
| `pl.col("words").str.encode("base64")` | 2,624 | 86 | 97% | 0.70 | 0.25 | 2.8× |
| `pl.col("hex").str.decode("hex")` | 2,335 | 100 | 96% | 0.91 | 0.31 | 2.9× |
| `pl.col("number").str.to_integer()` | 2,264 | 61 | 97% | 0.55 | 0.15 | 3.8× |
| `pl.col("amount").str.to_decimal(scale=2)` | 2,345 | 43 | 98% | 0.61 | 0.17 | 3.7× |
| `pl.col("day").str.to_date()` | 2,200 | 39 | 98% | 1.49 | 0.34 | 4.3× |
| `pl.col("stamp").str.to_datetime()` | 2,229 | 100 | 96% | 2.57 | 0.68 | 3.8× |
| `pl.col("clock").str.to_time()` | 2,236 | 90 | 96% | 1.54 | 0.38 | 4.1× |
| `pl.col("day").str.strptime(pl.Date, "%Y-%m-%d")` | 2,227 | 31 | 99% | 0.57 | 0.07 | 8.2× |
| `pl.col("json").str.json_decode(pl.Struct({"a": pl.Int64, "b": pl.String}))` | 2,648 | 119 | 95% | 1.07 | 0.85 | 1.3× |
| `pl.col("json").str.json_path_match("$.b")` | 2,321 | 66 | 97% | 1.41 | 0.93 | 1.5× |
| `pl.col("point").str.from_code_point()` | 2,347 | 101 | 96% | 0.78 | 0.24 | 3.3× |

</details>

<details>
<summary><b>Dates and times: <code>.dt</code>, <code>types.select(…)</code></b> (47)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("ts").dt.millennium()` | 1,734 | 29 | 98% | 0.64 | 0.16 | 4.0× |
| `pl.col("ts").dt.century()` | 1,730 | 30 | 98% | 0.64 | 0.17 | 3.8× |
| `pl.col("ts").dt.year()` | 1,726 | 28 | 98% | 0.63 | 0.17 | 3.7× |
| `pl.col("ts").dt.iso_year()` | 1,729 | 25 | 99% | 0.66 | 0.20 | 3.3× |
| `pl.col("ts").dt.quarter()` | 1,671 | 23 | 99% | 0.62 | 0.16 | 4.0× |
| `pl.col("ts").dt.month()` | 1,675 | 24 | 99% | 0.62 | 0.16 | 3.8× |
| `pl.col("ts").dt.week()` | 1,671 | 22 | 99% | 0.68 | 0.21 | 3.2× |
| `pl.col("ts").dt.weekday()` | 1,674 | 24 | 99% | 0.60 | 0.14 | 4.3× |
| `pl.col("ts").dt.day()` | 1,676 | 23 | 99% | 0.61 | 0.17 | 3.7× |
| `pl.col("ts").dt.ordinal_day()` | 1,694 | 23 | 99% | 0.64 | 0.18 | 3.6× |
| `pl.col("ts").dt.hour()` | 1,674 | 21 | 99% | 0.64 | 0.19 | 3.4× |
| `pl.col("ts").dt.minute()` | 1,672 | 23 | 99% | 0.63 | 0.18 | 3.4× |
| `pl.col("ts").dt.second()` | 1,672 | 23 | 99% | 0.64 | 0.18 | 3.5× |
| `pl.col("ts").dt.millisecond()` | 1,732 | 25 | 99% | 0.63 | 0.20 | 3.2× |
| `pl.col("ts").dt.microsecond()` | 1,732 | 31 | 98% | 0.65 | 0.19 | 3.4× |
| `pl.col("ts").dt.nanosecond()` | 1,730 | 25 | 99% | 0.64 | 0.19 | 3.4× |
| `pl.col("ts").dt.date()` | 1,738 | 29 | 98% | 0.60 | 0.15 | 3.9× |
| `pl.col("ts").dt.time()` | 1,808 | 33 | 98% | 0.63 | 0.16 | 4.1× |
| `pl.col("ts").dt.epoch("s")` | 1,820 | 36 | 98% | 0.62 | 0.16 | 3.9× |
| `pl.col("ts").dt.timestamp("ms")` | 1,811 | 35 | 98% | 0.63 | 0.15 | 4.3× |
| `pl.col("ts").dt.truncate("1h")` | 1,805 | 34 | 98% | 0.61 | 0.15 | 4.1× |
| `pl.col("ts").dt.round("1h")` | 1,810 | 34 | 98% | 0.63 | 0.15 | 4.3× |
| `pl.col("ts").dt.offset_by("1mo")` | 1,815 | 33 | 98% | 0.71 | 0.28 | 2.5× |
| `pl.col("ts").dt.month_start()` | 1,812 | 32 | 98% | 0.71 | 0.22 | 3.2× |
| `pl.col("ts").dt.month_end()` | 1,802 | 31 | 98% | 0.91 | 0.43 | 2.1× |
| `pl.col("ts").dt.days_in_month()` | 1,670 | 22 | 99% | 0.61 | 0.17 | 3.7× |
| `pl.col("ts").dt.is_leap_year()` | 1,658 | 23 | 99% | 0.62 | 0.17 | 3.6× |
| `pl.col("day").dt.is_business_day()` | 1,654 | 20 | 99% | 0.59 | 0.09 | 6.2× |
| `pl.col("day").dt.add_business_days(5, roll="forward")` | 1,737 | 26 | 98% | 0.62 | 0.14 | 4.5× |
| `pl.col("day").dt.combine(pl.col("clock"))` | 1,816 | 43 | 98% | 0.62 | 0.14 | 4.3× |
| `pl.col("ts").dt.replace(day=1)` | 1,801 | 34 | 98% | 1.01 | 0.53 | 1.9× |
| `pl.col("ts").dt.strftime("%Y-%m")` | 1,955 | 46 | 98% | 0.86 | 0.45 | 1.9× |
| `pl.col("ts").dt.to_string("%d.%m.%Y")` | 1,953 | 46 | 98% | 0.89 | 0.45 | 2.0× |
| `pl.col("ts").dt.cast_time_unit("ms")` | 1,808 | 34 | 98% | 0.63 | 0.15 | 4.3× |
| `pl.col("ts").dt.replace_time_zone("UTC")` | 1,655 | 35 | 98% | 0.61 | 0.14 | 4.3× |
| `pl.col("zoned").dt.convert_time_zone("Asia/Taipei")` | 1,652 | 35 | 98% | 0.59 | 0.14 | 4.1× |
| `pl.col("zoned").dt.base_utc_offset()` | 1,804 | 31 | 98% | 0.72 | 0.25 | 2.9× |
| `pl.col("zoned").dt.dst_offset()` | 1,810 | 30 | 98% | 0.71 | 0.24 | 3.0× |
| `pl.col("wait").dt.total_days()` | 1,807 | 37 | 98% | 0.61 | 0.14 | 4.4× |
| `pl.col("wait").dt.total_hours()` | 1,809 | 36 | 98% | 0.62 | 0.12 | 5.0× |
| `pl.col("wait").dt.total_minutes()` | 1,811 | 36 | 98% | 0.62 | 0.13 | 4.6× |
| `pl.col("wait").dt.total_seconds()` | 1,810 | 37 | 98% | 0.60 | 0.14 | 4.4× |
| `pl.col("wait").dt.total_milliseconds()` | 1,812 | 38 | 98% | 0.61 | 0.13 | 4.7× |
| `pl.col("wait").dt.total_microseconds()` | 1,656 | 36 | 98% | 0.58 | 0.13 | 4.5× |
| `pl.col("wait").dt.total_nanoseconds()` | 1,807 | 37 | 98% | 0.62 | 0.14 | 4.5× |
| `pl.date_diff("day", pl.date(2025, 1, 1), "day")` | 1,817 | 36 | 98% | 0.61 | 0.12 | 5.0× |
| `pl.business_day_count(pl.date(2025, 1, 1), "day")` | 1,734 | 25 | 99% | 0.63 | 0.14 | 4.3× |

</details>

<details>
<summary><b>Lists: <code>.list</code>, <code>nested.select(…)</code></b> (44)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("numbers").list.len()` | 2,456 | 55 | 98% | 0.89 | 0.16 | 5.7× |
| `pl.col("numbers").list.sum()` | 2,506 | 58 | 98% | 0.94 | 0.18 | 5.1× |
| `pl.col("numbers").list.mean()` | 2,501 | 56 | 98% | 0.89 | 0.18 | 4.8× |
| `pl.col("numbers").list.median()` | 2,504 | 58 | 98% | 1.11 | 0.45 | 2.5× |
| `pl.col("numbers").list.min()` | 2,500 | 57 | 98% | 0.91 | 0.19 | 4.7× |
| `pl.col("numbers").list.max()` | 2,504 | 57 | 98% | 0.90 | 0.19 | 4.7× |
| `pl.col("numbers").list.std()` | 2,504 | 59 | 98% | 1.05 | 0.43 | 2.4× |
| `pl.col("numbers").list.var()` | 2,490 | 62 | 98% | 1.06 | 0.43 | 2.5× |
| `pl.col("numbers").list.arg_min()` | 2,452 | 56 | 98% | 1.03 | 0.37 | 2.8× |
| `pl.col("numbers").list.arg_max()` | 2,457 | 58 | 98% | 1.01 | 0.38 | 2.7× |
| `pl.col("numbers").list.n_unique()` | 2,486 | 63 | 97% | 0.95 | 0.26 | 3.6× |
| `pl.col("flags").list.any()` | 2,431 | 36 | 99% | 0.86 | 0.11 | 7.5× |
| `pl.col("flags").list.all()` | 2,432 | 33 | 99% | 0.86 | 0.10 | 8.8× |
| `pl.col("numbers").list.first()` | 2,501 | 59 | 98% | 0.87 | 0.17 | 5.1× |
| `pl.col("numbers").list.last()` | 2,504 | 60 | 98% | 0.88 | 0.16 | 5.4× |
| `pl.col("numbers").list.get(0)` | 2,493 | 62 | 98% | 0.86 | 0.20 | 4.4× |
| `pl.col("numbers").list.head(1).list.item()` | 2,534 | 69 | 97% | 0.93 | 0.23 | 4.0× |
| `pl.col("numbers").list.head(2)` | 2,652 | 76 | 97% | 0.94 | 0.21 | 4.5× |
| `pl.col("numbers").list.tail(2)` | 2,660 | 78 | 97% | 0.94 | 0.20 | 4.8× |
| `pl.col("numbers").list.slice(1, 2)` | 2,626 | 72 | 97% | 0.94 | 0.21 | 4.4× |
| `pl.col("numbers").list.gather([0, -1])` | 2,672 | 88 | 97% | 0.92 | 0.24 | 3.9× |
| `pl.col("numbers").list.gather_every(2)` | 2,734 | 161 | 94% | 2.00 | 1.36 | 1.5× |
| `pl.col("numbers").list.sample(1, seed=1)` | 2,663 | 154 | 94% | 2.01 | 1.56 | 1.3× |
| `nested.head(500_000).select(pl.col("numbers").list.sort())` | 2,541 | 177 | 93% | 0.92 | 0.23 | 4.0× |
| `pl.col("numbers").list.reverse()` | 2,814 | 103 | 96% | 1.07 | 0.30 | 3.5× |
| `pl.col("numbers").list.unique(maintain_order=True)` | 2,828 | 114 | 96% | 1.15 | 0.40 | 2.9× |
| `pl.col("numbers").list.shift(1)` | 2,876 | 198 | 93% | 2.40 | 1.87 | 1.3× |
| `pl.col("numbers").list.diff()` | 2,748 | 97 | 96% | 3.01 | 2.66 | 1.1× |
| `pl.col("numbers").list.drop_nulls()` | 2,831 | 137 | 95% | 1.44 | 0.83 | 1.7× |
| `pl.col("numbers").list.contains(5)` | 2,430 | 55 | 98% | 0.90 | 0.20 | 4.5× |
| `pl.col("numbers").list.count_matches(5)` | 2,469 | 56 | 98% | 0.87 | 0.18 | 5.0× |
| `pl.col("numbers").list.concat(pl.col("numbers"))` | 3,049 | 137 | 96% | 1.07 | 0.25 | 4.4× |
| `pl.col("names").list.join(",")` | 2,739 | 84 | 97% | 1.15 | 0.48 | 2.4× |
| `pl.col("numbers").list.set_union([1, 2, 3])` | 3,005 | 130 | 96% | 1.17 | 0.44 | 2.7× |
| `pl.col("numbers").list.set_intersection([1, 2, 3])` | 2,511 | 77 | 97% | 1.01 | 0.29 | 3.5× |
| `pl.col("numbers").list.set_difference([1, 2, 3])` | 2,763 | 91 | 97% | 1.10 | 0.33 | 3.3× |
| `pl.col("numbers").list.set_symmetric_difference([1, 2, 3])` | 3,004 | 136 | 95% | 1.18 | 0.38 | 3.1× |
| `pl.col("numbers").list.eval(pl.element() * 2)` | 2,701 | 92 | 97% | 0.91 | 0.18 | 5.0× |
| `pl.col("numbers").list.agg(pl.element().max())` | 2,517 | 63 | 97% | 1.13 | 0.42 | 2.7× |
| `pl.col("numbers").list.filter(pl.element() > 50)` | 2,677 | 94 | 96% | 1.10 | 0.31 | 3.6× |
| `pl.col("numbers").list.explode()` | 2,751 | 117 | 96% | 1.06 | 0.26 | 4.1× |
| `pl.col("numbers").list.gather([0, 0]).list.to_array(2)` | 2,596 | 106 | 96% | 0.96 | 0.39 | 2.5× |
| `pl.col("numbers").list.to_struct(["a", "b"])` | 2,575 | 66 | 97% | 0.97 | 0.20 | 5.0× |
| `pl.col("pairs").list.to_map()` | 2,431 | 151 | 94% | 1.09 | 0.41 | 2.7× |

</details>

<details>
<summary><b>Arrays: <code>.arr</code>, <code>nested.select(…)</code></b> (32)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("vector").arr.len()` | 2,420 | 49 | 98% | 0.88 | 0.17 | 5.3× |
| `pl.col("vector").arr.sum()` | 2,513 | 53 | 98% | 0.91 | 0.18 | 5.1× |
| `pl.col("vector").arr.mean()` | 2,501 | 54 | 98% | 1.13 | 0.39 | 2.9× |
| `pl.col("vector").arr.median()` | 2,487 | 54 | 98% | 1.17 | 0.41 | 2.8× |
| `pl.col("vector").arr.min()` | 2,505 | 52 | 98% | 0.98 | 0.19 | 5.3× |
| `pl.col("vector").arr.max()` | 2,503 | 55 | 98% | 0.93 | 0.18 | 5.2× |
| `pl.col("vector").arr.std()` | 2,500 | 53 | 98% | 1.21 | 0.50 | 2.4× |
| `pl.col("vector").arr.var()` | 2,491 | 54 | 98% | 1.18 | 0.49 | 2.4× |
| `pl.col("vector").arr.arg_min()` | 2,464 | 51 | 98% | 1.11 | 0.41 | 2.7× |
| `pl.col("vector").arr.arg_max()` | 2,466 | 53 | 98% | 1.09 | 0.45 | 2.4× |
| `pl.col("vector").arr.n_unique()` | 2,472 | 53 | 98% | 1.02 | 0.29 | 3.5× |
| `pl.col("bits").arr.any()` | 2,428 | 19 | 99% | 0.91 | 0.09 | 10.4× |
| `pl.col("bits").arr.all()` | 2,429 | 19 | 99% | 0.89 | 0.08 | 11.1× |
| `pl.col("vector").arr.first()` | 2,507 | 53 | 98% | 0.92 | 0.18 | 5.1× |
| `pl.col("vector").arr.last()` | 2,505 | 53 | 98% | 0.94 | 0.18 | 5.2× |
| `pl.col("vector").arr.get(0)` | 2,503 | 53 | 98% | 0.92 | 0.17 | 5.3× |
| `pl.col("vector").arr.head(2)` | 2,673 | 79 | 97% | 0.99 | 0.22 | 4.6× |
| `pl.col("vector").arr.tail(2)` | 2,670 | 73 | 97% | 0.99 | 0.19 | 5.1× |
| `pl.col("vector").arr.slice(1, 2)` | 2,678 | 78 | 97% | 0.94 | 0.20 | 4.8× |
| `nested.head(500_000).select(pl.col("vector").arr.sort())` | 2,583 | 174 | 93% | 0.95 | 0.25 | 3.8× |
| `pl.col("vector").arr.reverse()` | 2,778 | 99 | 96% | 1.08 | 0.29 | 3.8× |
| `pl.col("vector").arr.unique(maintain_order=True)` | 2,864 | 110 | 96% | 1.20 | 0.42 | 2.8× |
| `pl.col("vector").arr.shift(1)` | 2,877 | 227 | 92% | 2.72 | 2.34 | 1.2× |
| `pl.col("vector").arr.contains(5.0)` | 2,431 | 48 | 98% | 0.94 | 0.19 | 4.9× |
| `pl.col("vector").arr.count_matches(5.0)` | 2,462 | 50 | 98% | 0.92 | 0.17 | 5.4× |
| `pl.col("vector").arr.dot(pl.col("vector"))` | 2,498 | 52 | 98% | 0.95 | 0.18 | 5.4× |
| `pl.col("letters").arr.join(",")` | 2,587 | 61 | 98% | 1.13 | 0.45 | 2.5× |
| `pl.col("vector").arr.eval(pl.element() * 2)` | 2,738 | 80 | 97% | 1.04 | 0.19 | 5.4× |
| `pl.col("vector").arr.agg(pl.element().max())` | 2,498 | 54 | 98% | 1.27 | 0.49 | 2.6× |
| `pl.col("vector").arr.explode()` | 2,799 | 115 | 96% | 1.12 | 0.29 | 3.8× |
| `pl.col("vector").arr.to_list()` | 2,495 | 81 | 97% | 0.99 | 0.19 | 5.3× |
| `pl.col("vector").arr.to_struct()` | 2,743 | 69 | 97% | 0.99 | 0.21 | 4.8× |

</details>

<details>
<summary><b>Structs, maps, categories and binary data: <code>.struct</code>, <code>.map</code>, <code>.cat</code>, <code>.bin</code></b> (33)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `nested.select(pl.col("point").struct.field("x"))` | 2,427 | 29 | 99% | 0.90 | 0.09 | 10.5× |
| `nested.select(pl.col("point").struct.unnest())` | 2,419 | 64 | 97% | 0.98 | 0.16 | 6.1× |
| `nested.select(pl.col("point").struct.drop(["x"]))` | 2,426 | 56 | 98% | 0.97 | 0.15 | 6.4× |
| `nested.select(pl.col("point").struct.eval(pl.field("x") * 2))` | 2,506 | 30 | 99% | 0.92 | 0.09 | 9.8× |
| `nested.select(pl.col("point").struct.with_fields(z=1))` | 2,470 | 63 | 97% | 0.96 | 0.16 | 5.9× |
| `nested.select(pl.col("point").struct.rename_fields(["a", "b", "c"]))` | 2,412 | 62 | 97% | 1.00 | 0.16 | 6.1× |
| `nested.select(pl.col("point").struct.json_encode())` | 2,966 | 111 | 96% | 1.28 | 0.41 | 3.1× |
| `nested.select(pl.col("pairs").list.to_map().map.get("a"))` | 2,519 | 82 | 97% | 1.04 | 0.31 | 3.3× |
| `nested.select(pl.col("pairs").list.to_map().map.contains_key("a"))` | 2,444 | 77 | 97% | 0.99 | 0.29 | 3.4× |
| `nested.select(pl.col("pairs").list.to_map().map.keys())` | 2,438 | 149 | 94% | 1.03 | 0.35 | 3.0× |
| `nested.select(pl.col("pairs").list.to_map().map.values())` | 2,434 | 104 | 96% | 0.98 | 0.28 | 3.6× |
| `nested.select(pl.col("pairs").list.to_map().map.entries())` | 2,434 | 152 | 94% | 1.05 | 0.39 | 2.7× |
| `nested.select(pl.col("pairs").list.to_map().map.len())` | 2,470 | 75 | 97% | 0.96 | 0.25 | 3.8× |
| `types.select(pl.col("grade").cat.physical())` | 1,654 | 21 | 99% | 0.61 | 0.08 | 8.1× |
| `types.select(pl.col("grade").cat.starts_with("grade 1"))` | 1,656 | 17 | 99% | 0.59 | 0.08 | 7.6× |
| `types.select(pl.col("grade").cat.ends_with("1"))` | 1,654 | 18 | 99% | 0.58 | 0.09 | 6.7× |
| `types.select(pl.col("grade").cat.slice(6))` | 1,964 | 46 | 98% | 0.69 | 0.11 | 6.3× |
| `types.select(pl.col("grade").cat.len_bytes())` | 1,734 | 21 | 99% | 0.63 | 0.09 | 7.2× |
| `types.select(pl.col("grade").cat.len_chars())` | 1,732 | 21 | 99% | 0.61 | 0.08 | 7.5× |
| `types.select(pl.col("grade").cat.physical().cat.to(pl.Categorical))` | 1,653 | 36 | 98% | 0.73 | 0.20 | 3.7× |
| `types.select(pl.col("raw").bin.size())` | 1,732 | 37 | 98% | 0.64 | 0.17 | 3.8× |
| `types.select(pl.col("raw").bin.get(0))` | 1,677 | 30 | 98% | 0.60 | 0.19 | 3.2× |
| `types.select(pl.col("raw").bin.head(4))` | 1,961 | 51 | 97% | 0.74 | 0.21 | 3.5× |
| `types.select(pl.col("raw").bin.tail(4))` | 1,961 | 48 | 98% | 0.72 | 0.21 | 3.5× |
| `types.select(pl.col("raw").bin.slice(1, 4))` | 1,964 | 50 | 97% | 0.72 | 0.24 | 3.1× |
| `types.select(pl.col("raw").bin.contains(b"\x00"))` | 1,654 | 33 | 98% | 0.63 | 0.17 | 3.7× |
| `types.select(pl.col("raw").bin.starts_with(b"\x00"))` | 1,654 | 32 | 98% | 0.62 | 0.17 | 3.7× |
| `types.select(pl.col("raw").bin.ends_with(b"\x00"))` | 1,656 | 31 | 98% | 0.58 | 0.17 | 3.3× |
| `types.select(pl.col("raw").bin.find(b"\x00"))` | 1,731 | 36 | 98% | 0.62 | 0.20 | 3.2× |
| `types.select(pl.col("raw").bin.find_many([b"\x00", b"\x01"]))` | 1,970 | 51 | 97% | 0.95 | 0.47 | 2.0× |
| `types.select(pl.col("raw").bin.encode("hex"))` | 2,273 | 64 | 97% | 0.84 | 0.39 | 2.1× |
| `types.select(pl.col("raw").bin.encode("hex").cast(pl.Binary).bin.decode("hex"))` | 1,917 | 211 | 89% | 1.52 | 0.79 | 1.9× |
| `types.select(pl.col("raw").bin.reinterpret(dtype=pl.Int64))` | 1,808 | 38 | 98% | 0.64 | 0.18 | 3.5× |

</details>

<details>
<summary><b>Single columns: <code>df["price"]</code></b> (32)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `(df["price"] * df["qty"]).sum()` | 2,180 | 30 | 99% | 0.59 | 0.11 | 5.2× |
| `df["price"] > 50` | 1,875 | 23 | 99% | 0.51 | 0.12 | 4.1× |
| `df["price"].sum()` | 1,871 | 24 | 99% | 0.50 | 0.11 | 4.5× |
| `df["price"].mean()` | 1,874 | 24 | 99% | 0.53 | 0.11 | 4.7× |
| `df["price"].median()` | 1,892 | 55 | 97% | 0.49 | 0.12 | 4.0× |
| `df["price"].std()` | 1,870 | 25 | 99% | 0.54 | 0.12 | 4.5× |
| `df["price"].max()` | 1,870 | 20 | 99% | 0.50 | 0.10 | 4.9× |
| `df["user"].n_unique()` | 2,067 | 175 | 92% | 2.45 | 0.46 | 5.3× |
| `df["category"].unique()` | 1,875 | 39 | 98% | 0.61 | 0.12 | 5.1× |
| `df["category"].value_counts()` | 2,421 | 38 | 98% | 0.92 | 0.13 | 7.1× |
| `df["price"].sort()` | 2,023 | 54 | 97% | 0.70 | 0.17 | 4.1× |
| `df["price"].rank()` | 2,413 | 191 | 92% | 2.43 | 0.55 | 4.4× |
| `df["price"].filter(df["qty"] > 50)` | 1,952 | 104 | 95% | 0.56 | 0.17 | 3.2× |
| `df["price"].fill_null(0)` | 2,034 | 34 | 98% | 0.57 | 0.14 | 4.2× |
| `df["price"].shift(1)` | 1,875 | 43 | 98% | 0.52 | 0.15 | 3.4× |
| `df["price"].cum_sum()` | 2,027 | 46 | 98% | 0.65 | 0.14 | 4.7× |
| `df["price"].rolling_mean(10, min_samples=1)` | 2,179 | 40 | 98% | 0.74 | 0.15 | 4.9× |
| `df["price"].cast(pl.Float32)` | 1,949 | 27 | 99% | 0.59 | 0.13 | 4.4× |
| `df["category"].str.to_uppercase()` | 2,134 | 35 | 98% | 1.34 | 0.10 | 13.3× |
| `df["ts"].dt.month()` | 1,892 | 22 | 99% | 0.67 | 0.16 | 4.2× |
| `df["ts"].dt.min()` | 1,876 | 21 | 99% | 0.49 | 0.11 | 4.6× |
| `df["ts"].dt.max()` | 1,872 | 22 | 99% | 0.49 | 0.11 | 4.3× |
| `df["price"].describe()` | 2,038 | 60 | 97% | 0.56 | 0.13 | 4.2× |
| `df["price"].equals(df["qty"])` | 1,872 | 27 | 99% | 0.50 | 0.11 | 4.6× |
| `df["price"].extend(df["price"])` | 2,184 | 160 | 93% | 0.63 | 0.19 | 3.3× |
| `df["price"].zip_with(df["qty"] > 50, df["price"] * 2)` | 2,186 | 38 | 98% | 0.62 | 0.14 | 4.4× |
| `df["price"].set(df["qty"] > 50, 0.0)` | 2,034 | 35 | 98% | 0.56 | 0.14 | 4.1× |
| `df["price"].scatter([1, 2, 3], 0.0)` | 2,026 | 90 | 96% | 0.56 | 0.18 | 3.1× |
| `df["qty"].shrink_dtype()` | 1,894 | 16 | 99% | 0.53 | 0.09 | 5.8× |
| `df["category"].to_dummies()` | 5,728 | 284 | 95% | 2.30 | 1.69 | 1.4× |
| `df["price"].to_frame()` | 1,874 | 32 | 98% | 0.53 | 0.13 | 4.1× |
| `df["price"].new_from_index(7, 20_000_000)` | 2,027 | 26 | 99% | 0.56 | 0.07 | 7.7× |

</details>

<details>
<summary><b>Functions</b> (45)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `df.select(pl.all_horizontal(pl.col("price", "qty") > 50))` | 1,877 | 31 | 98% | 0.52 | 0.14 | 3.8× |
| `df.select(pl.any_horizontal(pl.col("price", "qty") > 50))` | 1,880 | 31 | 98% | 0.50 | 0.13 | 3.9× |
| `df.select(pl.sum_horizontal("price", "qty"))` | 2,032 | 37 | 98% | 0.54 | 0.14 | 3.8× |
| `df.select(pl.mean_horizontal("price", "qty"))` | 2,046 | 41 | 98% | 0.60 | 0.17 | 3.5× |
| `df.select(pl.min_horizontal("price", "qty"))` | 2,032 | 39 | 98% | 0.53 | 0.14 | 3.7× |
| `df.select(pl.max_horizontal("price", "qty"))` | 2,032 | 37 | 98% | 0.55 | 0.14 | 4.1× |
| `df.select(pl.cum_sum_horizontal("price", "qty"))` | 2,031 | 46 | 98% | 0.60 | 0.16 | 3.8× |
| `df.select(pl.fold(pl.lit(0.0), lambda a, b: a + b, [pl.col("price", "qty")]))` | 2,182 | 39 | 98% | 0.64 | 0.14 | 4.5× |
| `df.select(pl.reduce(lambda a, b: a + b, [pl.col("price", "qty")]))` | 2,181 | 38 | 98% | 0.59 | 0.15 | 4.0× |
| `df.select(pl.cum_fold(pl.lit(0.0), lambda a, b: a + b, [pl.col("price", "qty")]))` | 2,186 | 45 | 98% | 0.64 | 0.16 | 4.0× |
| `df.select(pl.cum_reduce(lambda a, b: a + b, [pl.col("price", "qty")]))` | 2,184 | 45 | 98% | 0.65 | 0.17 | 3.9× |
| `df.select(pl.map_batches(["price", "qty"], lambda s: s[0] * s[1], return_dtype=pl.Float64))` | 2,182 | 39 | 98% | 0.58 | 0.14 | 4.1× |
| `df.group_by("key_low").agg(pl.map_groups(["price", "qty"], lambda s: (s[0] * s[1]).max(), return_dtype=pl.Float64, returns_scalar=True))` | 3,585 | 777 | **78%** | 1.07 | 0.59 | 1.8× |
| `df.select(pl.coalesce("price", "qty"))` | 2,038 | 38 | 98% | 0.51 | 0.14 | 3.6× |
| `df.select(pl.arctan2("price", "qty"))` | 2,040 | 36 | 98% | 0.64 | 0.22 | 3.0× |
| `df.select(pl.arg_sort_by("key_low", "id"))` | 3,545 | 145 | 96% | 1.44 | 0.48 | 3.0× |
| `df.select(pl.arg_where(pl.col("price") > 50))` | 1,888 | 35 | 98% | 0.55 | 0.13 | 4.3× |
| `df.select(pl.concat_str("category", "qty", separator="-"))` | 2,450 | 78 | 97% | 1.02 | 0.35 | 2.9× |
| `df.select(pl.format("{}: {}", "category", "qty"))` | 2,464 | 80 | 97% | 1.09 | 0.35 | 3.1× |
| `df.select(pl.concat_list("price", "qty"))` | 2,361 | 163 | 93% | 0.67 | 0.44 | 1.5× |
| `df.select(pl.list("price", "qty"))` | 2,362 | 175 | 93% | 0.70 | 0.43 | 1.6× |
| `df.select(pl.concat_arr("key_low", "qty"))` | 2,033 | 103 | 95% | 0.55 | 0.28 | 1.9× |
| `df.select(pl.struct("price", "qty"))` | 1,873 | 42 | 98% | 0.54 | 0.14 | 4.0× |
| `df.select(pl.from_epoch("id", time_unit="s"))` | 2,032 | 34 | 98% | 0.53 | 0.16 | 3.3× |
| `types.select(pl.date(2025, pl.col("ts").dt.month(), 1))` | 1,748 | 38 | 98% | 0.76 | 0.29 | 2.6× |
| `types.select(pl.datetime(2025, pl.col("ts").dt.month(), 1))` | 1,827 | 44 | 98% | 0.76 | 0.31 | 2.4× |
| `types.select(pl.time(pl.col("ts").dt.hour(), 30))` | 1,827 | 45 | 98% | 0.81 | 0.35 | 2.3× |
| `df.select(pl.duration(hours="qty"))` | 2,037 | 56 | 97% | 0.52 | 0.13 | 3.9× |
| `df.select(pl.row_index())` | 1,953 | 78 | 96% | 0.51 | 0.11 | 4.6× |
| `df.select(pl.int_range(pl.len()))` | 2,028 | 82 | 96% | 0.56 | 0.11 | 4.9× |
| `df.select(pl.int_ranges(0, pl.col("qty") % 5))` | 2,353 | 110 | 95% | 0.68 | 0.28 | 2.5× |
| `df.select(pl.linear_space(0, 1, pl.len()))` | 2,023 | 85 | 96% | 0.55 | 0.12 | 4.5× |
| `df.select(pl.linear_spaces(0, "qty", 3))` | 2,437 | 153 | 94% | 1.54 | 1.18 | 1.3× |
| `df.select(pl.repeat(1, pl.len()))` | 1,876 | 9 | 100% | 0.55 | 0.06 | 9.9× |
| `df.select(pl.ones(pl.len()))` | 1,873 | 11 | 99% | 0.50 | 0.07 | 7.2× |
| `df.select(pl.zeros(pl.len()))` | 1,874 | 11 | 99% | 0.50 | 0.05 | 9.3× |
| `pl.date_range(pl.date(1, 1, 1), pl.date(9999, 1, 1), eager=True)` | 78 | 24 | **69%** | 0.05 | 0.03 | 1.5× |
| `types.head(1_000_000).select(pl.date_ranges("day", pl.col("day") + pl.duration(days=3)))` | 1,719 | 91 | 95% | 0.67 | 0.18 | 3.8× |
| `pl.datetime_range(pl.datetime(2025, 1, 1), pl.datetime(2025, 8, 1), "1s", eager=True)` | 148 | 78 | **47%** | 0.09 | 0.11 | 0.8× |
| `types.head(1_000_000).select(pl.datetime_ranges("ts", pl.col("ts") + pl.duration(hours=3), "1h"))` | 1,698 | 96 | 94% | 0.62 | 0.16 | 3.9× |
| `pl.time_range(interval="10ms", eager=True)` | 75 | 72 | **4%** | 0.06 | 0.09 | 0.7× |
| `types.head(1_000_000).select(pl.time_ranges(pl.time(0), "clock", "1h"))` | 1,822 | 222 | 88% | 0.65 | 0.25 | 2.6× |
| `pl.select(pl.int_range(20_000_000).alias("n"))` | 161 | 77 | **52%** | 0.08 | 0.11 | 0.7× |
| `pl.sql("SELECT key_low, SUM(qty) FROM df GROUP BY key_low ORDER BY key_low", eager=True)` | 1,879 | 30 | 98% | 0.51 | 0.10 | 5.2× |
| `df.select(pl.sql_expr("price * qty AS total"))` | 2,032 | 37 | 98% | 0.56 | 0.15 | 3.7× |

</details>

<details>
<summary><b>Lazy queries</b> (19)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.scan_parquet("fact.parquet").collect()` | 1,892 | 391 | 79% | 0.79 | 0.81 | 1.0× |
| `pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50).collect()` | 363 | 138 | 62% | 0.45 | 0.46 | 1.0× |
| `pl.scan_parquet("fact.parquet").sort("price", "id").collect()` | 4,612 | 773 | 83% | 2.79 | 2.11 | 1.3× |
| `pl.scan_parquet("fact.parquet").group_by("key_high").agg(pl.col("price").max()).collect()` | 628 | 195 | 69% | 0.42 | 0.45 | 0.9× |
| `pl.scan_parquet("fact.parquet").join(pl.scan_parquet("dim.parquet"), on="key_high").collect()` | 2,040 | 657 | 68% | 1.10 | 1.27 | **0.9×** |
| `pl.scan_csv("fact.csv").filter(pl.col("price") > 50).collect()` | 1,193 | 183 | 85% | 0.67 | 0.59 | 1.1× |
| `pl.scan_ndjson("fact.ndjson").filter(pl.col("price") > 50).collect()` | 1,151 | 171 | 85% | 0.78 | 0.61 | 1.3× |
| `pl.scan_ipc("fact.arrow").filter(pl.col("price") > 50).collect()` | 1,368 | 174 | 87% | 0.59 | 0.63 | 0.9× |
| `pl.scan_lines("fact.csv").select(pl.len()).collect()` | 303 | 33 | 89% | 0.19 | 0.16 | 1.2× |
| `pl.collect_all([df.lazy().select(pl.col("price").max()), df.lazy().select(pl.col("qty").max())])` | 1,873 | 22 | 99% | 0.50 | 0.11 | 4.5× |
| `df.lazy().filter(pl.col("price") > 50).collect()` | 2,069 | 139 | 93% | 0.65 | 0.46 | 1.4× |
| `sum(part.height for part in pl.scan_parquet("fact.parquet").collect_batches())` | 138 | 68 | 51% | 0.37 | 0.36 | 1.0× |
| `df.lazy().map_batches(lambda part: part.head(1000)).collect()` | 1,870 | 11 | 99% | 0.48 | 0.01 | 42.5× |
| `df.lazy().filter(pl.col("price") > 50).cache().select(pl.len()).collect()` | 1,873 | 21 | 99% | 0.48 | 0.11 | 4.4× |
| `pl.scan_parquet("fact.parquet").sink_batches(lambda part: None)` | 123 | 60 | 51% | 0.37 | 0.36 | 1.0× |
| `pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50).sink_parquet("out.parquet")` | 73 | 57 | 22% | 0.58 | 0.57 | 1.0× |
| `pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50).sink_csv("out.csv")` | 64 | 45 | 29% | 0.62 | 0.62 | 1.0× |
| `pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50).sink_ndjson("out.ndjson")` | 72 | 48 | 34% | 0.73 | 0.71 | 1.0× |
| `pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50).sink_ipc("out.arrow")` | 71 | 41 | 42% | 0.42 | 0.44 | 1.0× |

</details>

<details>
<summary><b>Whole programs</b> (40)</summary>

| Program | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `read_all` | 1,897 | 112 | 94% | 0.87 | 0.54 | 1.6× |
| `filter_sum` | 2,564 | 29 | 99% | 0.63 | 0.13 | 4.7× |
| `filter_rows` | 1,930 | 55 | 97% | 0.57 | 0.40 | 1.4× |
| `with_columns` | 2,346 | 61 | 97% | 0.90 | 0.31 | 2.9× |
| `group_low` | 1,886 | 52 | 97% | 0.61 | 0.19 | 3.3× |
| `group_high` | 3,850 | 189 | 95% | 1.39 | 0.47 | 3.0× |
| `group_high_string` | 4,510 | 303 | 93% | 2.24 | 0.82 | 2.7× |
| `group_median` | 3,371 | 99 | 97% | 0.86 | 0.23 | 3.8× |
| `sort_float` | 4,707 | 454 | 90% | 3.62 | 1.68 | 2.2× |
| `sort_string` | 4,707 | 459 | 90% | 4.81 | 1.81 | 2.7× |
| `top_k` | 4,898 | 78 | 98% | 4.64 | 0.32 | 14.4× |
| `join_group` | 3,665 | 252 | 93% | 1.45 | 0.34 | 4.2× |
| `join_left` | 2,972 | 218 | 93% | 1.45 | 0.81 | 1.8× |
| `window_mean` | 2,230 | 87 | 96% | 0.80 | 0.29 | 2.7× |
| `unique` | 3,319 | 163 | 95% | 1.07 | 0.33 | 3.2× |
| `duplicates` | 4,498 | 191 | 96% | 3.49 | 1.05 | 3.3× |
| `by_day` | 3,245 | 48 | 99% | 0.79 | 0.20 | 4.0× |
| `files_filter` | 1,935 | 47 | 98% | 0.62 | 0.40 | 1.5× |
| `files_concat` | 2,968 | 204 | 93% | 0.95 | 0.20 | 4.9× |
| `lazy_from_eager` | 2,566 | 104 | 96% | 0.68 | 0.28 | 2.4× |
| `csv_group` | 2,548 | 207 | 92% | 0.87 | 0.68 | 1.3× |
| `csv_session` | 2,999 | 210 | 93% | 3.51 | 2.82 | 1.2× |
| `ipc_session` | 2,430 | 165 | 93% | 1.17 | 0.57 | 2.0× |
| `session` | 3,977 | 219 | 94% | 1.75 | 1.35 | 1.3× |
| `session_derived` | 3,621 | 343 | 91% | 1.91 | 0.92 | 2.1× |
| `in_memory` | 2,829 | 1,470 | **48%** | 2.71 | 1.99 | 1.4× |
| `cleanup` | 3,241 | 129 | 96% | 1.09 | 0.88 | 1.2× |
| `features` | 4,875 | 509 | 90% | 3.69 | 1.47 | 2.5× |
| `first_rows` | 2,771 | 44 | 98% | 0.79 | 0.15 | 5.3× |
| `describe` | 2,038 | 110 | 95% | 0.86 | 0.64 | 1.3× |
| `pivot` | 2,892 | 255 | 91% | 3.26 | 0.57 | 5.7× |
| `reshape` | 7,327 | 135 | 98% | 2.53 | 0.76 | 3.3× |
| `groups` | 2,998 | 512 | 83% | 2.63 | 1.89 | 1.4× |
| `chunks` | 2,102 | 235 | 89% | 0.64 | 0.30 | 2.1× |
| `series_filter` | 2,578 | 50 | 98% | 0.86 | 0.39 | 2.2× |
| `series_values` | 2,997 | 185 | 94% | 4.56 | 1.18 | 3.9× |
| `lazy_filter_sum` | 47 | 30 | 37% | 0.12 | 0.12 | 1.0× |
| `lazy_group_high` | 737 | 221 | 70% | 0.49 | 0.56 | 0.9× |
| `lazy_sort` | 4,640 | 775 | 83% | 2.98 | 2.21 | 1.3× |
| `lazy_join_group` | 431 | 120 | 72% | 0.36 | 0.32 | 1.1× |

</details>

<details>
<summary><b>The 22 queries of TPC-H</b> (22)</summary>

| Program | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `tpch_1` | 4,668 | 189 | 96% | 0.90 | 0.41 | 2.2× |
| `tpch_2` | 390 | 118 | **70%** | 0.16 | 0.15 | 1.1× |
| `tpch_3` | 4,325 | 145 | 97% | 1.02 | 0.31 | 3.3× |
| `tpch_4` | 4,448 | 69 | 98% | 0.80 | 0.10 | 8.0× |
| `tpch_5` | 9,981 | 341 | 97% | 2.34 | 0.52 | 4.5× |
| `tpch_6` | 2,945 | 171 | 94% | 0.61 | 0.58 | 1.1× |
| `tpch_7` | 3,596 | 203 | 94% | 0.95 | 0.64 | 1.5× |
| `tpch_8` | out of memory | 362 | | | 0.94 | |
| `tpch_9` | out of memory | 237 | | | 0.76 | |
| `tpch_10` | 13,274 | 264 | 98% | 3.36 | 0.44 | 7.7× |
| `tpch_11` | 1,038 | 48 | 95% | 0.31 | 0.13 | 2.4× |
| `tpch_12` | 7,392 | 62 | 99% | 2.14 | 0.14 | 15.8× |
| `tpch_13` | 1,707 | 205 | 88% | 0.49 | 0.25 | 2.0× |
| `tpch_14` | 7,388 | 114 | 98% | 2.17 | 0.15 | 14.2× |
| `tpch_15` | 2,743 | 53 | 98% | 0.53 | 0.14 | 3.9× |
| `tpch_16` | 1,003 | 139 | 86% | 0.32 | 0.11 | 3.0× |
| `tpch_17` | 3,243 | 188 | 94% | 0.65 | 0.32 | 2.1× |
| `tpch_18` | 5,501 | 423 | 92% | 1.13 | 0.37 | 3.1× |
| `tpch_19` | 7,461 | 105 | 99% | 2.24 | 0.16 | 13.8× |
| `tpch_20` | 3,803 | 153 | 96% | 0.86 | 0.22 | 3.9× |
| `tpch_21` | 11,588 | 224 | 98% | 3.47 | 0.96 | 3.6× |
| `tpch_22` | 651 | 112 | 83% | 0.23 | 0.16 | 1.4× |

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
