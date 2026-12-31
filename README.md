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
memory and the time of about 800 operations. Half of them take less than a tenth of the memory that
they take with Polars, and half of them are more than twice as fast. It also lists those that save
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
and `pereg` 2.2.0, which has the same engine as 0.0.1. The tables on groups, statistics of groups,
text, lists, structs and the whole programs without TPC-H are newer, as is the row of `partition_by`.
They are of 0.0.2, which is faster at `all`, `head`, `tail` and `n_unique` after a `group_by`, and at
going through the groups. Each operation is one line of code, measured on its own together with
reading the table that it uses:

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
| Reading files | 61% | 3 of 12 | 1.0× | 3 of 12 |
| Writing files, and converting to and from other formats | 72% | 12 of 34 | 1.1× | 1 of 34 |
| DataFrames: rows and columns | 89% | 77 of 90 | 1.6× | 3 of 90 |
| Joins, and putting tables together | 81% | 12 of 23 | 1.1× | 5 of 23 |
| Groups: methods of `group_by` | 92% | 21 of 24 | 2.7× | 0 of 24 |
| Statistics of 500 groups, `df.group_by("key_low").agg(…)` | 98% | 46 of 46 | 4.3× | 0 of 46 |
| Statistics of 5 million groups, `df.group_by("key_high").agg(…)` | 92% | 46 of 46 | 2.6× | 0 of 46 |
| Window functions, `df.select(…)` | 84% | 13 of 17 | 1.7× | 1 of 17 |
| Expressions: arithmetic, `df.select(…)` | 89% | 47 of 47 | 3.1× | 0 of 47 |
| Expressions: comparisons and conditions, `df.select(…)` | 98% | 23 of 27 | 4.7× | 0 of 27 |
| Expressions: statistics of a column, `df.select(…)` | 98% | 43 of 48 | 5.1× | 1 of 48 |
| Expressions: order and selection, `df.select(…)` | 85% | 26 of 38 | 2.9× | 0 of 38 |
| Expressions: running and moving values, `df.select(…)` | 88% | 27 of 39 | 2.9× | 1 of 39 |
| Expressions: missing values, conversions and own functions, `df.select(…)` | 93% | 23 of 24 | 3.0× | 0 of 24 |
| Text: `.str`, `text.select(…)` | 91% | 49 of 49 | 2.6× | 1 of 49 |
| Dates and times: `.dt`, `types.select(…)` | 95% | 47 of 47 | 3.5× | 0 of 47 |
| Lists: `.list`, `nested.select(…)` | 91% | 44 of 44 | 3.0× | 0 of 44 |
| Arrays: `.arr`, `nested.select(…)` | 92% | 32 of 32 | 2.2× | 0 of 32 |
| Structs, maps, categories and binary data: `.struct`, `.map`, `.cat`, `.bin` | 92% | 33 of 33 | 3.1× | 0 of 33 |
| Single columns: `df["price"]` | 90% | 27 of 32 | 3.9× | 0 of 32 |
| Functions | 91% | 34 of 45 | 2.6× | 3 of 45 |
| Lazy queries | 1% | no goal | 1.0× | 1 of 19 |
| Whole programs | 89% | 34 of 36 | 1.7× | 2 of 40 |
| The 22 queries of TPC-H | 93% | 18 of 20 | 2.8× | 0 of 20 |
| **All single operations, except lazy queries** | 92% | 685 of 797 | 2.9× | 19 of 797 |

19 operations need about as much memory as with Polars. They save less than 10%:

- `pl.read_ipc_stream("fact.arrows")`
- `pl.read_json("fact.json")`
- `pl.read_database("SELECT * FROM fact", sqlite3.connect("fact.sqlite"))`
- `df.write_ipc_stream("out.arrows")`
- `df.write_json("out.json")`
- `df.write_avro("out.avro")`
- `len(df.serialize())`
- `pl.DataFrame.deserialize(io.BytesIO(df.serialize()))`
- `df.to_arrow()`
- `df.to_struct()`
- `pl.from_arrow(df.to_arrow())`
- `pl.from_dict(df.to_dict())`
- `df.is_sorted("ts")`
- `df.gather(np.arange(0, df.height, 3)[::-1])`
- `df.hash_rows()`
- `df.shrink_to_fit()`
- `df.join_where(pl.DataFrame({"low": [0, 90], "high": [10, 100]}), pl.col("qty") >= pl.col("low"), pl.col("qty") < pl.col("high"))`
- `df.head(df.height // 2).extend(df.tail(df.height // 2))`
- `pl.concat([df, dim], how="diagonal")`

8 operations take at least 1.5 times as long as with Polars, the slowest first:

- `df.select(pl.col("price").head(1_000_000).rolling_map(lambda s: s.max(), 10))`
- `df.fill_null(strategy="forward")`
- `pl.union([df, df])`
- `sum(part["qty"].sum() for part in df.iter_slices(100_000))`
- `df.reverse()`
- `df.join_asof(df.gather_every(10).select("ts", "key_low", last="price"), on="ts", by="key_low")`
- `df.select(pl.col("price").implode())`
- `df.join_asof(df.gather_every(10).select("ts", last="price"), on="ts")`

All results:

<details>
<summary><b>Reading files</b> (12)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.read_parquet("fact.parquet")` | 1,897 | 252 | 87% | 0.77 | 0.63 | 1.2× |
| `pl.read_parquet("fact.parquet", columns=["id", "price"])` | 332 | 64 | 81% | 0.20 | 0.17 | 1.1× |
| `pl.read_parquet("fact_parts/*.parquet")` | 1,896 | 489 | **74%** | 0.78 | 0.64 | 1.2× |
| `pl.read_csv("fact.csv")` | 1,779 | 477 | **73%** | 0.84 | 1.08 | **0.8×** |
| `pl.read_csv("fact.csv", columns=["id", "price"])` | 614 | 171 | **72%** | 0.36 | 0.36 | 1.0× |
| `pl.read_ipc("fact.arrow")` | 2,431 | 223 | 91% | 0.82 | 0.76 | 1.1× |
| `pl.read_ipc_stream("fact.arrows")` | 1,757 | 1,759 | **0%** | 2.32 | 2.31 | 1.0× |
| `pl.read_ndjson("fact.ndjson")` | 1,543 | 897 | **42%** | 0.87 | 1.07 | **0.8×** |
| `pl.read_json("fact.json")` | 2,974 | 2,804 | **6%** | 2.71 | 2.64 | 1.0× |
| `pl.read_lines("fact.csv")` | 1,306 | 648 | **50%** | 1.02 | 1.28 | **0.8×** |
| `pl.read_avro("fact.avro")` | 829 | 719 | **13%** | 1.04 | 1.07 | 1.0× |
| `pl.read_database("SELECT * FROM fact", sqlite3.connect("fact.sqlite"))` | 1,094 | 1,095 | **0%** | 3.88 | 4.11 | 0.9× |

</details>

<details>
<summary><b>Writing files, and converting to and from other formats</b> (34)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `df.write_parquet("out.parquet")` | 1,911 | 252 | 87% | 1.98 | 1.89 | 1.1× |
| `df.write_csv("out.csv")` | 1,879 | 293 | 84% | 2.01 | 1.91 | 1.1× |
| `df.write_ipc("out.arrow")` | 1,888 | 251 | 87% | 1.26 | 1.02 | 1.2× |
| `df.write_ipc_stream("out.arrows")` | 3,313 | 3,296 | **1%** | 1.54 | 1.61 | 1.0× |
| `df.write_ndjson("out.ndjson")` | 1,882 | 273 | 85% | 2.76 | 2.69 | 1.0× |
| `df.write_json("out.json")` | 1,905 | 1,902 | **0%** | 6.63 | 7.26 | 0.9× |
| `df.write_avro("out.avro")` | 1,906 | 1,898 | **0%** | 2.45 | 2.41 | 1.0× |
| `len(df.serialize())` | 4,966 | 4,961 | **0%** | 1.94 | 2.03 | 1.0× |
| `pl.DataFrame.deserialize(io.BytesIO(df.serialize()))` | 5,771 | 5,248 | **9%** | 3.53 | 3.59 | 1.0× |
| `df.to_arrow()` | 2,719 | 2,713 | **0%** | 0.76 | 0.73 | 1.0× |
| `df.to_pandas()` | 4,818 | 3,450 | **28%** | 1.00 | 0.97 | 1.0× |
| `df.select("id", "price", "qty").to_numpy()` | 2,798 | 1,345 | **52%** | 0.61 | 0.30 | 2.1× |
| `df["price"].to_numpy()` | 2,030 | 329 | 84% | 0.56 | 0.21 | 2.7× |
| `df["price"].to_pandas()` | 2,179 | 488 | **78%** | 0.54 | 0.17 | 3.1× |
| `df["price"].to_arrow()` | 2,028 | 333 | 84% | 0.51 | 0.11 | 4.6× |
| `df["price"].to_list()` | 2,586 | 911 | **65%** | 0.84 | 0.44 | 1.9× |
| `df.to_dict()` | 1,885 | 146 | 92% | 0.94 | 0.83 | 1.1× |
| `df.head(1_000_000).to_dicts()` | 2,470 | 810 | **67%** | 1.61 | 1.23 | 1.3× |
| `df.to_struct()` | 1,887 | 1,892 | **0%** | 0.79 | 0.80 | 1.0× |
| `df.to_series(3)` | 1,873 | 48 | 97% | 0.50 | 0.12 | 4.1× |
| `df.to_init_repr()` | 1,873 | 18 | 99% | 0.45 | 0.03 | 16.5× |
| `df.head(1_000_000).rows()` | 2,251 | 577 | **74%** | 1.16 | 0.78 | 1.5× |
| `df.head(1_000_000).rows_by_key("key_low")` | 2,196 | 532 | **76%** | 1.11 | 0.76 | 1.5× |
| `sum(qty for (qty,) in df.select("qty").iter_rows())` | 1,866 | 120 | 94% | 1.63 | 1.38 | 1.2× |
| `sum(part["qty"].sum() for part in df.iter_slices(100_000))` | 1,872 | 216 | 88% | 0.47 | 0.88 | **0.5×** |
| `[column.null_count() for column in df.iter_columns()]` | 1,874 | 190 | 90% | 0.46 | 0.41 | 1.1× |
| `pl.from_arrow(df.to_arrow())` | 3,334 | 3,329 | **0%** | 1.13 | 1.12 | 1.0× |
| `pl.from_pandas(df.to_pandas())` | 4,972 | 4,098 | **18%** | 1.57 | 1.72 | 0.9× |
| `pl.from_numpy(df.select("id", "qty").to_numpy(), schema=["id", "qty"])` | 2,336 | 712 | **70%** | 0.60 | 0.24 | 2.5× |
| `pl.from_dataframe(df.select("id", "price").to_arrow())` | 2,186 | 647 | **70%** | 0.56 | 0.25 | 2.3× |
| `pl.from_dict(df.to_dict())` | 1,897 | 1,850 | **2%** | 0.77 | 0.79 | 1.0× |
| `pl.from_dicts(df.head(1_000_000).to_dicts())` | 2,553 | 818 | **68%** | 2.31 | 1.97 | 1.2× |
| `pl.from_records(df.head(1_000_000).rows(), orient="row")` | 2,288 | 577 | **75%** | 2.05 | 1.84 | 1.1× |
| `pl.json_normalize(df.select("id", "qty").head(1_000_000).to_dicts())` | 2,258 | 480 | **79%** | 1.48 | 1.04 | 1.4× |

</details>

<details>
<summary><b>DataFrames: rows and columns</b> (90)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `df.filter(pl.col("price") > 50)` | 2,130 | 79 | 96% | 0.61 | 0.39 | 1.6× |
| `df.filter(pl.col("category") == "category_7")` | 1,880 | 45 | 98% | 0.50 | 0.32 | 1.5× |
| `df.filter(pl.col("user").str.contains("99"))` | 1,949 | 74 | 96% | 0.60 | 0.38 | 1.6× |
| `df.filter(pl.col("price") > pl.col("price").mean())` | 2,287 | 108 | 95% | 0.70 | 0.49 | 1.4× |
| `df.filter(df["price"] > 50)` | 2,129 | 81 | 96% | 0.63 | 0.39 | 1.6× |
| `df.remove(pl.col("price") > 50)` | 3,023 | 337 | 89% | 0.85 | 0.54 | 1.6× |
| `df.select("id", "price")` | 1,874 | 62 | 97% | 0.50 | 0.18 | 2.8× |
| `df.select(total=pl.col("price") * pl.col("qty"))` | 2,026 | 85 | 96% | 0.52 | 0.12 | 4.2× |
| `df.select_seq(total=pl.col("price") * pl.col("qty"))` | 2,028 | 86 | 96% | 0.55 | 0.13 | 4.3× |
| `df.with_columns(total=pl.col("price") * pl.col("qty"))` | 2,050 | 356 | 83% | 0.83 | 0.67 | 1.3× |
| `df.with_columns_seq(total=pl.col("price") * pl.col("qty"))` | 2,049 | 363 | 82% | 0.85 | 0.70 | 1.2× |
| `df.with_row_index()` | 1,976 | 336 | 83% | 0.82 | 0.78 | 1.0× |
| `df.drop("user", "category")` | 1,875 | 122 | 93% | 0.57 | 0.37 | 1.5× |
| `df.drop_in_place("user")` | 1,875 | 139 | 93% | 0.64 | 0.28 | 2.3× |
| `df.get_column("price")` | 1,873 | 48 | 97% | 0.50 | 0.12 | 4.2× |
| `df.get_columns()` | 1,884 | 148 | 92% | 0.89 | 0.76 | 1.2× |
| `df.insert_column(0, (pl.col("qty") * 2).alias("double"))` | 1,974 | 356 | 82% | 0.81 | 0.67 | 1.2× |
| `df.replace_column(4, df["qty"] * 2)` | 1,975 | 359 | 82% | 0.79 | 0.76 | 1.1× |
| `df.hstack(df.select(double=pl.col("qty") * 2))` | 1,981 | 312 | 84% | 0.81 | 0.76 | 1.1× |
| `df.cast({"qty": pl.Float64, "id": pl.String})` | 2,305 | 372 | 84% | 1.46 | 0.75 | 1.9× |
| `df.match_to_schema(df.schema)` | 1,894 | 253 | 87% | 0.78 | 0.62 | 1.3× |
| `df.map_columns("price", lambda column: column * 2)` | 2,039 | 347 | 83% | 0.83 | 0.67 | 1.2× |
| `df.head(1_000_000).map_rows(lambda row: (row[0], row[4] * 2))` | 1,873 | 192 | 90% | 1.06 | 0.67 | 1.6× |
| `df.sort("price")` | 4,759 | 676 | 86% | 2.57 | 1.83 | 1.4× |
| `df.sort("key_high")` | 4,633 | 680 | 85% | 2.52 | 1.85 | 1.4× |
| `df.sort("user")` | 4,859 | 815 | 83% | 5.86 | 2.26 | 2.6× |
| `df.sort("key_low", "price", descending=[False, True])` | 5,013 | 674 | 87% | 2.94 | 2.16 | 1.4× |
| `df.select("price").sort("price")` | 2,179 | 347 | 84% | 0.73 | 0.56 | 1.3× |
| `df.is_sorted("ts")` | 1,868 | 1,865 | **0%** | 0.47 | 0.49 | 0.9× |
| `df.top_k(100, by=["price", "id"])` | 4,179 | 113 | 97% | 1.33 | 0.29 | 4.5× |
| `df.bottom_k(100, by=["price", "id"])` | 4,180 | 98 | 98% | 1.31 | 0.30 | 4.4× |
| `df.reverse()` | 3,641 | 695 | 81% | 1.29 | 2.32 | **0.6×** |
| `df.head(1000)` | 1,870 | 16 | 99% | 0.46 | 0.02 | 24.1× |
| `df.tail(1000)` | 1,873 | 15 | 99% | 0.47 | 0.01 | 65.0× |
| `df.slice(df.height // 4, df.height // 2)` | 1,877 | 234 | 88% | 0.63 | 0.34 | 1.9× |
| `df.gather(np.arange(0, df.height, 3)[::-1])` | 2,528 | 2,849 | **-13%** | 1.25 | 1.49 | **0.8×** |
| `df.gather_every(3)` | 2,397 | 1,017 | **58%** | 0.74 | 0.63 | 1.2× |
| `df.row(1000)` | 1,871 | 14 | 99% | 0.47 | 0.01 | 36.2× |
| `df.row(by_predicate=pl.col("id") == 1000)` | 1,875 | 22 | 99% | 0.47 | 0.02 | 25.3× |
| `df.item(1000, "price")` | 1,868 | 177 | 90% | 0.45 | 0.09 | 4.9× |
| `df.sample(fraction=0.1, seed=1)` | 2,091 | 399 | 81% | 1.05 | 0.89 | 1.2× |
| `df.sample(fraction=1.0, shuffle=True, seed=1)` | 3,580 | 942 | **74%** | 5.98 | 3.91 | 1.5× |
| `df.shift(1)` | 1,899 | 342 | 82% | 0.82 | 0.65 | 1.3× |
| `df.unique("key_low")` | 3,372 | 172 | 95% | 0.77 | 0.46 | 1.7× |
| `df.unique("user", keep="first", maintain_order=True)` | 4,497 | 468 | 90% | 2.24 | 2.15 | 1.0× |
| `df.unique()` | 8,149 | 588 | 93% | 2.98 | 1.98 | 1.5× |
| `df.n_unique("user")` | 2,018 | 458 | **77%** | 3.36 | 1.44 | 2.3× |
| `df.n_unique()` | 7,363 | 390 | 95% | 3.19 | 0.75 | 4.2× |
| `df.select("key_high", "qty").is_duplicated()` | 5,266 | 252 | 95% | 1.38 | 0.53 | 2.6× |
| `df.select("key_high", "qty").is_unique()` | 5,241 | 251 | 95% | 1.37 | 0.52 | 2.6× |
| `df.drop_nulls()` | 3,198 | 273 | 91% | 0.88 | 0.66 | 1.3× |
| `df.drop_nans()` | 1,896 | 553 | **71%** | 0.77 | 0.63 | 1.2× |
| `df.fill_null(0)` | 2,049 | 341 | 83% | 0.76 | 0.62 | 1.2× |
| `df.fill_null(strategy="forward")` | 3,245 | 1,352 | **58%** | 0.98 | 2.43 | **0.4×** |
| `df.fill_nan(0)` | 1,899 | 346 | 82% | 0.77 | 0.64 | 1.2× |
| `df.select("id", "price").interpolate()` | 2,334 | 360 | 85% | 0.65 | 0.31 | 2.1× |
| `df.null_count()` | 1,871 | 109 | 94% | 0.45 | 0.37 | 1.2× |
| `df.count()` | 1,874 | 108 | 94% | 0.45 | 0.36 | 1.3× |
| `df.select("price", "qty").sum()` | 1,874 | 39 | 98% | 0.46 | 0.09 | 5.1× |
| `df.select("price", "qty").mean()` | 1,875 | 40 | 98% | 0.47 | 0.09 | 5.1× |
| `df.select("price", "qty").median()` | 1,900 | 340 | 82% | 0.50 | 0.16 | 3.1× |
| `df.min()` | 1,871 | 128 | 93% | 0.60 | 0.41 | 1.5× |
| `df.max()` | 1,876 | 115 | 94% | 0.60 | 0.45 | 1.3× |
| `df.select("price", "qty").std()` | 1,872 | 44 | 98% | 0.51 | 0.11 | 4.7× |
| `df.select("price", "qty").var()` | 1,870 | 39 | 98% | 0.49 | 0.11 | 4.7× |
| `df.select("price", "qty").quantile(0.9)` | 1,902 | 327 | 83% | 0.51 | 0.15 | 3.3× |
| `df.select("price", "qty").product()` | 2,030 | 472 | **77%** | 0.54 | 0.27 | 2.0× |
| `df.select("price", "qty", "key_low").drop_nulls().corr()` | 3,330 | 1,498 | **55%** | 0.88 | 0.55 | 1.6× |
| `df.describe()` | 2,049 | 246 | 88% | 0.81 | 0.86 | 0.9× |
| `df.select("price", "qty", "key_low").sum_horizontal()` | 2,041 | 278 | 86% | 0.52 | 0.21 | 2.5× |
| `df.select("price", "qty", "key_low").mean_horizontal()` | 2,043 | 285 | 86% | 0.56 | 0.24 | 2.3× |
| `df.select("price", "qty", "key_low").min_horizontal()` | 2,041 | 193 | 91% | 0.53 | 0.20 | 2.6× |
| `df.select("price", "qty", "key_low").max_horizontal()` | 2,039 | 216 | 89% | 0.51 | 0.22 | 2.3× |
| `df.select("price", "qty", "key_low").fold(lambda a, b: a + b)` | 2,341 | 156 | 93% | 0.63 | 0.15 | 4.4× |
| `df.hash_rows()` | 2,176 | 2,168 | **0%** | 0.73 | 0.80 | 0.9× |
| `df.equals(pl.read_parquet("fact.parquet"))` | 3,706 | 339 | 91% | 1.25 | 0.85 | 1.5× |
| `df.estimated_size()` | 1,870 | 731 | **61%** | 0.50 | 0.46 | 1.1× |
| `df.rechunk()` | 3,244 | 249 | 92% | 0.92 | 0.63 | 1.5× |
| `df.shrink_to_fit()` | 3,231 | 3,227 | **0%** | 1.20 | 1.19 | 1.0× |
| `df.glimpse(return_type="string")` | 1,867 | 18 | 99% | 0.46 | 0.02 | 20.9× |
| `df.pivot("key_low", index="category", values="price", aggregate_function="mean")` | 2,942 | 408 | 86% | 3.03 | 0.74 | 4.1× |
| `df.unpivot(on=["price", "qty"], index="id")` | 3,246 | 127 | 96% | 0.95 | 0.37 | 2.6× |
| `df.select("price").unstack(step=df.height // 10)` | 1,872 | 208 | 89% | 0.49 | 0.13 | 3.9× |
| `df.select("price", "qty").head(1000).transpose()` | 1,878 | 18 | 99% | 0.47 | 0.02 | 27.8× |
| `df.select("category").to_dummies()` | 5,737 | 595 | 90% | 2.18 | 1.83 | 1.2× |
| `nested.select("id", "numbers").explode("numbers")` | 3,150 | 342 | 89% | 1.35 | 0.41 | 3.3× |
| `nested.select("id", "point").unnest("point")` | 2,426 | 298 | 88% | 0.85 | 0.44 | 1.9× |
| `df.select("ts", "price").unique("ts", keep="first", maintain_order=True).upsample("ts", every="1s")` | 4,194 | 1,238 | **70%** | 2.84 | 2.25 | 1.3× |
| `df.partition_by("category")` | 4,657 | 547 | 88% | 3.24 | 3.16 | 1.0× |
| `df.sql("SELECT category, MAX(price) FROM self GROUP BY category ORDER BY category")` | 1,882 | 136 | 93% | 0.52 | 0.15 | 3.4× |

</details>

<details>
<summary><b>Joins, and putting tables together</b> (23)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `df.join(dim, on="key_high")` | 3,670 | 384 | 90% | 1.77 | 1.03 | 1.7× |
| `df.join(dim, on="key_high", how="left")` | 2,950 | 473 | 84% | 1.56 | 1.04 | 1.5× |
| `df.join(dim, on="key_high", how="right")` | 4,236 | 791 | 81% | 2.62 | 2.47 | 1.1× |
| `df.join(dim, on="key_high", how="full")` | 4,319 | 992 | **77%** | 3.57 | 1.94 | 1.8× |
| `df.join(dim, on="key_high", how="semi")` | 3,352 | 387 | 88% | 1.48 | 0.86 | 1.7× |
| `df.join(dim, on="key_high", how="anti")` | 2,348 | 345 | 85% | 0.95 | 0.70 | 1.4× |
| `df.head(10_000).join(dim.head(1_000), how="cross")` | 2,908 | 980 | **66%** | 0.76 | 0.28 | 2.8× |
| `df.join(df.group_by("user").len(), on="user")` | 4,507 | 638 | 86% | 3.89 | 2.79 | 1.4× |
| `df.join_asof(df.gather_every(10).select("ts", last="price"), on="ts")` | 2,246 | 701 | **69%** | 1.16 | 1.77 | **0.7×** |
| `df.join_asof(df.gather_every(10).select("ts", "key_low", last="price"), on="ts", by="key_low")` | 2,334 | 751 | **68%** | 1.32 | 2.31 | **0.6×** |
| `df.join_where(pl.DataFrame({"low": [0, 90], "high": [10, 100]}), pl.col("qty") >= pl.col("low"), pl.col("qty") < pl.col("high"))` | 3,655 | 3,537 | **3%** | 4.37 | 2.41 | 1.8× |
| `df.update(dim.select("key_high", price="weight"), on="key_high")` | 3,970 | 516 | 87% | 1.65 | 1.28 | 1.3× |
| `df.merge_sorted(df.gather_every(3), key="id")` | 4,667 | 1,917 | **59%** | 2.60 | 3.02 | **0.9×** |
| `df.vstack(df)` | 1,896 | 333 | 82% | 1.05 | 1.17 | 0.9× |
| `df.head(df.height // 2).extend(df.tail(df.height // 2))` | 2,634 | 2,377 | **10%** | 0.95 | 0.96 | 1.0× |
| `pl.concat([df, df])` | 1,900 | 323 | 83% | 1.07 | 1.14 | 0.9× |
| `pl.concat([df, dim], how="diagonal")` | 1,975 | 1,965 | **0%** | 0.92 | 0.90 | 1.0× |
| `pl.concat([df, dim], how="diagonal_relaxed")` | 1,976 | 344 | 83% | 0.92 | 0.71 | 1.3× |
| `pl.concat([df, df.select(double=pl.col("qty") * 2)], how="horizontal")` | 1,976 | 295 | 85% | 0.79 | 0.74 | 1.1× |
| `pl.concat([df.select("key_high", "price").unique("key_high", keep="first"), dim], how="align")` | 2,877 | 463 | 84% | 2.00 | 1.20 | 1.7× |
| `pl.union([df, df])` | 1,900 | 839 | **56%** | 1.07 | 2.49 | **0.4×** |
| `pl.merge_sorted([df, df.gather_every(3)], key="id")` | 4,670 | 1,924 | **59%** | 2.84 | 3.18 | **0.9×** |
| `pl.align_frames(df.select("id", "price"), df.gather_every(3).select("id", "qty"), on="id")` | 4,035 | 2,141 | **47%** | 3.18 | 3.41 | 0.9× |

</details>

<details>
<summary><b>Groups: methods of <code>group_by</code></b> (24)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `df.group_by("key_low").agg(pl.col("price").mean(), pl.col("qty").sum(), pl.len())` | 3,357 | 69 | 98% | 0.77 | 0.17 | 4.5× |
| `df.group_by("category").agg(pl.col("price").mean(), pl.col("qty").sum(), pl.len())` | 1,885 | 155 | 92% | 0.74 | 0.21 | 3.5× |
| `df.group_by("key_low", "category").agg(pl.col("price").mean(), pl.len())` | 4,445 | 374 | 92% | 1.55 | 0.42 | 3.7× |
| `df.group_by("user").agg(pl.col("price").mean(), pl.len())` | 4,485 | 589 | 87% | 2.83 | 1.36 | 2.1× |
| `df.group_by("key_low").all()` | 4,774 | 1,032 | **78%** | 3.10 | 2.79 | 1.1× |
| `df.group_by("key_low").first()` | 1,900 | 140 | 93% | 0.82 | 0.62 | 1.3× |
| `df.group_by("key_low").last()` | 3,357 | 156 | 95% | 0.89 | 0.71 | 1.2× |
| `df.group_by("key_low").head(2)` | 3,362 | 119 | 96% | 1.01 | 0.56 | 1.8× |
| `df.group_by("key_low").tail(2)` | 3,358 | 127 | 96% | 1.01 | 0.60 | 1.7× |
| `df.group_by("key_low").len()` | 3,354 | 41 | 99% | 0.70 | 0.09 | 7.8× |
| `df.select("key_low", "price", "qty").group_by("key_low").sum()` | 2,307 | 69 | 97% | 0.76 | 0.23 | 3.4× |
| `df.select("key_low", "price", "qty").group_by("key_low").mean()` | 2,290 | 74 | 97% | 0.75 | 0.21 | 3.6× |
| `df.select("key_low", "price", "qty").group_by("key_low").median()` | 2,302 | 282 | 88% | 0.97 | 0.34 | 2.9× |
| `df.select("key_low", "price", "qty").group_by("key_low").quantile(0.9)` | 2,300 | 267 | 88% | 0.93 | 0.34 | 2.7× |
| `df.group_by("key_low").min()` | 1,894 | 171 | 91% | 0.92 | 0.77 | 1.2× |
| `df.group_by("key_low").max()` | 1,897 | 170 | 91% | 0.86 | 0.70 | 1.2× |
| `df.group_by("key_low").n_unique()` | 3,362 | 815 | **76%** | 2.13 | 2.11 | 1.0× |
| `df.group_by("key_high").having(pl.len() > 6).agg(pl.col("price").sum())` | 3,827 | 294 | 92% | 1.73 | 0.63 | 2.8× |
| `df.group_by("key_low").map_groups(lambda group: group.head(1))` | 3,634 | 559 | 85% | 5.14 | 1.21 | 4.2× |
| `[(key, group["qty"].sum()) for (key,), group in df.group_by("category", maintain_order=True)]` | 3,844 | 236 | 94% | 1.93 | 0.47 | 4.1× |
| `df.group_by("key_low", maintain_order=True).agg(pl.col("price").max())` | 3,364 | 103 | 97% | 1.04 | 0.22 | 4.8× |
| `df.group_by_dynamic("ts", every="1h").agg(pl.col("price").max())` | 3,232 | 58 | 98% | 0.94 | 0.22 | 4.2× |
| `df.group_by_dynamic("ts", every="1d", group_by="category").agg(pl.col("price").max())` | 6,295 | 2,977 | **53%** | 7.15 | 6.41 | 1.1× |
| `df.rolling("ts", period="1m").agg(pl.col("price").max())` | 3,524 | 236 | 93% | 1.98 | 0.87 | 2.3× |

</details>

<details>
<summary><b>Statistics of 500 groups, <code>df.group_by("key_low").agg(…)</code></b> (46)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").sum()` | 3,356 | 64 | 98% | 1.11 | 0.17 | 6.5× |
| `pl.col("price").mean()` | 3,350 | 61 | 98% | 0.74 | 0.18 | 4.2× |
| `pl.col("price").median()` | 3,355 | 237 | 93% | 1.09 | 0.31 | 3.6× |
| `pl.col("price").min()` | 3,355 | 65 | 98% | 1.02 | 0.18 | 5.7× |
| `pl.col("price").max()` | 3,352 | 61 | 98% | 0.72 | 0.19 | 3.7× |
| `pl.col("price").std()` | 3,357 | 62 | 98% | 1.04 | 0.17 | 6.2× |
| `pl.col("price").var()` | 3,357 | 58 | 98% | 1.03 | 0.17 | 6.0× |
| `pl.col("price").quantile(0.9)` | 3,359 | 247 | 93% | 1.04 | 0.30 | 3.4× |
| `pl.col("price").skew()` | 3,361 | 65 | 98% | 1.04 | 0.19 | 5.4× |
| `pl.col("price").kurtosis()` | 3,358 | 61 | 98% | 1.13 | 0.16 | 6.9× |
| `pl.col("price").product()` | 3,499 | 255 | 93% | 1.19 | 0.30 | 4.0× |
| `pl.col("price").count()` | 3,365 | 60 | 98% | 0.94 | 0.15 | 6.1× |
| `pl.col("price").null_count()` | 3,363 | 60 | 98% | 0.93 | 0.16 | 5.8× |
| `pl.col("price").has_nulls()` | 3,369 | 60 | 98% | 0.89 | 0.15 | 5.7× |
| `pl.col("price").n_unique()` | 3,364 | 435 | 87% | 1.18 | 0.39 | 3.0× |
| `pl.col("price").approx_n_unique()` | 3,499 | 249 | 93% | 1.15 | 0.30 | 3.9× |
| `pl.col("price").first()` | 1,874 | 61 | 97% | 0.66 | 0.18 | 3.7× |
| `pl.col("price").last()` | 3,363 | 59 | 98% | 0.88 | 0.16 | 5.4× |
| `pl.col("price").arg_min()` | 3,365 | 238 | 93% | 0.99 | 0.27 | 3.6× |
| `pl.col("price").arg_max()` | 3,363 | 245 | 93% | 1.00 | 0.27 | 3.7× |
| `pl.col("price").min_by("id")` | 3,359 | 143 | 96% | 0.94 | 0.24 | 3.9× |
| `pl.col("price").max_by("id")` | 3,362 | 153 | 95% | 0.93 | 0.26 | 3.5× |
| `pl.col("price").sort_by("ts").last()` | 3,360 | 79 | 98% | 0.95 | 0.26 | 3.6× |
| `pl.col("price").top_k(3)` | 3,503 | 265 | 92% | 1.27 | 0.30 | 4.3× |
| `pl.col("price").bottom_k(3)` | 3,499 | 264 | 92% | 1.21 | 0.30 | 4.0× |
| `pl.col("price").head(3)` | 3,361 | 57 | 98% | 0.94 | 0.16 | 5.9× |
| `pl.col("price").tail(3)` | 3,356 | 54 | 98% | 0.98 | 0.16 | 6.2× |
| `pl.col("price").implode()` | 3,635 | 380 | 90% | 1.24 | 0.41 | 3.1× |
| `pl.col("price").sort()` | 3,672 | 390 | 89% | 1.60 | 0.62 | 2.6× |
| `pl.col("price").cum_sum()` | 3,922 | 460 | 88% | 1.43 | 0.48 | 3.0× |
| `pl.col("price").rank()` | 3,881 | 471 | 88% | 1.98 | 0.69 | 2.9× |
| `pl.col("price").filter(pl.col("qty") > 50).sum()` | 3,387 | 80 | 98% | 0.72 | 0.20 | 3.6× |
| `(pl.col("price") * pl.col("qty")).sum()` | 1,900 | 70 | 96% | 0.73 | 0.19 | 3.8× |
| `(pl.col("qty") > 98).any()` | 3,367 | 55 | 98% | 0.87 | 0.11 | 7.8× |
| `(pl.col("qty") > 1).all()` | 3,370 | 53 | 98% | 0.91 | 0.12 | 7.8× |
| `pl.col("qty").mode().min()` | 3,421 | 210 | 94% | 1.15 | 0.22 | 5.1× |
| `pl.col("qty").entropy()` | 3,428 | 64 | 98% | 1.09 | 0.18 | 6.2× |
| `pl.col("qty").bitwise_and()` | 3,368 | 58 | 98% | 0.95 | 0.11 | 8.7× |
| `pl.col("qty").bitwise_or()` | 3,359 | 57 | 98% | 0.98 | 0.11 | 9.2× |
| `pl.col("qty").bitwise_xor()` | 3,360 | 58 | 98% | 0.98 | 0.12 | 8.1× |
| `pl.corr("price", "qty")` | 3,783 | 304 | 92% | 1.51 | 0.36 | 4.2× |
| `pl.cov("price", "qty")` | 3,779 | 311 | 92% | 1.53 | 0.37 | 4.2× |
| `pl.col("category").n_unique()` | 3,368 | 536 | 84% | 1.02 | 0.30 | 3.4× |
| `pl.col("category").max()` | 1,877 | 69 | 96% | 0.72 | 0.12 | 5.9× |
| `pl.col("category").first()` | 3,360 | 65 | 98% | 0.72 | 0.12 | 5.8× |
| `pl.len()` | 1,874 | 44 | 98% | 0.66 | 0.09 | 7.2× |

</details>

<details>
<summary><b>Statistics of 5 million groups, <code>df.group_by("key_high").agg(…)</code></b> (46)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").sum()` | 3,821 | 295 | 92% | 1.74 | 0.66 | 2.6× |
| `pl.col("price").mean()` | 3,764 | 287 | 92% | 1.75 | 0.61 | 2.9× |
| `pl.col("price").median()` | 3,769 | 279 | 93% | 1.87 | 0.72 | 2.6× |
| `pl.col("price").min()` | 3,822 | 280 | 93% | 1.70 | 0.65 | 2.6× |
| `pl.col("price").max()` | 3,814 | 283 | 93% | 1.69 | 0.64 | 2.7× |
| `pl.col("price").std()` | 3,762 | 300 | 92% | 1.75 | 0.68 | 2.6× |
| `pl.col("price").var()` | 3,823 | 290 | 92% | 1.66 | 0.65 | 2.5× |
| `pl.col("price").quantile(0.9)` | 3,734 | 289 | 92% | 2.08 | 0.73 | 2.9× |
| `pl.col("price").skew()` | 3,835 | 300 | 92% | 1.86 | 0.70 | 2.7× |
| `pl.col("price").kurtosis()` | 3,771 | 300 | 92% | 1.75 | 0.68 | 2.6× |
| `pl.col("price").product()` | 5,433 | 361 | 93% | 4.57 | 1.90 | 2.4× |
| `pl.col("price").count()` | 3,826 | 282 | 93% | 1.69 | 0.56 | 3.0× |
| `pl.col("price").null_count()` | 3,832 | 277 | 93% | 1.56 | 0.54 | 2.9× |
| `pl.col("price").has_nulls()` | 3,787 | 277 | 93% | 1.60 | 0.56 | 2.9× |
| `pl.col("price").n_unique()` | 3,780 | 281 | 93% | 1.97 | 0.70 | 2.8× |
| `pl.col("price").approx_n_unique()` | 5,414 | 319 | 94% | 57.33 | 55.27 | 1.0× |
| `pl.col("price").first()` | 3,790 | 318 | 92% | 1.61 | 0.58 | 2.8× |
| `pl.col("price").last()` | 3,780 | 300 | 92% | 1.55 | 0.61 | 2.5× |
| `pl.col("price").arg_min()` | 3,834 | 287 | 93% | 1.56 | 0.59 | 2.6× |
| `pl.col("price").arg_max()` | 3,852 | 278 | 93% | 1.56 | 0.58 | 2.7× |
| `pl.col("price").min_by("id")` | 3,840 | 376 | 90% | 1.74 | 0.75 | 2.3× |
| `pl.col("price").max_by("id")` | 3,836 | 377 | 90% | 1.75 | 0.76 | 2.3× |
| `pl.col("price").sort_by("ts").last()` | 3,792 | 381 | 90% | 1.76 | 0.79 | 2.2× |
| `pl.col("price").top_k(3)` | 3,821 | 363 | 91% | 8.82 | 2.74 | 3.2× |
| `pl.col("price").bottom_k(3)` | 3,825 | 370 | 90% | 8.60 | 2.80 | 3.1× |
| `pl.col("price").head(3)` | 3,818 | 374 | 90% | 2.30 | 0.77 | 3.0× |
| `pl.col("price").tail(3)` | 3,801 | 375 | 90% | 2.67 | 1.02 | 2.6× |
| `pl.col("price").implode()` | 3,843 | 347 | 91% | 2.02 | 0.71 | 2.8× |
| `pl.col("price").sort()` | 3,878 | 368 | 91% | 2.88 | 1.65 | 1.7× |
| `pl.col("price").cum_sum()` | 5,793 | 427 | 93% | 4.38 | 1.80 | 2.4× |
| `pl.col("price").rank()` | 5,737 | 347 | 94% | 6.07 | 3.41 | 1.8× |
| `pl.col("price").filter(pl.col("qty") > 50).sum()` | 3,846 | 323 | 92% | 1.77 | 0.82 | 2.2× |
| `(pl.col("price") * pl.col("qty")).sum()` | 4,000 | 319 | 92% | 1.80 | 0.74 | 2.4× |
| `(pl.col("qty") > 98).any()` | 3,779 | 263 | 93% | 1.65 | 0.47 | 3.5× |
| `(pl.col("qty") > 1).all()` | 3,787 | 270 | 93% | 1.59 | 0.49 | 3.3× |
| `pl.col("qty").mode().min()` | 5,459 | 271 | 95% | 5.80 | 2.11 | 2.7× |
| `pl.col("qty").entropy()` | 5,361 | 359 | 93% | 4.51 | 2.34 | 1.9× |
| `pl.col("qty").bitwise_and()` | 3,823 | 260 | 93% | 2.24 | 0.78 | 2.9× |
| `pl.col("qty").bitwise_or()` | 3,822 | 263 | 93% | 2.21 | 0.81 | 2.7× |
| `pl.col("qty").bitwise_xor()` | 3,777 | 258 | 93% | 2.31 | 0.82 | 2.8× |
| `pl.corr("price", "qty")` | 3,997 | 320 | 92% | 6.67 | 1.99 | 3.3× |
| `pl.cov("price", "qty")` | 3,996 | 339 | 92% | 6.60 | 1.96 | 3.4× |
| `pl.col("category").n_unique()` | 3,785 | 354 | 91% | 1.73 | 0.71 | 2.4× |
| `pl.col("category").max()` | 3,844 | 354 | 91% | 1.71 | 0.73 | 2.3× |
| `pl.col("category").first()` | 3,870 | 373 | 90% | 1.52 | 0.63 | 2.4× |
| `pl.len()` | 3,777 | 238 | 94% | 1.61 | 0.40 | 4.0× |

</details>

<details>
<summary><b>Window functions, <code>df.select(…)</code></b> (17)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").sum().over("key_low")` | 2,152 | 250 | 88% | 0.75 | 0.22 | 3.4× |
| `pl.col("price").mean().over("key_low")` | 2,155 | 242 | 89% | 0.74 | 0.23 | 3.2× |
| `pl.col("price").median().over("key_low")` | 2,155 | 609 | **72%** | 0.73 | 0.42 | 1.7× |
| `pl.col("price").max().over("key_low")` | 2,158 | 185 | 91% | 0.73 | 0.22 | 3.3× |
| `pl.col("price").max().over("key_high")` | 2,664 | 555 | **79%** | 1.38 | 0.77 | 1.8× |
| `pl.col("price").max().over("user")` | 3,142 | 663 | **79%** | 1.89 | 1.80 | 1.0× |
| `pl.col("price").max().over("key_low", "category")` | 3,214 | 454 | 86% | 1.10 | 0.83 | 1.3× |
| `pl.col("price").first().over("key_low", order_by="id")` | 2,244 | 447 | 80% | 0.79 | 1.13 | **0.7×** |
| `pl.col("price").rank().over("key_low")` | 2,597 | 423 | 84% | 1.65 | 1.32 | 1.2× |
| `pl.col("price").cum_sum().over("key_low")` | 2,642 | 422 | 84% | 1.23 | 0.92 | 1.3× |
| `pl.col("price").shift(1).over("key_low")` | 2,530 | 423 | 83% | 1.25 | 0.82 | 1.5× |
| `pl.col("price").diff().over("key_high")` | 2,702 | 424 | 84% | 9.28 | 4.31 | 2.2× |
| `pl.col("price").rolling_mean(10).over("key_low")` | 2,630 | 426 | 84% | 1.34 | 0.97 | 1.4× |
| `pl.col("price").n_unique().over("key_low")` | 2,157 | 599 | **72%** | 1.09 | 0.47 | 2.3× |
| `pl.col("price").fill_null(strategy="forward").over("key_low")` | 2,587 | 420 | 84% | 1.11 | 0.75 | 1.5× |
| `pl.col("price") / pl.col("price").sum().over("key_low")` | 2,285 | 311 | 86% | 0.78 | 0.25 | 3.2× |
| `pl.len().over("key_low")` | 2,080 | 114 | 95% | 0.60 | 0.14 | 4.2× |

</details>

<details>
<summary><b>Expressions: arithmetic, <code>df.select(…)</code></b> (47)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price") + pl.col("qty")` | 2,031 | 85 | 96% | 0.51 | 0.13 | 4.0× |
| `pl.col("price") - pl.col("qty")` | 2,029 | 83 | 96% | 0.51 | 0.12 | 4.1× |
| `pl.col("price") * pl.col("qty")` | 2,030 | 84 | 96% | 0.51 | 0.12 | 4.2× |
| `pl.col("price") / pl.col("qty")` | 2,037 | 86 | 96% | 0.52 | 0.13 | 3.9× |
| `pl.col("price") // pl.col("qty")` | 2,042 | 85 | 96% | 0.53 | 0.13 | 4.2× |
| `pl.col("price").truncdiv(pl.col("qty"))` | 2,040 | 84 | 96% | 0.52 | 0.13 | 3.9× |
| `pl.col("id") % pl.col("qty")` | 2,040 | 82 | 96% | 0.54 | 0.14 | 3.9× |
| `pl.col("price") ** 2` | 2,034 | 246 | 88% | 0.52 | 0.18 | 2.9× |
| `-pl.col("price")` | 2,031 | 131 | 94% | 0.51 | 0.17 | 2.9× |
| `pl.col("price").abs()` | 2,030 | 73 | 96% | 0.51 | 0.11 | 4.7× |
| `pl.col("price").sign()` | 2,027 | 94 | 95% | 0.51 | 0.17 | 3.0× |
| `pl.col("price").sqrt()` | 2,027 | 233 | 89% | 0.50 | 0.17 | 2.9× |
| `pl.col("price").cbrt()` | 2,026 | 223 | 89% | 0.57 | 0.22 | 2.6× |
| `pl.col("qty").exp()` | 2,032 | 230 | 89% | 0.54 | 0.15 | 3.7× |
| `pl.col("price").log()` | 2,033 | 241 | 88% | 0.54 | 0.20 | 2.7× |
| `pl.col("price").log10()` | 2,031 | 238 | 88% | 0.53 | 0.22 | 2.4× |
| `pl.col("price").log1p()` | 2,028 | 225 | 89% | 0.55 | 0.22 | 2.5× |
| `pl.col("qty").x_log_y(pl.col("price"))` | 2,032 | 286 | 86% | 0.54 | 0.22 | 2.4× |
| `pl.col("price").round(1)` | 2,028 | 76 | 96% | 0.52 | 0.13 | 4.1× |
| `pl.col("price").round_sig_figs(2)` | 2,027 | 129 | 94% | 0.62 | 0.28 | 2.2× |
| `pl.col("price").floor()` | 2,031 | 76 | 96% | 0.51 | 0.12 | 4.2× |
| `pl.col("price").ceil()` | 2,028 | 75 | 96% | 0.51 | 0.12 | 4.2× |
| `pl.col("price").truncate(1)` | 2,031 | 126 | 94% | 0.53 | 0.18 | 3.0× |
| `pl.col("price").clip(1, 50)` | 2,033 | 121 | 94% | 0.53 | 0.19 | 2.8× |
| `pl.col("price").sin()` | 2,030 | 239 | 88% | 0.59 | 0.27 | 2.2× |
| `pl.col("price").cos()` | 2,027 | 241 | 88% | 0.59 | 0.26 | 2.2× |
| `pl.col("price").tan()` | 2,029 | 245 | 88% | 0.62 | 0.27 | 2.3× |
| `pl.col("price").cot()` | 2,026 | 243 | 88% | 0.62 | 0.28 | 2.2× |
| `(pl.col("qty") / 100).arcsin()` | 2,036 | 216 | 89% | 0.57 | 0.19 | 3.1× |
| `(pl.col("qty") / 100).arccos()` | 2,042 | 216 | 89% | 0.58 | 0.19 | 3.0× |
| `pl.col("price").arctan()` | 2,032 | 220 | 89% | 0.54 | 0.21 | 2.5× |
| `(pl.col("qty") / 100).sinh()` | 2,042 | 217 | 89% | 0.56 | 0.18 | 3.1× |
| `(pl.col("qty") / 100).cosh()` | 2,041 | 213 | 90% | 0.56 | 0.17 | 3.3× |
| `pl.col("price").tanh()` | 2,029 | 217 | 89% | 0.56 | 0.21 | 2.6× |
| `pl.col("price").arcsinh()` | 2,026 | 228 | 89% | 0.55 | 0.21 | 2.6× |
| `pl.col("qty").arccosh()` | 2,037 | 235 | 88% | 0.54 | 0.15 | 3.5× |
| `(pl.col("qty") / 100).arctanh()` | 2,037 | 215 | 89% | 0.58 | 0.20 | 2.9× |
| `pl.col("price").degrees()` | 2,034 | 233 | 89% | 0.53 | 0.18 | 2.9× |
| `pl.col("price").radians()` | 2,030 | 230 | 89% | 0.51 | 0.19 | 2.7× |
| `(pl.col("qty") / 100).erf()` | 2,043 | 218 | 89% | 0.53 | 0.14 | 3.7× |
| `(pl.col("qty") / 100).erfc()` | 2,041 | 216 | 89% | 0.55 | 0.16 | 3.5× |
| `pl.col("id").bitwise_count_ones()` | 1,950 | 80 | 96% | 0.48 | 0.15 | 3.3× |
| `pl.col("id").bitwise_count_zeros()` | 1,951 | 81 | 96% | 0.49 | 0.15 | 3.3× |
| `pl.col("id").bitwise_leading_ones()` | 1,949 | 67 | 97% | 0.50 | 0.12 | 4.1× |
| `pl.col("id").bitwise_leading_zeros()` | 1,954 | 64 | 97% | 0.50 | 0.14 | 3.7× |
| `pl.col("id").bitwise_trailing_ones()` | 1,951 | 83 | 96% | 0.49 | 0.14 | 3.4× |
| `pl.col("id").bitwise_trailing_zeros()` | 1,955 | 80 | 96% | 0.49 | 0.15 | 3.3× |

</details>

<details>
<summary><b>Expressions: comparisons and conditions, <code>df.select(…)</code></b> (27)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("qty") == 50` | 1,880 | 38 | 98% | 0.48 | 0.05 | 10.0× |
| `pl.col("qty") != 50` | 1,875 | 37 | 98% | 0.47 | 0.05 | 9.6× |
| `pl.col("price") < 50` | 1,913 | 45 | 98% | 0.48 | 0.10 | 5.0× |
| `pl.col("price") <= 50` | 1,875 | 43 | 98% | 0.48 | 0.10 | 4.6× |
| `pl.col("price") > 50` | 1,874 | 44 | 98% | 0.47 | 0.10 | 4.6× |
| `pl.col("price") >= 50` | 1,876 | 43 | 98% | 0.47 | 0.10 | 4.9× |
| `pl.col("price").eq_missing(pl.col("qty"))` | 1,884 | 52 | 97% | 0.48 | 0.09 | 5.1× |
| `pl.col("price").ne_missing(pl.col("qty"))` | 1,883 | 56 | 97% | 0.48 | 0.10 | 4.7× |
| `(pl.col("price") > 50) & (pl.col("qty") > 50)` | 1,878 | 53 | 97% | 0.49 | 0.10 | 4.8× |
| `(pl.col("price") > 50) \| (pl.col("qty") > 50)` | 1,881 | 54 | 97% | 0.48 | 0.11 | 4.2× |
| `(pl.col("price") > 50) ^ (pl.col("qty") > 50)` | 1,872 | 54 | 97% | 0.46 | 0.11 | 4.3× |
| `~(pl.col("price") > 50)` | 1,961 | 47 | 98% | 0.48 | 0.10 | 5.0× |
| `pl.col("price").is_between(10, 50)` | 1,881 | 45 | 98% | 0.48 | 0.10 | 5.0× |
| `pl.col("price").is_close(pl.col("qty"), abs_tol=0.5)` | 1,877 | 71 | 96% | 0.50 | 0.15 | 3.3× |
| `pl.col("key_low").is_in([1, 2, 3])` | 1,877 | 37 | 98% | 0.48 | 0.06 | 8.3× |
| `pl.col("category").is_in(["category_1", "category_2"])` | 1,877 | 40 | 98% | 0.49 | 0.07 | 7.3× |
| `pl.col("price").is_null()` | 1,878 | 45 | 98% | 0.47 | 0.10 | 4.9× |
| `pl.col("price").is_not_null()` | 1,873 | 42 | 98% | 0.47 | 0.09 | 5.1× |
| `pl.col("price").is_nan()` | 1,872 | 43 | 98% | 0.47 | 0.09 | 5.3× |
| `pl.col("price").is_not_nan()` | 1,874 | 43 | 98% | 0.48 | 0.11 | 4.4× |
| `pl.col("price").is_finite()` | 1,876 | 45 | 98% | 0.49 | 0.11 | 4.4× |
| `pl.col("price").is_infinite()` | 1,876 | 44 | 98% | 0.49 | 0.11 | 4.4× |
| `pl.col("user").is_duplicated()` | 2,112 | 455 | **78%** | 3.83 | 1.56 | 2.5× |
| `pl.col("user").is_unique()` | 2,113 | 460 | **78%** | 3.83 | 1.52 | 2.5× |
| `pl.col("user").is_first_distinct()` | 2,015 | 471 | **77%** | 3.47 | 1.50 | 2.3× |
| `pl.col("user").is_last_distinct()` | 2,319 | 465 | **80%** | 3.57 | 1.59 | 2.2× |
| `pl.when(pl.col("price") > 50).then("price").otherwise("qty")` | 2,048 | 86 | 96% | 0.54 | 0.13 | 4.1× |

</details>

<details>
<summary><b>Expressions: statistics of a column, <code>df.select(…)</code></b> (48)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").sum()` | 1,870 | 33 | 98% | 0.47 | 0.09 | 5.1× |
| `pl.col("price").mean()` | 1,872 | 33 | 98% | 0.47 | 0.10 | 4.8× |
| `pl.col("price").median()` | 1,895 | 198 | 90% | 0.49 | 0.12 | 4.0× |
| `pl.col("price").min()` | 1,872 | 31 | 98% | 0.47 | 0.09 | 5.3× |
| `pl.col("user").min()` | 1,872 | 85 | 95% | 0.50 | 0.16 | 3.2× |
| `pl.col("price").max()` | 1,869 | 31 | 98% | 0.48 | 0.09 | 5.4× |
| `pl.col("user").max()` | 1,869 | 81 | 96% | 0.49 | 0.16 | 3.0× |
| `pl.col("price").std()` | 1,871 | 38 | 98% | 0.51 | 0.10 | 5.2× |
| `pl.col("price").var()` | 1,870 | 38 | 98% | 0.49 | 0.10 | 5.2× |
| `pl.col("price").quantile(0.9)` | 1,896 | 196 | 90% | 0.49 | 0.12 | 4.1× |
| `pl.col("price").approx_quantile(0.9)` | 2,169 | 480 | **78%** | 0.67 | 0.34 | 2.0× |
| `pl.col("price").skew()` | 1,869 | 36 | 98% | 0.54 | 0.10 | 5.4× |
| `pl.col("price").kurtosis()` | 1,870 | 42 | 98% | 0.54 | 0.10 | 5.3× |
| `pl.col("price").product()` | 1,872 | 176 | 91% | 0.50 | 0.15 | 3.4× |
| `pl.col("qty").entropy()` | 2,181 | 42 | 98% | 0.64 | 0.09 | 7.3× |
| `pl.col("price").count()` | 1,872 | 34 | 98% | 0.45 | 0.09 | 5.1× |
| `pl.col("price").len()` | 1,871 | 10 | 99% | 0.46 | 0.01 | 67.8× |
| `pl.col("price").null_count()` | 1,872 | 32 | 98% | 0.46 | 0.08 | 5.6× |
| `pl.col("price").has_nulls()` | 1,873 | 30 | 98% | 0.46 | 0.07 | 6.2× |
| `pl.col("price").is_empty()` | 1,872 | 38 | 98% | 0.46 | 0.08 | 6.0× |
| `pl.col("ts").is_sorted()` | 1,869 | 43 | 98% | 0.48 | 0.10 | 5.0× |
| `pl.col("price").n_unique()` | 2,019 | 64 | 97% | 0.71 | 0.15 | 4.8× |
| `pl.col("key_high").n_unique()` | 2,014 | 339 | 83% | 0.69 | 0.34 | 2.0× |
| `pl.col("user").n_unique()` | 2,016 | 497 | **75%** | 3.39 | 1.42 | 2.4× |
| `pl.col("user").approx_n_unique()` | 1,866 | 730 | **61%** | 0.69 | 0.44 | 1.6× |
| `pl.col("price").nan_min()` | 1,872 | 35 | 98% | 0.48 | 0.10 | 4.9× |
| `pl.col("price").nan_max()` | 1,869 | 33 | 98% | 0.48 | 0.10 | 5.0× |
| `pl.col("id").min_by("price")` | 1,876 | 41 | 98% | 0.47 | 0.13 | 3.6× |
| `pl.col("id").max_by("price")` | 1,868 | 43 | 98% | 0.46 | 0.14 | 3.4× |
| `pl.col("price").arg_min()` | 1,871 | 38 | 98% | 0.47 | 0.09 | 5.1× |
| `pl.col("price").arg_max()` | 1,872 | 38 | 98% | 0.46 | 0.09 | 5.5× |
| `pl.col("price").first()` | 1,871 | 13 | 99% | 0.46 | 0.01 | 37.5× |
| `pl.col("price").last()` | 1,874 | 13 | 99% | 0.45 | 0.01 | 54.4× |
| `pl.col("price").max().item()` | 1,872 | 33 | 98% | 0.46 | 0.08 | 5.4× |
| `pl.col("key_low").mode()` | 2,000 | 38 | 98% | 0.55 | 0.07 | 7.9× |
| `(pl.col("qty") > 98).any()` | 1,875 | 25 | 99% | 0.46 | 0.04 | 12.3× |
| `(pl.col("qty") > 0).all()` | 1,880 | 23 | 99% | 0.46 | 0.03 | 14.7× |
| `pl.col("qty").bitwise_and()` | 1,874 | 24 | 99% | 0.46 | 0.03 | 13.6× |
| `pl.col("qty").bitwise_or()` | 1,873 | 22 | 99% | 0.46 | 0.03 | 14.5× |
| `pl.col("qty").bitwise_xor()` | 1,869 | 24 | 99% | 0.46 | 0.04 | 10.7× |
| `pl.col("price").dot(pl.col("qty"))` | 2,033 | 44 | 98% | 0.53 | 0.09 | 5.6× |
| `pl.col("id").index_of(1000)` | 1,873 | 40 | 98% | 0.46 | 0.10 | 4.7× |
| `pl.col("id").search_sorted(1000)` | 1,873 | 178 | 90% | 0.46 | 0.10 | 4.4× |
| `pl.col("price").hist(bin_count=20)` | 1,873 | 179 | 90% | 0.61 | 0.25 | 2.4× |
| `pl.col("price").implode()` | 2,179 | 442 | **80%** | 0.55 | 0.94 | **0.6×** |
| `pl.corr("price", "qty")` | 2,027 | 40 | 98% | 0.59 | 0.11 | 5.4× |
| `pl.corr("price", "qty", method="spearman")` | 3,424 | 1,656 | **52%** | 2.94 | 2.74 | 1.1× |
| `pl.cov("price", "qty")` | 2,030 | 48 | 98% | 0.59 | 0.12 | 5.1× |

</details>

<details>
<summary><b>Expressions: order and selection, <code>df.select(…)</code></b> (38)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").sort()` | 2,023 | 350 | 83% | 0.67 | 0.57 | 1.2× |
| `pl.col("user").sort()` | 2,473 | 607 | **75%** | 3.67 | 1.35 | 2.7× |
| `pl.col("price").sort_by("key_high", "id")` | 3,578 | 2,015 | **44%** | 2.76 | 2.64 | 1.0× |
| `pl.col("price").arg_sort()` | 2,471 | 833 | **66%** | 1.34 | 1.09 | 1.2× |
| `pl.col("price").rank()` | 2,419 | 762 | **69%** | 2.72 | 2.51 | 1.1× |
| `pl.col("price").rank("dense")` | 2,415 | 761 | **68%** | 2.70 | 2.40 | 1.1× |
| `pl.col("price").top_k(100)` | 2,168 | 38 | 98% | 0.68 | 0.12 | 5.9× |
| `pl.col("price").bottom_k(100)` | 2,169 | 42 | 98% | 0.64 | 0.13 | 4.9× |
| `pl.col("id").top_k_by(["price", "id"], 100)` | 3,122 | 1,293 | **59%** | 1.25 | 0.91 | 1.4× |
| `pl.col("id").bottom_k_by(["price", "id"], 100)` | 3,117 | 1,292 | **59%** | 1.18 | 0.96 | 1.2× |
| `pl.col("key_high").unique()` | 2,055 | 374 | 82% | 0.76 | 0.40 | 1.9× |
| `pl.col("user").unique()` | 2,093 | 487 | **77%** | 3.87 | 1.96 | 2.0× |
| `pl.col("user").unique(maintain_order=True)` | 2,032 | 676 | **67%** | 3.74 | 4.10 | 0.9× |
| `pl.col("key_high").arg_unique()` | 2,023 | 631 | **69%** | 1.15 | 0.59 | 2.0× |
| `pl.col("key_high").unique_counts()` | 2,212 | 825 | **63%** | 2.85 | 0.70 | 4.1× |
| `pl.col("category").value_counts()` | 2,418 | 42 | 98% | 0.91 | 0.09 | 10.0× |
| `pl.col("key_high").value_counts()` | 2,355 | 405 | 83% | 2.32 | 0.52 | 4.5× |
| `pl.col("price").filter(pl.col("qty") > 50)` | 1,955 | 145 | 93% | 0.53 | 0.15 | 3.4× |
| `(pl.col("price") > 50).arg_true()` | 1,888 | 48 | 97% | 0.57 | 0.11 | 5.4× |
| `pl.col("price").head(1000)` | 1,875 | 14 | 99% | 0.46 | 0.01 | 70.1× |
| `pl.col("price").tail(1000)` | 1,875 | 13 | 99% | 0.47 | 0.01 | 55.4× |
| `pl.col("price").limit(1000)` | 1,873 | 14 | 99% | 0.47 | 0.01 | 61.5× |
| `pl.col("price").slice(1000, 1_000_000)` | 1,872 | 31 | 98% | 0.48 | 0.03 | 16.3× |
| `pl.col("price").get(1000)` | 1,869 | 334 | 82% | 0.47 | 0.15 | 3.3× |
| `pl.col("price").gather(pl.col("key_high"))` | 2,039 | 521 | **74%** | 1.88 | 0.43 | 4.4× |
| `pl.col("price").gather_every(3)` | 1,952 | 88 | 96% | 0.63 | 0.09 | 6.7× |
| `pl.col("price").reverse()` | 2,019 | 225 | 89% | 0.71 | 0.27 | 2.6× |
| `pl.col("price").sample(fraction=0.1, seed=1)` | 1,962 | 269 | 86% | 0.67 | 0.29 | 2.3× |
| `pl.col("price").shuffle(seed=1)` | 2,040 | 407 | 80% | 2.23 | 1.91 | 1.2× |
| `pl.col("price").append(pl.col("qty").cast(pl.Float64))` | 2,029 | 380 | 81% | 0.56 | 0.26 | 2.2× |
| `pl.col("price").extend_constant(0.0, 1000)` | 1,874 | 158 | 92% | 0.54 | 0.19 | 2.8× |
| `pl.col("qty").repeat_by(3)` | 2,324 | 195 | 92% | 0.72 | 0.78 | 0.9× |
| `pl.col("id").reshape((-1, 4))` | 2,029 | 330 | 84% | 0.60 | 0.33 | 1.8× |
| `pl.col("qty").rle()` | 2,090 | 155 | 93% | 0.86 | 0.27 | 3.1× |
| `pl.col("qty").rle_id()` | 1,956 | 70 | 96% | 0.57 | 0.14 | 4.2× |
| `pl.col("price").peak_max()` | 2,040 | 52 | 97% | 0.60 | 0.16 | 3.9× |
| `pl.col("price").peak_min()` | 2,047 | 60 | 97% | 0.61 | 0.15 | 4.0× |
| `pl.col("qty").implode().explode()` | 1,949 | 189 | 90% | 0.51 | 0.11 | 4.5× |

</details>

<details>
<summary><b>Expressions: running and moving values, <code>df.select(…)</code></b> (39)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").cum_sum()` | 2,020 | 204 | 90% | 0.68 | 0.21 | 3.3× |
| `pl.col("price").cum_min()` | 2,029 | 103 | 95% | 0.67 | 0.26 | 2.6× |
| `pl.col("price").cum_max()` | 2,026 | 104 | 95% | 0.70 | 0.25 | 2.8× |
| `pl.col("price").cum_count()` | 1,953 | 92 | 95% | 0.53 | 0.17 | 3.1× |
| `pl.col("price").cum_prod()` | 2,026 | 107 | 95% | 0.63 | 0.21 | 3.1× |
| `pl.col("qty").head(10_000).cumulative_eval(pl.element().max())` | 1,871 | 15 | 99% | 0.49 | 0.01 | 35.0× |
| `pl.col("price").diff()` | 2,184 | 274 | 87% | 0.62 | 0.21 | 3.0× |
| `pl.col("price").pct_change()` | 2,333 | 492 | **79%** | 0.66 | 0.37 | 1.8× |
| `pl.col("price").shift(1)` | 1,875 | 135 | 93% | 0.51 | 0.19 | 2.7× |
| `pl.col("price").max().rolling("ts", period="1m")` | 2,503 | 190 | 92% | 1.35 | 0.69 | 2.0× |
| `pl.col("price").rolling_sum(10, min_samples=1)` | 2,179 | 236 | 89% | 0.73 | 0.20 | 3.6× |
| `pl.col("price").rolling_mean(10, min_samples=1)` | 2,180 | 241 | 89% | 0.70 | 0.20 | 3.4× |
| `pl.col("price").rolling_median(10, min_samples=1)` | 2,112 | 248 | 88% | 3.74 | 1.02 | 3.7× |
| `pl.col("price").rolling_min(10, min_samples=1)` | 2,181 | 133 | 94% | 0.62 | 0.18 | 3.4× |
| `pl.col("price").rolling_max(10, min_samples=1)` | 2,178 | 146 | 93% | 0.67 | 0.20 | 3.4× |
| `pl.col("price").rolling_std(10, min_samples=1)` | 2,173 | 242 | 89% | 0.80 | 0.25 | 3.3× |
| `pl.col("price").rolling_var(10, min_samples=1)` | 2,176 | 243 | 89% | 0.79 | 0.25 | 3.2× |
| `pl.col("price").rolling_quantile(0.9, window_size=10, min_samples=1)` | 2,112 | 149 | 93% | 3.44 | 0.95 | 3.6× |
| `pl.col("price").rolling_skew(10, min_samples=1)` | 2,142 | 265 | 88% | 1.21 | 0.37 | 3.3× |
| `pl.col("price").rolling_kurtosis(10, min_samples=1)` | 2,162 | 252 | 88% | 0.97 | 0.28 | 3.5× |
| `pl.col("price").rolling_rank(10, min_samples=1)` | 2,112 | 130 | 94% | 3.98 | 1.08 | 3.7× |
| `pl.col("price").head(1_000_000).rolling_map(lambda s: s.max(), 10)` | 1,880 | 33 | 98% | 3.03 | 22.48 | **0.1×** |
| `pl.col("price").rolling_sum_by("ts", "1m")` | 2,304 | 792 | **66%** | 1.19 | 0.95 | 1.3× |
| `pl.col("price").rolling_mean_by("ts", "1m")` | 2,292 | 792 | **65%** | 1.18 | 0.94 | 1.3× |
| `pl.col("price").rolling_median_by("ts", "1m")` | 2,263 | 785 | **65%** | 5.98 | 5.86 | 1.0× |
| `pl.col("price").rolling_min_by("ts", "1m")` | 2,276 | 788 | **65%** | 1.39 | 1.11 | 1.3× |
| `pl.col("price").rolling_max_by("ts", "1m")` | 2,276 | 788 | **65%** | 1.42 | 1.14 | 1.2× |
| `pl.col("price").rolling_std_by("ts", "1m")` | 2,285 | 792 | **65%** | 1.29 | 1.09 | 1.2× |
| `pl.col("price").rolling_var_by("ts", "1m")` | 2,287 | 789 | **65%** | 1.27 | 1.07 | 1.2× |
| `pl.col("price").rolling_quantile_by("ts", "1m", quantile=0.9)` | 2,262 | 786 | **65%** | 5.50 | 5.47 | 1.0× |
| `pl.col("price").rolling_rank_by("ts", "1m")` | 2,268 | 788 | **65%** | 6.16 | 6.07 | 1.0× |
| `pl.col("price").ewm_mean(span=10)` | 2,026 | 243 | 88% | 0.65 | 0.21 | 3.1× |
| `pl.col("price").ewm_std(span=10)` | 2,023 | 241 | 88% | 0.69 | 0.27 | 2.6× |
| `pl.col("price").ewm_var(span=10)` | 2,026 | 237 | 88% | 0.68 | 0.25 | 2.8× |
| `pl.col("price").ewm_sum(span=10)` | 2,025 | 249 | 88% | 0.64 | 0.19 | 3.3× |
| `pl.col("price").ewm_mean_by("ts", half_life="1m")` | 2,020 | 501 | **75%** | 0.79 | 0.55 | 1.4× |
| `pl.col("price").ewm_sum_by("ts", half_life="1m")` | 2,019 | 498 | **75%** | 0.78 | 0.56 | 1.4× |
| `pl.rolling_corr("price", "qty", window_size=10)` | 2,472 | 292 | 88% | 0.91 | 0.31 | 2.9× |
| `pl.rolling_cov("price", "qty", window_size=10)` | 2,477 | 285 | 88% | 0.89 | 0.28 | 3.1× |

</details>

<details>
<summary><b>Expressions: missing values, conversions and own functions, <code>df.select(…)</code></b> (24)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").fill_null(0)` | 2,030 | 74 | 96% | 0.52 | 0.12 | 4.3× |
| `pl.col("price").fill_null(pl.col("price").mean())` | 2,031 | 75 | 96% | 0.57 | 0.20 | 2.8× |
| `pl.col("price").fill_nan(0)` | 1,879 | 70 | 96% | 0.51 | 0.12 | 4.4× |
| `pl.col("price").forward_fill()` | 2,026 | 137 | 93% | 0.59 | 0.19 | 3.1× |
| `pl.col("price").backward_fill()` | 2,026 | 139 | 93% | 0.59 | 0.18 | 3.2× |
| `pl.col("price").interpolate()` | 2,026 | 232 | 89% | 0.59 | 0.19 | 3.2× |
| `pl.col("price").interpolate_by("ts")` | 2,171 | 648 | **70%** | 0.68 | 0.43 | 1.6× |
| `pl.col("price").drop_nulls()` | 2,022 | 160 | 92% | 0.52 | 0.16 | 3.2× |
| `pl.col("price").drop_nans()` | 1,889 | 167 | 91% | 0.50 | 0.18 | 2.7× |
| `pl.col("price").cast(pl.Float32)` | 1,951 | 60 | 97% | 0.49 | 0.12 | 4.2× |
| `pl.col("id").cast(pl.String)` | 2,145 | 99 | 95% | 1.12 | 0.18 | 6.4× |
| `pl.col("category").cast(pl.Categorical)` | 1,952 | 79 | 96% | 0.64 | 0.21 | 3.0× |
| `pl.col("ts").to_physical()` | 1,873 | 151 | 92% | 0.51 | 0.18 | 2.8× |
| `pl.col("id").reinterpret(signed=False)` | 1,874 | 75 | 96% | 0.53 | 0.15 | 3.6× |
| `pl.col("key_low").replace({1: 1000, 2: 2000})` | 1,966 | 93 | 95% | 0.55 | 0.13 | 4.4× |
| `pl.col("key_low").replace_strict({1: 10, 2: 20}, default=0)` | 2,049 | 94 | 95% | 0.54 | 0.15 | 3.5× |
| `pl.col("price").cut([10, 20, 50])` | 1,897 | 74 | 96% | 0.56 | 0.21 | 2.6× |
| `pl.col("price").qcut([0.25, 0.5, 0.75])` | 2,080 | 312 | 85% | 0.96 | 0.69 | 1.4× |
| `pl.col("price").bin_intervals([10, 20, 50], labels=False)` | 1,956 | 82 | 96% | 0.50 | 0.17 | 2.9× |
| `pl.col("price").bin_quantiles(4, labels=False)` | 2,117 | 311 | 85% | 0.60 | 0.29 | 2.0× |
| `pl.col("price").bin_ranks(4, labels=False)` | 2,114 | 312 | 85% | 0.57 | 0.28 | 2.1× |
| `pl.col("user").hash()` | 2,028 | 288 | 86% | 0.54 | 0.26 | 2.1× |
| `pl.col("price").map_batches(lambda s: s * 2, return_dtype=pl.Float64)` | 2,028 | 333 | 84% | 0.52 | 0.21 | 2.5× |
| `pl.col("qty").map_elements(lambda n: n * 2 + 1, return_dtype=pl.Int64)` | 1,989 | 277 | 86% | 1.69 | 1.36 | 1.2× |

</details>

<details>
<summary><b>Text: <code>.str</code>, <code>text.select(…)</code></b> (49)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("words").str.contains("ab.c")` | 2,180 | 126 | 94% | 0.80 | 0.24 | 3.3× |
| `pl.col("words").str.contains("lemon", literal=True)` | 2,185 | 105 | 95% | 0.79 | 0.23 | 3.5× |
| `pl.col("words").str.contains_any(["lemon", "olive"])` | 2,183 | 126 | 94% | 0.81 | 0.26 | 3.1× |
| `pl.col("words").str.starts_with("lemon")` | 2,184 | 118 | 95% | 0.70 | 0.16 | 4.4× |
| `pl.col("words").str.ends_with("lemon")` | 2,184 | 111 | 95% | 0.69 | 0.16 | 4.2× |
| `pl.col("words").str.find("lemon")` | 2,223 | 123 | 94% | 0.76 | 0.26 | 3.0× |
| `pl.col("words").str.find_many(["lemon", "olive"])` | 2,270 | 178 | 92% | 0.83 | 0.34 | 2.4× |
| `pl.col("words").str.count_matches("[aeiou]")` | 2,204 | 123 | 94% | 1.36 | 0.84 | 1.6× |
| `pl.col("words").str.extract("([a-z]+)$")` | 2,337 | 234 | 90% | 0.89 | 0.43 | 2.1× |
| `pl.col("words").str.extract_all("[a-z]+")` | 3,005 | 496 | 83% | 1.68 | 1.41 | 1.2× |
| `pl.col("words").str.extract_groups("([a-z]+) ([a-z]+)")` | 2,484 | 297 | 88% | 1.11 | 0.76 | 1.5× |
| `pl.col("words").str.extract_many(["lemon", "olive"])` | 2,290 | 174 | 92% | 0.87 | 0.35 | 2.5× |
| `pl.col("words").str.replace("lemon", "lime")` | 2,537 | 193 | 92% | 0.94 | 0.35 | 2.7× |
| `pl.col("words").str.replace_all("[aeiou]", "_")` | 2,510 | 270 | 89% | 1.80 | 1.39 | 1.3× |
| `pl.col("words").str.replace_many({"lemon": "lime", "olive": "oil"})` | 2,534 | 342 | 86% | 0.92 | 0.76 | 1.2× |
| `pl.col("words").str.split(" ")` | 3,030 | 483 | 84% | 1.23 | 1.01 | 1.2× |
| `pl.col("words").str.split_exact(" ", 2)` | 2,665 | 345 | 87% | 1.13 | 0.72 | 1.6× |
| `pl.col("words").str.splitn(" ", 2)` | 2,670 | 398 | 85% | 1.03 | 0.82 | 1.2× |
| `pl.col("code").str.join(",")` | 2,879 | 521 | 82% | 1.02 | 0.49 | 2.1× |
| `pl.col("words").str.head(5)` | 2,338 | 224 | 90% | 0.74 | 0.22 | 3.4× |
| `pl.col("words").str.tail(5)` | 2,339 | 218 | 91% | 0.77 | 0.21 | 3.8× |
| `pl.col("words").str.slice(3, 10)` | 2,341 | 159 | 93% | 0.75 | 0.22 | 3.5× |
| `pl.col("words").str.len_bytes()` | 2,220 | 118 | 95% | 0.71 | 0.15 | 4.7× |
| `pl.col("words").str.len_chars()` | 2,221 | 128 | 94% | 0.72 | 0.14 | 5.0× |
| `pl.col("words").str.to_lowercase()` | 2,538 | 224 | 91% | 0.88 | 0.40 | 2.2× |
| `pl.col("words").str.to_uppercase()` | 2,536 | 172 | 93% | 0.86 | 0.36 | 2.4× |
| `pl.col("words").str.to_titlecase()` | 2,534 | 371 | 85% | 1.03 | 1.21 | **0.9×** |
| `pl.col("words").str.reverse()` | 2,509 | 389 | 84% | 1.84 | 1.77 | 1.0× |
| `pl.col("words").str.normalize()` | 2,510 | 367 | 85% | 1.75 | 1.79 | 1.0× |
| `pl.col("json").str.escape_regex()` | 2,583 | 363 | 86% | 0.97 | 0.76 | 1.3× |
| `pl.col("code").str.pad_start(20)` | 2,532 | 291 | 89% | 0.85 | 0.57 | 1.5× |
| `pl.col("code").str.pad_end(20)` | 2,532 | 268 | 89% | 0.85 | 0.57 | 1.5× |
| `pl.col("number").str.zfill(10)` | 2,336 | 164 | 93% | 0.84 | 0.36 | 2.4× |
| `pl.col("words").str.strip_chars("aeiou")` | 2,532 | 212 | 92% | 0.87 | 0.29 | 3.0× |
| `pl.col("words").str.strip_chars_start("aeiou")` | 2,531 | 244 | 90% | 0.82 | 0.28 | 3.0× |
| `pl.col("words").str.strip_chars_end("aeiou")` | 2,535 | 249 | 90% | 0.80 | 0.28 | 2.9× |
| `pl.col("words").str.strip_prefix("lemon ")` | 2,535 | 260 | 90% | 0.79 | 0.24 | 3.3× |
| `pl.col("words").str.strip_suffix(" lemon")` | 2,539 | 266 | 90% | 0.83 | 0.25 | 3.3× |
| `pl.col("words").str.encode("base64")` | 2,618 | 391 | 85% | 0.94 | 0.91 | 1.0× |
| `pl.col("hex").str.decode("hex")` | 2,326 | 210 | 91% | 1.18 | 0.46 | 2.6× |
| `pl.col("number").str.to_integer()` | 2,260 | 123 | 95% | 0.73 | 0.19 | 3.7× |
| `pl.col("amount").str.to_decimal(scale=2)` | 2,339 | 155 | 93% | 0.83 | 0.28 | 2.9× |
| `pl.col("day").str.to_date()` | 2,193 | 77 | 97% | 2.02 | 0.67 | 3.0× |
| `pl.col("stamp").str.to_datetime()` | 2,227 | 187 | 92% | 3.49 | 0.98 | 3.6× |
| `pl.col("clock").str.to_time()` | 2,232 | 155 | 93% | 2.09 | 0.52 | 4.0× |
| `pl.col("day").str.strptime(pl.Date, "%Y-%m-%d")` | 2,223 | 70 | 97% | 0.70 | 0.09 | 7.4× |
| `pl.col("json").str.json_decode(pl.Struct({"a": pl.Int64, "b": pl.String}))` | 2,628 | 373 | 86% | 1.40 | 1.22 | 1.2× |
| `pl.col("json").str.json_path_match("$.b")` | 2,312 | 263 | 89% | 1.93 | 1.61 | 1.2× |
| `pl.col("point").str.from_code_point()` | 2,337 | 198 | 92% | 1.03 | 0.34 | 3.0× |

</details>

<details>
<summary><b>Dates and times: <code>.dt</code>, <code>types.select(…)</code></b> (47)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("ts").dt.millennium()` | 1,741 | 74 | 96% | 0.62 | 0.18 | 3.5× |
| `pl.col("ts").dt.century()` | 1,732 | 73 | 96% | 0.63 | 0.16 | 3.8× |
| `pl.col("ts").dt.year()` | 1,730 | 61 | 96% | 0.62 | 0.15 | 4.2× |
| `pl.col("ts").dt.iso_year()` | 1,732 | 77 | 96% | 0.65 | 0.22 | 2.9× |
| `pl.col("ts").dt.quarter()` | 1,670 | 54 | 97% | 0.62 | 0.13 | 4.6× |
| `pl.col("ts").dt.month()` | 1,674 | 53 | 97% | 0.62 | 0.16 | 4.0× |
| `pl.col("ts").dt.week()` | 1,672 | 58 | 97% | 0.63 | 0.19 | 3.3× |
| `pl.col("ts").dt.weekday()` | 1,675 | 51 | 97% | 0.59 | 0.12 | 4.9× |
| `pl.col("ts").dt.day()` | 1,676 | 55 | 97% | 0.61 | 0.15 | 4.1× |
| `pl.col("ts").dt.ordinal_day()` | 1,692 | 57 | 97% | 0.62 | 0.17 | 3.6× |
| `pl.col("ts").dt.hour()` | 1,671 | 54 | 97% | 0.63 | 0.15 | 4.1× |
| `pl.col("ts").dt.minute()` | 1,674 | 58 | 97% | 0.61 | 0.17 | 3.7× |
| `pl.col("ts").dt.second()` | 1,670 | 59 | 96% | 0.61 | 0.17 | 3.7× |
| `pl.col("ts").dt.millisecond()` | 1,729 | 72 | 96% | 0.64 | 0.20 | 3.2× |
| `pl.col("ts").dt.microsecond()` | 1,732 | 73 | 96% | 0.63 | 0.20 | 3.2× |
| `pl.col("ts").dt.nanosecond()` | 1,737 | 77 | 96% | 0.71 | 0.20 | 3.5× |
| `pl.col("ts").dt.date()` | 1,736 | 62 | 96% | 0.60 | 0.13 | 4.6× |
| `pl.col("ts").dt.time()` | 1,806 | 195 | 89% | 0.62 | 0.21 | 3.0× |
| `pl.col("ts").dt.epoch("s")` | 1,816 | 112 | 94% | 0.62 | 0.19 | 3.2× |
| `pl.col("ts").dt.timestamp("ms")` | 1,808 | 136 | 92% | 0.59 | 0.19 | 3.2× |
| `pl.col("ts").dt.truncate("1h")` | 1,807 | 129 | 93% | 0.60 | 0.18 | 3.3× |
| `pl.col("ts").dt.round("1h")` | 1,812 | 132 | 93% | 0.59 | 0.17 | 3.6× |
| `pl.col("ts").dt.offset_by("1mo")` | 1,817 | 165 | 91% | 0.72 | 0.37 | 2.0× |
| `pl.col("ts").dt.month_start()` | 1,815 | 162 | 91% | 0.68 | 0.31 | 2.2× |
| `pl.col("ts").dt.month_end()` | 1,797 | 161 | 91% | 0.91 | 0.56 | 1.6× |
| `pl.col("ts").dt.days_in_month()` | 1,672 | 59 | 96% | 0.61 | 0.16 | 3.8× |
| `pl.col("ts").dt.is_leap_year()` | 1,655 | 53 | 97% | 0.60 | 0.15 | 4.0× |
| `pl.col("day").dt.is_business_day()` | 1,655 | 44 | 97% | 0.56 | 0.10 | 5.9× |
| `pl.col("day").dt.add_business_days(5, roll="forward")` | 1,731 | 59 | 97% | 0.61 | 0.14 | 4.3× |
| `pl.col("day").dt.combine(pl.col("clock"))` | 1,821 | 169 | 91% | 0.61 | 0.19 | 3.3× |
| `pl.col("ts").dt.replace(day=1)` | 1,795 | 166 | 91% | 1.01 | 0.69 | 1.5× |
| `pl.col("ts").dt.strftime("%Y-%m")` | 1,950 | 129 | 93% | 0.92 | 0.62 | 1.5× |
| `pl.col("ts").dt.to_string("%d.%m.%Y")` | 1,947 | 133 | 93% | 0.92 | 0.59 | 1.6× |
| `pl.col("ts").dt.cast_time_unit("ms")` | 1,803 | 133 | 93% | 0.67 | 0.18 | 3.7× |
| `pl.col("ts").dt.replace_time_zone("UTC")` | 1,655 | 151 | 91% | 0.60 | 0.18 | 3.3× |
| `pl.col("zoned").dt.convert_time_zone("Asia/Taipei")` | 1,654 | 150 | 91% | 0.61 | 0.19 | 3.2× |
| `pl.col("zoned").dt.base_utc_offset()` | 1,812 | 90 | 95% | 0.72 | 0.30 | 2.4× |
| `pl.col("zoned").dt.dst_offset()` | 1,805 | 93 | 95% | 0.72 | 0.31 | 2.3× |
| `pl.col("wait").dt.total_days()` | 1,811 | 105 | 94% | 0.64 | 0.17 | 3.7× |
| `pl.col("wait").dt.total_hours()` | 1,810 | 109 | 94% | 0.66 | 0.15 | 4.3× |
| `pl.col("wait").dt.total_minutes()` | 1,808 | 124 | 93% | 0.63 | 0.17 | 3.6× |
| `pl.col("wait").dt.total_seconds()` | 1,806 | 138 | 92% | 0.62 | 0.17 | 3.8× |
| `pl.col("wait").dt.total_milliseconds()` | 1,811 | 171 | 91% | 0.67 | 0.19 | 3.5× |
| `pl.col("wait").dt.total_microseconds()` | 1,652 | 182 | 89% | 0.57 | 0.17 | 3.4× |
| `pl.col("wait").dt.total_nanoseconds()` | 1,807 | 219 | 88% | 0.61 | 0.17 | 3.5× |
| `pl.date_diff("day", pl.date(2025, 1, 1), "day")` | 1,815 | 79 | 96% | 0.64 | 0.11 | 6.0× |
| `pl.business_day_count(pl.date(2025, 1, 1), "day")` | 1,733 | 56 | 97% | 0.62 | 0.12 | 5.1× |

</details>

<details>
<summary><b>Lists: <code>.list</code>, <code>nested.select(…)</code></b> (44)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("numbers").list.len()` | 2,466 | 120 | 95% | 1.15 | 0.25 | 4.6× |
| `pl.col("numbers").list.sum()` | 2,500 | 169 | 93% | 1.12 | 0.27 | 4.1× |
| `pl.col("numbers").list.mean()` | 2,501 | 209 | 92% | 1.17 | 0.29 | 4.0× |
| `pl.col("numbers").list.median()` | 2,482 | 214 | 91% | 1.49 | 0.90 | 1.7× |
| `pl.col("numbers").list.min()` | 2,490 | 160 | 94% | 1.31 | 0.31 | 4.3× |
| `pl.col("numbers").list.max()` | 2,494 | 168 | 93% | 1.16 | 0.28 | 4.1× |
| `pl.col("numbers").list.std()` | 2,496 | 261 | 90% | 1.38 | 0.90 | 1.5× |
| `pl.col("numbers").list.var()` | 2,489 | 267 | 89% | 1.40 | 0.73 | 1.9× |
| `pl.col("numbers").list.arg_min()` | 2,452 | 187 | 92% | 1.34 | 0.66 | 2.0× |
| `pl.col("numbers").list.arg_max()` | 2,454 | 190 | 92% | 1.35 | 0.67 | 2.0× |
| `pl.col("numbers").list.n_unique()` | 2,471 | 138 | 94% | 1.22 | 0.35 | 3.5× |
| `pl.col("flags").list.any()` | 2,437 | 51 | 98% | 1.07 | 0.13 | 8.5× |
| `pl.col("flags").list.all()` | 2,434 | 49 | 98% | 1.05 | 0.11 | 9.3× |
| `pl.col("numbers").list.first()` | 2,502 | 157 | 94% | 1.10 | 0.25 | 4.5× |
| `pl.col("numbers").list.last()` | 2,495 | 145 | 94% | 1.08 | 0.24 | 4.5× |
| `pl.col("numbers").list.get(0)` | 2,498 | 141 | 94% | 1.08 | 0.25 | 4.4× |
| `pl.col("numbers").list.head(1).list.item()` | 2,506 | 147 | 94% | 1.13 | 0.27 | 4.2× |
| `pl.col("numbers").list.head(2)` | 2,654 | 247 | 91% | 1.16 | 0.35 | 3.4× |
| `pl.col("numbers").list.tail(2)` | 2,648 | 253 | 90% | 1.18 | 0.33 | 3.5× |
| `pl.col("numbers").list.slice(1, 2)` | 2,626 | 210 | 92% | 1.14 | 0.33 | 3.5× |
| `pl.col("numbers").list.gather([0, -1])` | 2,667 | 256 | 90% | 1.18 | 0.33 | 3.5× |
| `pl.col("numbers").list.gather_every(2)` | 2,734 | 286 | 90% | 2.70 | 2.08 | 1.3× |
| `pl.col("numbers").list.sample(1, seed=1)` | 2,654 | 299 | 89% | 2.59 | 2.04 | 1.3× |
| `nested.head(500_000).select(pl.col("numbers").list.sort())` | 2,539 | 208 | 92% | 1.18 | 0.31 | 3.8× |
| `pl.col("numbers").list.reverse()` | 2,813 | 272 | 90% | 1.41 | 0.53 | 2.6× |
| `pl.col("numbers").list.unique(maintain_order=True)` | 2,820 | 269 | 90% | 1.49 | 0.72 | 2.1× |
| `pl.col("numbers").list.shift(1)` | 2,871 | 357 | 88% | 3.32 | 2.77 | 1.2× |
| `pl.col("numbers").list.diff()` | 2,741 | 291 | 89% | 3.96 | 3.75 | 1.1× |
| `pl.col("numbers").list.drop_nulls()` | 2,823 | 302 | 89% | 1.88 | 1.20 | 1.6× |
| `pl.col("numbers").list.contains(5)` | 2,424 | 101 | 96% | 1.14 | 0.24 | 4.7× |
| `pl.col("numbers").list.count_matches(5)` | 2,465 | 126 | 95% | 1.06 | 0.21 | 5.0× |
| `pl.col("numbers").list.concat(pl.col("numbers"))` | 3,044 | 422 | 86% | 1.31 | 0.55 | 2.4× |
| `pl.col("names").list.join(",")` | 2,734 | 335 | 88% | 1.48 | 0.89 | 1.7× |
| `pl.col("numbers").list.set_union([1, 2, 3])` | 2,996 | 370 | 88% | 1.54 | 0.77 | 2.0× |
| `pl.col("numbers").list.set_intersection([1, 2, 3])` | 2,499 | 198 | 92% | 1.30 | 0.48 | 2.7× |
| `pl.col("numbers").list.set_difference([1, 2, 3])` | 2,746 | 271 | 90% | 1.49 | 0.62 | 2.4× |
| `pl.col("numbers").list.set_symmetric_difference([1, 2, 3])` | 2,995 | 411 | 86% | 1.71 | 0.75 | 2.3× |
| `pl.col("numbers").list.eval(pl.element() * 2)` | 2,682 | 304 | 89% | 1.15 | 0.36 | 3.2× |
| `pl.col("numbers").list.agg(pl.element().max())` | 2,500 | 165 | 93% | 1.45 | 0.56 | 2.6× |
| `pl.col("numbers").list.filter(pl.element() > 50)` | 2,667 | 238 | 91% | 1.39 | 0.50 | 2.8× |
| `pl.col("numbers").list.explode()` | 2,753 | 217 | 92% | 1.31 | 0.31 | 4.2× |
| `pl.col("numbers").list.gather([0, 0]).list.to_array(2)` | 2,589 | 225 | 91% | 1.25 | 0.48 | 2.6× |
| `pl.col("numbers").list.to_struct(["a", "b"])` | 2,566 | 216 | 92% | 1.21 | 0.33 | 3.7× |
| `pl.col("pairs").list.to_map()` | 2,425 | 387 | 84% | 1.34 | 0.61 | 2.2× |

</details>

<details>
<summary><b>Arrays: <code>.arr</code>, <code>nested.select(…)</code></b> (32)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("vector").arr.len()` | 2,421 | 157 | 94% | 0.77 | 0.18 | 4.4× |
| `pl.col("vector").arr.sum()` | 2,504 | 197 | 92% | 0.85 | 0.18 | 4.7× |
| `pl.col("vector").arr.mean()` | 2,492 | 227 | 91% | 0.98 | 0.45 | 2.2× |
| `pl.col("vector").arr.median()` | 2,498 | 230 | 91% | 1.08 | 0.66 | 1.6× |
| `pl.col("vector").arr.min()` | 2,500 | 154 | 94% | 0.87 | 0.23 | 3.7× |
| `pl.col("vector").arr.max()` | 2,495 | 157 | 94% | 0.85 | 0.22 | 3.9× |
| `pl.col("vector").arr.std()` | 2,491 | 239 | 90% | 1.05 | 0.77 | 1.4× |
| `pl.col("vector").arr.var()` | 2,496 | 235 | 91% | 1.04 | 0.71 | 1.5× |
| `pl.col("vector").arr.arg_min()` | 2,462 | 161 | 93% | 0.97 | 0.61 | 1.6× |
| `pl.col("vector").arr.arg_max()` | 2,454 | 168 | 93% | 0.98 | 0.67 | 1.5× |
| `pl.col("vector").arr.n_unique()` | 2,470 | 111 | 96% | 0.92 | 0.28 | 3.3× |
| `pl.col("bits").arr.any()` | 2,430 | 29 | 99% | 0.79 | 0.08 | 10.3× |
| `pl.col("bits").arr.all()` | 2,435 | 27 | 99% | 0.78 | 0.07 | 10.5× |
| `pl.col("vector").arr.first()` | 2,507 | 160 | 94% | 0.81 | 0.20 | 4.1× |
| `pl.col("vector").arr.last()` | 2,498 | 130 | 95% | 0.82 | 0.17 | 4.7× |
| `pl.col("vector").arr.get(0)` | 2,507 | 153 | 94% | 0.78 | 0.19 | 4.2× |
| `pl.col("vector").arr.head(2)` | 2,682 | 265 | 90% | 0.86 | 0.51 | 1.7× |
| `pl.col("vector").arr.tail(2)` | 2,672 | 271 | 90% | 0.87 | 0.48 | 1.8× |
| `pl.col("vector").arr.slice(1, 2)` | 2,673 | 277 | 90% | 0.85 | 0.50 | 1.7× |
| `nested.head(500_000).select(pl.col("vector").arr.sort())` | 2,586 | 194 | 92% | 0.82 | 0.27 | 3.1× |
| `pl.col("vector").arr.reverse()` | 2,788 | 343 | 88% | 0.97 | 0.68 | 1.4× |
| `pl.col("vector").arr.unique(maintain_order=True)` | 2,861 | 369 | 87% | 1.08 | 0.91 | 1.2× |
| `pl.col("vector").arr.shift(1)` | 2,883 | 431 | 85% | 2.48 | 2.52 | 1.0× |
| `pl.col("vector").arr.contains(5.0)` | 2,417 | 88 | 96% | 0.82 | 0.20 | 4.2× |
| `pl.col("vector").arr.count_matches(5.0)` | 2,451 | 96 | 96% | 0.81 | 0.17 | 4.7× |
| `pl.col("vector").arr.dot(pl.col("vector"))` | 2,499 | 199 | 92% | 0.81 | 0.21 | 3.8× |
| `pl.col("letters").arr.join(",")` | 2,574 | 261 | 90% | 0.99 | 0.68 | 1.5× |
| `pl.col("vector").arr.eval(pl.element() * 2)` | 2,734 | 313 | 89% | 0.84 | 0.56 | 1.5× |
| `pl.col("vector").arr.agg(pl.element().max())` | 2,495 | 162 | 94% | 1.08 | 0.49 | 2.2× |
| `pl.col("vector").arr.explode()` | 2,798 | 251 | 91% | 0.92 | 0.32 | 2.9× |
| `pl.col("vector").arr.to_list()` | 2,513 | 339 | 87% | 0.82 | 0.64 | 1.3× |
| `pl.col("vector").arr.to_struct()` | 2,738 | 319 | 88% | 0.86 | 0.60 | 1.4× |

</details>

<details>
<summary><b>Structs, maps, categories and binary data: <code>.struct</code>, <code>.map</code>, <code>.cat</code>, <code>.bin</code></b> (33)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `nested.select(pl.col("point").struct.field("x"))` | 2,430 | 84 | 97% | 1.08 | 0.13 | 8.5× |
| `nested.select(pl.col("point").struct.unnest())` | 2,419 | 242 | 90% | 1.17 | 0.50 | 2.3× |
| `nested.select(pl.col("point").struct.drop(["x"]))` | 2,425 | 232 | 90% | 1.16 | 0.42 | 2.7× |
| `nested.select(pl.col("point").struct.eval(pl.field("x") * 2))` | 2,489 | 94 | 96% | 1.17 | 0.13 | 8.8× |
| `nested.select(pl.col("point").struct.with_fields(z=1))` | 2,456 | 278 | 89% | 1.20 | 0.50 | 2.4× |
| `nested.select(pl.col("point").struct.rename_fields(["a", "b", "c"]))` | 2,425 | 270 | 89% | 1.13 | 0.47 | 2.4× |
| `nested.select(pl.col("point").struct.json_encode())` | 2,955 | 403 | 86% | 1.56 | 1.04 | 1.5× |
| `nested.select(pl.col("pairs").list.to_map().map.get("a"))` | 2,510 | 198 | 92% | 1.35 | 0.43 | 3.1× |
| `nested.select(pl.col("pairs").list.to_map().map.contains_key("a"))` | 2,431 | 142 | 94% | 1.26 | 0.37 | 3.4× |
| `nested.select(pl.col("pairs").list.to_map().map.keys())` | 2,427 | 340 | 86% | 1.27 | 0.56 | 2.3× |
| `nested.select(pl.col("pairs").list.to_map().map.values())` | 2,424 | 232 | 90% | 1.21 | 0.41 | 2.9× |
| `nested.select(pl.col("pairs").list.to_map().map.entries())` | 2,422 | 392 | 84% | 1.37 | 0.67 | 2.0× |
| `nested.select(pl.col("pairs").list.to_map().map.len())` | 2,468 | 174 | 93% | 1.23 | 0.34 | 3.6× |
| `types.select(pl.col("grade").cat.physical())` | 1,657 | 70 | 96% | 0.77 | 0.11 | 6.8× |
| `types.select(pl.col("grade").cat.starts_with("grade 1"))` | 1,653 | 38 | 98% | 0.75 | 0.10 | 7.5× |
| `types.select(pl.col("grade").cat.ends_with("1"))` | 1,652 | 38 | 98% | 0.75 | 0.09 | 8.4× |
| `types.select(pl.col("grade").cat.slice(6))` | 1,958 | 222 | 89% | 0.93 | 0.28 | 3.4× |
| `types.select(pl.col("grade").cat.len_bytes())` | 1,725 | 60 | 96% | 0.75 | 0.12 | 6.2× |
| `types.select(pl.col("grade").cat.len_chars())` | 1,729 | 61 | 96% | 0.78 | 0.13 | 5.8× |
| `types.select(pl.col("grade").cat.physical().cat.to(pl.Categorical))` | 1,648 | 70 | 96% | 0.90 | 0.29 | 3.1× |
| `types.select(pl.col("raw").bin.size())` | 1,727 | 84 | 95% | 0.74 | 0.22 | 3.4× |
| `types.select(pl.col("raw").bin.get(0))` | 1,667 | 72 | 96% | 0.76 | 0.21 | 3.7× |
| `types.select(pl.col("raw").bin.head(4))` | 1,961 | 221 | 89% | 0.88 | 0.74 | 1.2× |
| `types.select(pl.col("raw").bin.tail(4))` | 1,964 | 260 | 87% | 0.90 | 0.77 | 1.2× |
| `types.select(pl.col("raw").bin.slice(1, 4))` | 1,955 | 239 | 88% | 0.92 | 0.71 | 1.3× |
| `types.select(pl.col("raw").bin.contains(b"\x00"))` | 1,654 | 64 | 96% | 0.79 | 0.22 | 3.6× |
| `types.select(pl.col("raw").bin.starts_with(b"\x00"))` | 1,656 | 54 | 97% | 0.77 | 0.20 | 3.9× |
| `types.select(pl.col("raw").bin.ends_with(b"\x00"))` | 1,655 | 62 | 96% | 0.78 | 0.20 | 3.8× |
| `types.select(pl.col("raw").bin.find(b"\x00"))` | 1,728 | 89 | 95% | 0.78 | 0.24 | 3.2× |
| `types.select(pl.col("raw").bin.find_many([b"\x00", b"\x01"]))` | 1,949 | 197 | 90% | 1.18 | 0.72 | 1.6× |
| `types.select(pl.col("raw").bin.encode("hex"))` | 2,270 | 302 | 87% | 1.06 | 0.59 | 1.8× |
| `types.select(pl.col("raw").bin.encode("hex").cast(pl.Binary).bin.decode("hex"))` | 1,908 | 298 | 84% | 1.85 | 1.04 | 1.8× |
| `types.select(pl.col("raw").bin.reinterpret(dtype=pl.Int64))` | 1,808 | 264 | 85% | 0.80 | 0.28 | 2.8× |

</details>

<details>
<summary><b>Single columns: <code>df["price"]</code></b> (32)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `(df["price"] * df["qty"]).sum()` | 2,178 | 189 | 91% | 0.58 | 0.12 | 4.8× |
| `df["price"] > 50` | 1,879 | 46 | 98% | 0.49 | 0.10 | 5.0× |
| `df["price"].sum()` | 1,874 | 178 | 90% | 0.48 | 0.11 | 4.2× |
| `df["price"].mean()` | 1,869 | 179 | 90% | 0.47 | 0.11 | 4.1× |
| `df["price"].median()` | 1,893 | 200 | 89% | 0.49 | 0.11 | 4.4× |
| `df["price"].std()` | 1,873 | 178 | 90% | 0.50 | 0.17 | 2.9× |
| `df["price"].max()` | 1,871 | 178 | 90% | 0.49 | 0.12 | 3.9× |
| `df["user"].n_unique()` | 2,017 | 497 | **75%** | 3.47 | 1.42 | 2.4× |
| `df["category"].unique()` | 1,873 | 99 | 95% | 0.59 | 0.10 | 5.7× |
| `df["category"].value_counts()` | 2,423 | 108 | 96% | 0.91 | 0.11 | 8.4× |
| `df["price"].sort()` | 2,024 | 333 | 84% | 0.69 | 0.31 | 2.2× |
| `df["price"].rank()` | 2,414 | 763 | **68%** | 2.82 | 2.57 | 1.1× |
| `df["price"].filter(df["qty"] > 50)` | 1,953 | 146 | 93% | 0.53 | 0.16 | 3.3× |
| `df["price"].fill_null(0)` | 2,030 | 74 | 96% | 0.54 | 0.12 | 4.6× |
| `df["price"].shift(1)` | 1,873 | 182 | 90% | 0.50 | 0.13 | 3.8× |
| `df["price"].cum_sum()` | 2,029 | 335 | 83% | 0.62 | 0.26 | 2.4× |
| `df["price"].rolling_mean(10, min_samples=1)` | 2,178 | 489 | **78%** | 0.70 | 0.34 | 2.0× |
| `df["price"].cast(pl.Float32)` | 1,955 | 65 | 97% | 0.55 | 0.11 | 5.1× |
| `df["category"].str.to_uppercase()` | 2,135 | 66 | 97% | 1.32 | 0.09 | 14.5× |
| `df["ts"].dt.month()` | 1,892 | 54 | 97% | 0.62 | 0.14 | 4.6× |
| `df["ts"].dt.min()` | 1,869 | 179 | 90% | 0.46 | 0.12 | 3.8× |
| `df["ts"].dt.max()` | 1,869 | 180 | 90% | 0.47 | 0.12 | 3.9× |
| `df["price"].describe()` | 2,031 | 238 | 88% | 0.50 | 0.17 | 3.0× |
| `df["price"].equals(df["qty"])` | 1,872 | 253 | 86% | 0.44 | 0.11 | 4.1× |
| `df["price"].extend(df["price"])` | 2,181 | 645 | **70%** | 0.60 | 0.30 | 2.0× |
| `df["price"].zip_with(df["qty"] > 50, df["price"] * 2)` | 2,187 | 86 | 96% | 0.56 | 0.13 | 4.2× |
| `df["price"].set(df["qty"] > 50, 0.0)` | 2,031 | 343 | 83% | 0.52 | 0.17 | 3.0× |
| `df["price"].scatter([1, 2, 3], 0.0)` | 2,030 | 334 | 84% | 0.53 | 0.17 | 3.1× |
| `df["qty"].shrink_dtype()` | 1,893 | 115 | 94% | 0.50 | 0.11 | 4.6× |
| `df["category"].to_dummies()` | 5,729 | 4,260 | **26%** | 2.03 | 1.60 | 1.3× |
| `df["price"].to_frame()` | 1,875 | 49 | 97% | 0.50 | 0.12 | 4.2× |
| `df["price"].new_from_index(7, 20_000_000)` | 2,031 | 330 | 84% | 0.53 | 0.15 | 3.5× |

</details>

<details>
<summary><b>Functions</b> (45)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `df.select(pl.all_horizontal(pl.col("price", "qty") > 50))` | 1,876 | 60 | 97% | 0.48 | 0.12 | 4.0× |
| `df.select(pl.any_horizontal(pl.col("price", "qty") > 50))` | 1,880 | 63 | 97% | 0.47 | 0.11 | 4.1× |
| `df.select(pl.sum_horizontal("price", "qty"))` | 2,036 | 233 | 89% | 0.52 | 0.18 | 2.9× |
| `df.select(pl.mean_horizontal("price", "qty"))` | 2,049 | 240 | 88% | 0.54 | 0.21 | 2.6× |
| `df.select(pl.min_horizontal("price", "qty"))` | 2,029 | 133 | 93% | 0.51 | 0.18 | 2.8× |
| `df.select(pl.max_horizontal("price", "qty"))` | 2,030 | 140 | 93% | 0.51 | 0.18 | 2.9× |
| `df.select(pl.cum_sum_horizontal("price", "qty"))` | 2,029 | 262 | 87% | 0.52 | 0.57 | 0.9× |
| `df.select(pl.fold(pl.lit(0.0), lambda a, b: a + b, [pl.col("price", "qty")]))` | 2,183 | 629 | **71%** | 0.56 | 0.27 | 2.1× |
| `df.select(pl.reduce(lambda a, b: a + b, [pl.col("price", "qty")]))` | 2,183 | 629 | **71%** | 0.57 | 0.28 | 2.0× |
| `df.select(pl.cum_fold(pl.lit(0.0), lambda a, b: a + b, [pl.col("price", "qty")]))` | 2,181 | 631 | **71%** | 0.56 | 0.64 | 0.9× |
| `df.select(pl.cum_reduce(lambda a, b: a + b, [pl.col("price", "qty")]))` | 2,183 | 630 | **71%** | 0.58 | 0.65 | 0.9× |
| `df.select(pl.map_batches(["price", "qty"], lambda s: s[0] * s[1], return_dtype=pl.Float64))` | 2,185 | 627 | **71%** | 0.55 | 0.27 | 2.0× |
| `df.group_by("key_low").agg(pl.map_groups(["price", "qty"], lambda s: (s[0] * s[1]).max(), return_dtype=pl.Float64, returns_scalar=True))` | 3,567 | 768 | **78%** | 1.12 | 0.66 | 1.7× |
| `df.select(pl.coalesce("price", "qty"))` | 2,032 | 140 | 93% | 0.52 | 0.17 | 3.1× |
| `df.select(pl.arctan2("price", "qty"))` | 2,040 | 239 | 88% | 0.59 | 0.24 | 2.4× |
| `df.select(pl.arg_sort_by("key_low", "id"))` | 3,541 | 1,861 | **47%** | 1.54 | 1.28 | 1.2× |
| `df.select(pl.arg_where(pl.col("price") > 50))` | 1,887 | 49 | 97% | 0.54 | 0.10 | 5.5× |
| `df.select(pl.concat_str("category", "qty", separator="-"))` | 2,452 | 202 | 92% | 1.00 | 0.28 | 3.6× |
| `df.select(pl.format("{}: {}", "category", "qty"))` | 2,473 | 331 | 87% | 1.05 | 0.70 | 1.5× |
| `df.select(pl.concat_list("price", "qty"))` | 2,364 | 314 | 87% | 0.66 | 0.82 | **0.8×** |
| `df.select(pl.list("price", "qty"))` | 2,362 | 316 | 87% | 0.66 | 0.81 | **0.8×** |
| `df.select(pl.concat_arr("key_low", "qty"))` | 2,030 | 152 | 93% | 0.52 | 0.31 | 1.7× |
| `df.select(pl.struct("price", "qty"))` | 1,874 | 200 | 89% | 0.50 | 0.44 | 1.2× |
| `df.select(pl.from_epoch("id", time_unit="s"))` | 2,025 | 80 | 96% | 0.50 | 0.15 | 3.4× |
| `types.select(pl.date(2025, pl.col("ts").dt.month(), 1))` | 1,747 | 86 | 95% | 0.74 | 0.28 | 2.7× |
| `types.select(pl.datetime(2025, pl.col("ts").dt.month(), 1))` | 1,819 | 96 | 95% | 0.73 | 0.29 | 2.5× |
| `types.select(pl.time(pl.col("ts").dt.hour(), 30))` | 1,824 | 146 | 92% | 0.76 | 0.36 | 2.1× |
| `df.select(pl.duration(hours="qty"))` | 2,041 | 191 | 91% | 0.51 | 0.12 | 4.3× |
| `df.select(pl.row_index())` | 1,948 | 92 | 95% | 0.48 | 0.09 | 5.5× |
| `df.select(pl.int_range(pl.len()))` | 2,030 | 171 | 92% | 0.51 | 0.11 | 4.7× |
| `df.select(pl.int_ranges(0, pl.col("qty") % 5))` | 2,350 | 207 | 91% | 0.63 | 0.63 | 1.0× |
| `df.select(pl.linear_space(0, 1, pl.len()))` | 2,024 | 200 | 90% | 0.53 | 0.11 | 4.6× |
| `df.select(pl.linear_spaces(0, "qty", 3))` | 2,442 | 263 | 89% | 1.47 | 1.70 | **0.9×** |
| `df.select(pl.repeat(1, pl.len()))` | 1,876 | 17 | 99% | 0.47 | 0.06 | 8.1× |
| `df.select(pl.ones(pl.len()))` | 1,876 | 22 | 99% | 0.48 | 0.06 | 8.2× |
| `df.select(pl.zeros(pl.len()))` | 1,872 | 20 | 99% | 0.48 | 0.08 | 6.0× |
| `pl.date_range(pl.date(1, 1, 1), pl.date(9999, 1, 1), eager=True)` | 76 | 80 | **-5%** | 0.05 | 0.05 | 0.9× |
| `types.head(1_000_000).select(pl.date_ranges("day", pl.col("day") + pl.duration(days=3)))` | 1,721 | 160 | 91% | 0.61 | 0.19 | 3.2× |
| `pl.datetime_range(pl.datetime(2025, 1, 1), pl.datetime(2025, 8, 1), "1s", eager=True)` | 147 | 150 | **-2%** | 0.08 | 0.08 | 1.0× |
| `types.head(1_000_000).select(pl.datetime_ranges("ts", pl.col("ts") + pl.duration(hours=3), "1h"))` | 1,703 | 158 | 91% | 0.58 | 0.22 | 2.7× |
| `pl.time_range(interval="10ms", eager=True)` | 74 | 77 | **-3%** | 0.06 | 0.06 | 1.0× |
| `types.head(1_000_000).select(pl.time_ranges(pl.time(0), "clock", "1h"))` | 1,822 | 232 | 87% | 0.64 | 0.24 | 2.6× |
| `pl.select(pl.int_range(20_000_000).alias("n"))` | 160 | 163 | **-2%** | 0.06 | 0.07 | 0.9× |
| `pl.sql("SELECT key_low, SUM(qty) FROM df GROUP BY key_low ORDER BY key_low", eager=True)` | 1,875 | 60 | 97% | 0.50 | 0.07 | 6.9× |
| `df.select(pl.sql_expr("price * qty AS total"))` | 2,033 | 90 | 96% | 0.50 | 0.13 | 3.8× |

</details>

<details>
<summary><b>Lazy queries</b> (19)</summary>

| Operation | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `pl.scan_parquet("fact.parquet").collect()` | 1,897 | 1,887 | 1% | 0.78 | 0.75 | 1.0× |
| `pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50).collect()` | 362 | 365 | -1% | 0.42 | 0.42 | 1.0× |
| `pl.scan_parquet("fact.parquet").sort("price", "id").collect()` | 4,476 | 2,104 | 53% | 3.54 | 2.29 | 1.5× |
| `pl.scan_parquet("fact.parquet").group_by("key_high").agg(pl.col("price").max()).collect()` | 622 | 413 | 33% | 0.52 | 0.59 | 0.9× |
| `pl.scan_parquet("fact.parquet").join(pl.scan_parquet("dim.parquet"), on="key_high").collect()` | 2,041 | 1,956 | 4% | 1.26 | 1.31 | 1.0× |
| `pl.scan_csv("fact.csv").filter(pl.col("price") > 50).collect()` | 1,188 | 896 | 25% | 0.70 | 0.68 | 1.0× |
| `pl.scan_ndjson("fact.ndjson").filter(pl.col("price") > 50).collect()` | 1,135 | 1,144 | -1% | 0.79 | 0.81 | 1.0× |
| `pl.scan_ipc("fact.arrow").filter(pl.col("price") > 50).collect()` | 1,374 | 1,360 | 1% | 0.67 | 0.69 | 1.0× |
| `pl.scan_lines("fact.csv").select(pl.len()).collect()` | 303 | 78 | 74% | 0.23 | 0.22 | 1.1× |
| `pl.collect_all([df.lazy().select(pl.col("price").max()), df.lazy().select(pl.col("qty").max())])` | 1,871 | 38 | 98% | 0.47 | 0.09 | 5.1× |
| `df.lazy().filter(pl.col("price") > 50).collect()` | 2,067 | 367 | 82% | 0.62 | 0.42 | 1.5× |
| `sum(part.height for part in pl.scan_parquet("fact.parquet").collect_batches())` | 136 | 139 | -2% | 0.36 | 0.37 | 1.0× |
| `df.lazy().map_batches(lambda part: part.head(1000)).collect()` | 1,874 | 1,910 | -2% | 0.46 | 0.95 | **0.5×** |
| `df.lazy().filter(pl.col("price") > 50).cache().select(pl.len()).collect()` | 1,875 | 37 | 98% | 0.47 | 0.08 | 5.6× |
| `pl.scan_parquet("fact.parquet").sink_batches(lambda part: None)` | 127 | 126 | 1% | 0.37 | 0.37 | 1.0× |
| `pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50).sink_parquet("out.parquet")` | 74 | 84 | -12% | 0.57 | 0.59 | 1.0× |
| `pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50).sink_csv("out.csv")` | 64 | 65 | -1% | 0.60 | 0.61 | 1.0× |
| `pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50).sink_ndjson("out.ndjson")` | 69 | 73 | -6% | 0.70 | 0.76 | 0.9× |
| `pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50).sink_ipc("out.arrow")` | 70 | 71 | -1% | 0.43 | 0.43 | 1.0× |

</details>

<details>
<summary><b>Whole programs</b> (40)</summary>

| Program | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `read_all` | 1,886 | 242 | 87% | 1.03 | 0.78 | 1.3× |
| `filter_sum` | 2,561 | 58 | 98% | 0.76 | 0.14 | 5.5× |
| `filter_rows` | 1,930 | 70 | 96% | 0.69 | 0.48 | 1.4× |
| `with_columns` | 2,339 | 176 | 92% | 1.08 | 0.42 | 2.6× |
| `group_low` | 1,881 | 184 | 90% | 0.72 | 0.22 | 3.3× |
| `group_high` | 3,784 | 310 | 92% | 1.61 | 0.67 | 2.4× |
| `group_high_string` | 4,480 | 646 | 86% | 2.59 | 1.47 | 1.8× |
| `group_median` | 3,367 | 232 | 93% | 1.05 | 0.29 | 3.6× |
| `sort_float` | 4,708 | 789 | 83% | 4.35 | 2.39 | 1.8× |
| `sort_string` | 4,707 | 775 | 84% | 6.17 | 2.50 | 2.5× |
| `top_k` | 4,898 | 163 | 97% | 6.25 | 0.39 | 15.9× |
| `join_group` | 3,635 | 350 | 90% | 1.84 | 0.47 | 3.9× |
| `join_left` | 2,888 | 379 | 87% | 1.88 | 1.24 | 1.5× |
| `window_mean` | 2,219 | 240 | 89% | 1.03 | 0.35 | 2.9× |
| `unique` | 3,303 | 317 | 90% | 1.22 | 0.41 | 3.0× |
| `duplicates` | 4,458 | 536 | 88% | 4.25 | 2.46 | 1.7× |
| `by_day` | 3,239 | 142 | 96% | 0.91 | 0.26 | 3.5× |
| `files_filter` | 1,935 | 98 | 95% | 0.75 | 0.52 | 1.4× |
| `files_concat` | 2,945 | 228 | 92% | 1.12 | 0.25 | 4.6× |
| `lazy_from_eager` | 2,562 | 170 | 93% | 0.76 | 0.33 | 2.3× |
| `csv_group` | 2,564 | 285 | 89% | 0.99 | 1.00 | 1.0× |
| `csv_session` | 2,772 | 283 | 90% | 4.61 | 4.10 | 1.1× |
| `ipc_session` | 2,428 | 406 | 83% | 1.44 | 0.89 | 1.6× |
| `session` | 3,956 | 617 | 84% | 2.13 | 1.92 | 1.1× |
| `session_derived` | 3,583 | 501 | 86% | 2.39 | 1.24 | 1.9× |
| `in_memory` | 2,733 | 1,522 | **44%** | 3.29 | 2.69 | 1.2× |
| `cleanup` | 3,226 | 304 | 91% | 1.32 | 1.88 | **0.7×** |
| `features` | 4,861 | 903 | 81% | 4.33 | 3.92 | 1.1× |
| `first_rows` | 2,767 | 131 | 95% | 0.90 | 0.19 | 4.7× |
| `describe` | 2,031 | 248 | 88% | 1.00 | 0.92 | 1.1× |
| `pivot` | 2,813 | 448 | 84% | 3.70 | 0.71 | 5.2× |
| `reshape` | 7,330 | 166 | 98% | 2.73 | 1.63 | 1.7× |
| `groups` | 2,970 | 629 | **79%** | 3.30 | 2.74 | 1.2× |
| `chunks` | 2,100 | 261 | 88% | 0.73 | 1.22 | **0.6×** |
| `series_filter` | 2,582 | 83 | 97% | 0.96 | 0.39 | 2.4× |
| `series_values` | 3,014 | 486 | 84% | 5.41 | 2.20 | 2.5× |
| `lazy_filter_sum` | 39 | 55 | -41% | 0.13 | 0.13 | 1.0× |
| `lazy_group_high` | 731 | 448 | 39% | 0.59 | 0.68 | 0.9× |
| `lazy_sort` | 4,593 | 2,108 | 54% | 3.31 | 2.49 | 1.3× |
| `lazy_join_group` | 430 | 215 | 50% | 0.40 | 0.42 | 1.0× |

</details>

<details>
<summary><b>The 22 queries of TPC-H</b> (22)</summary>

| Program | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |
|---|--:|--:|--:|--:|--:|--:|
| `tpch_1` | 4,669 | 333 | 93% | 0.85 | 0.35 | 2.5× |
| `tpch_2` | 391 | 171 | **56%** | 0.14 | 0.16 | 0.8× |
| `tpch_3` | 4,329 | 234 | 95% | 1.02 | 0.31 | 3.3× |
| `tpch_4` | 4,441 | 105 | 98% | 0.78 | 0.10 | 7.4× |
| `tpch_5` | 10,025 | 456 | 95% | 2.36 | 0.73 | 3.2× |
| `tpch_6` | 2,946 | 345 | 88% | 0.59 | 0.58 | 1.0× |
| `tpch_7` | 3,610 | 318 | 91% | 0.97 | 0.70 | 1.4× |
| `tpch_8` | out of memory | 526 | | | 1.11 | |
| `tpch_9` | out of memory | 724 | | | 0.86 | |
| `tpch_10` | 13,277 | 353 | 97% | 3.11 | 0.40 | 7.8× |
| `tpch_11` | 1,032 | 109 | 89% | 0.28 | 0.12 | 2.4× |
| `tpch_12` | 7,393 | 84 | 99% | 1.94 | 0.10 | 18.8× |
| `tpch_13` | 1,675 | 267 | 84% | 0.56 | 0.24 | 2.3× |
| `tpch_14` | 7,388 | 134 | 98% | 2.23 | 0.12 | 18.4× |
| `tpch_15` | 2,744 | 101 | 96% | 0.47 | 0.12 | 4.1× |
| `tpch_16` | 1,004 | 157 | 84% | 0.29 | 0.11 | 2.6× |
| `tpch_17` | 3,245 | 293 | 91% | 0.56 | 0.42 | 1.3× |
| `tpch_18` | 5,531 | 506 | 91% | 1.08 | 0.38 | 2.9× |
| `tpch_19` | 7,461 | 126 | 98% | 2.36 | 0.14 | 16.8× |
| `tpch_20` | 3,810 | 247 | 94% | 0.74 | 0.23 | 3.2× |
| `tpch_21` | 11,593 | 311 | 97% | 3.25 | 1.19 | 2.7× |
| `tpch_22` | 649 | 211 | **68%** | 0.19 | 0.17 | 1.2× |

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
- Where Polars leaves the row order open, it can differ if a DataFrame was not read into
  memory. This affects rows with equal keys if `top_k` and `bottom_k` go by text or by a sorted
  column, and joins on two columns that are both flagged as sorted. Pass `maintain_order="left"` to joins that rely on
  it. A descending sort can order equal keys differently after `pl.concat` of several filtered
  DataFrames that each have one row or none left. `df.select(pl.col("a").top_k(100))` and
  `df["a"].top_k(100)` return the values in order, while Polars does that only for a few of them.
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
