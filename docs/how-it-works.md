# How Peregrine saves memory

`pl.read_parquet` of large local files does not decode the files. The DataFrame it returns
reads the columns and rows that an operation needs when that operation runs, on the
streaming engine that Polars uses for lazy queries.

This covers a single file, a list of files, a glob pattern, and a directory with columns in
its names (`year=2020/`). All files need the same columns. It keeps the files open, at most
half as many as the system lets a process open (`ulimit -n`); more than that are read at once.

## Reading files

- `read_ipc` leaves a single Arrow or Feather file where it is as well, unless it has categorical
  columns or more than 500,000 rows in a record batch.
- `read_csv`, `read_ndjson`, `read_lines` and `read_delta` read large files at once, so that errors
  are raised at once. They compress the contents while they arrive. `read_parquet` and `read_ipc` do
  the same with files that they cannot leave where they are, such as those in a cloud.
- All files are written in parts, and `read_json`, `read_avro`, `read_ipc_stream` and
  `read_database` compress what they have read while the rest arrives.

## DataFrames and columns

- Filters, sorts, joins and simple column expressions run together with the first operation
  that uses their result. If a result is used again, the columns that are needed are kept,
  unless it takes hardly any time to compute them again. The other columns are computed once
  something needs them.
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
- Going through the rows, with `iter_rows`, `iter_slices` or slices in a loop, reads some of them at
  a time, and only the columns that the program uses. If a program takes rows from all over the place
  many times, the contents are read into memory.
- `sample()` and `df[indices]` first put the rows that end up near each other together, and then
  order a part of them at a time.
- Values that need a whole column, such as a median or the number of unique values, are computed
  one column at a time. `describe()` does this too.
- `unique`, `n_unique`, `is_duplicated` and the like first keep eight bytes per row, a hash of its
  values. Only rows with the same hash are then compared, and `unique` reads the rows that stay
  when they are needed.
- `df.filter(pl.col("price") > pl.col("price").mean())` first computes the mean, and then looks at
  a few rows at a time. This works for all aggregations of whole columns. A filter such as
  `df.filter(pl.col("day") == pl.col("day").max().over("user"))` first finds the rows to keep,
  one bit each, and reads them when they are needed.
- `to_pandas()` and `to_arrow()` convert one column after the other, or some rows at a time, so
  that they hold little more than their result. `to_dicts()`, `rows()` and `to_list()` make Python
  objects, which take most of the memory in Polars too.

## Lazy queries

A lazy query runs on the same engine, and so do the operations that only Peregrine has for a
`LazyFrame`. Those that go row by row or column by column, such as `lf * 2`, `hstack` with a column or
`sum_horizontal`, are ordinary steps of the plan. Others need the whole table, such as `transpose`,
`sample` or a `pivot` whose columns are not known. They are a step that runs the query up to there when
`collect()` is called, and applies the operation of the DataFrame to the result. The result is kept
compressed, and the rest of the query reads it a few rows at a time.

## Sorts and joins

- Sorts hold their rows compressed. From the keys they work out up to 1,024 ranges with about as many
  rows each, and divide the compressed rows by these. Then they sort one range after the other, and
  free its rows as soon as they are in the result. If the key is the only column, or if ranks or
  quantiles are computed, only its values are divided. Joins compress what they
  hold once a query uses more than 500 MB, and group-bys and window functions already from 300 MB
  on.
- A left join, `update` and `join_asof` leave the columns of the first table where they are, and
  store only the new ones, if none of its rows appears more than once in the result.
- Joins that keep the order of the rows hold one of their two tables in memory. After three joins
  with tables that are not much smaller than the DataFrame, the result is stored, so that many
  joins in a row do not hold all of these tables at once.
- If the order of the rows does not matter in the end, as before a `group_by`, joins of several tables
  run in the order that keeps the fewest rows, as in a lazy query.
- `join_where` compares the rows of a file with each range if there are at most 32 of them, and keeps
  none. With more ranges it sorts the rows. `align_frames` sorts the DataFrames by their keys and
  goes through them together.

## Groups and windows

- `for key, group in df.group_by("category")` and `partition_by` only work out which rows each group
  has. That takes about two bytes per row, or three with many groups. The columns stay where they are,
  and those that the program uses are read for a few groups at a time.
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
- A pivot first aggregates the rows of each cell, and then moves the few values into columns.

## Memory of the process

- The parts of a file or DataFrame that have been read but not processed yet are limited to two per
  thread, or three small ones if threads have nothing to do otherwise. Memory that is no longer used
  goes back to the system once there are 32 MB of it. An operation that needed more before keeps it
  until it is done, as this does not take more than it already did.
- On Linux on x86-64, the functions that operations use are next to each other in the library, so
  that the system loads 10 MB of it rather than 40 MB.

## What stays the same

Results do not depend on this. An operation that can fail runs right away, so errors are
raised where Polars raises them. The DataFrame keeps its contents when the file is deleted,
renamed, or overwritten by Peregrine or by replacing the file. If another program changes the
file in place, the next operation that reads it raises an error. Windows does not let programs
replace a file that is open, so Peregrine reads the file into memory and closes it when a program
is about to do that. Files on Windows network drives are read at once for the same reason.

## How the data is compressed

Everything that Peregrine keeps compressed stays in memory, and every value comes back the same to
the last bit. The format is made for speed, and so that any value can be read without the others. It
is implemented in [`codec`](../crates/polars-ooc/src/codec). This section describes it. A setting
selects [Parquet pages](configuration.md#format-and-algorithm) instead.

A stored table is cut into blocks of 98,304 rows, or fewer if they have lists and take more than
16 MB. Every column of a block is compressed by itself, on all threads, in the format that fits its
values. Numbers are divided into packs of 1,024, so an
outlier only makes its own pack larger:

![A table is cut into blocks of 98,304 rows, each column by itself. A block has 96 packs of 1,024 values, each with a header of 16 bytes and 14 bits per value. This makes 130 MB of 1,307 MB.](compression/overview.svg)

**Numbers** become small integers: the distance from the smallest value of the pack. All values of a
pack get as many bits as the largest distance needs, except for a few outliers, which are stored
separately. If the values ascend or descend, only the steps from one to the next count, and if many
in a row are equal, each of these runs is stored once. If all values are multiples of a number, such as
times in microseconds that are whole seconds, they are divided by it. Floats with up to ten decimals
become integers, also if they are off by a rounding error, as `0.1 + 0.2` is. Other floats with many
digits, such as the results of a division, hardly get smaller, unless they repeat: then each
different one is stored once.

![Three ways to pack numbers: as distances from the smallest value, 8 bytes become 1.77; as steps from one value to the next, 8 bytes become 0.30; decimals as integers, 8 bytes become 3.02.](compression/numbers.svg)

**Strings** get the first of four formats that fits. A dictionary is used if at most about a
quarter of the values are different. Values that only differ in some digits become numbers, also
instead of a dictionary if they take up less, and those that only differ in hexadecimal digits keep
these. All other text is divided into pieces that are frequent in the column, such as words and parts
of addresses, and a number of 8 to 12 bits stands for each of them. The blocks of a column share the
table of these pieces until later values need others, as the times in a log do. Text that does not
get at least an eighth smaller is stored as it is. The numbers in these formats, and the places where
the texts start, are packed like any other numbers.

![Four ways to pack strings: a dictionary, 16 bytes become 0.39; a template and a number, 31 bytes become 4.77; hexadecimal digits, 52 bytes become 16; numbers for frequent pieces of text, 41.61 bytes become 6.46.](compression/strings.svg)

| Other types | |
|---|---|
| `Date`, `Datetime`, `Duration`, `Time`, `Categorical`, `Enum` | The integers that they consist of, packed as numbers. |
| `Decimal`, `Int128`, `UInt128` | The upper and the lower 64 bits, each packed as numbers. |
| `Boolean` | One bit per value, as in Polars, and less where most of 1,024 values are the same. |
| `List` | Where the lists start, packed as numbers, and the values of all lists as a column of their type. |
| `Struct` | Each field as a column of its type. |
| `Array`, and what contains it | Arrow IPC with Zstandard. |
| All nested types in sorts | As they are, because sorts read single rows. |
| Nulls | As `Boolean`, only in columns that have nulls. |

**Reading** a number takes its row number, the header of its pack and eight bytes. A string takes a
number and its text. So rows can be read in any order, as joins and the last step of a sort do. Other
operations unpack a block per thread at a time, only the columns that they use, and drop it when they
are done with it. On x86-64, packing and unpacking use AVX2 and BMI2 instructions, which work on
several values at once.

![To read row 5,001, Peregrine finds pack 4 and value 905 in it, reads the header of the pack, and then 8 bytes that contain the 14 bits of the value. A sort packs the rows, divides them by ranges of the key, and then unpacks and sorts one range at a time.](compression/reading.svg)

The sizes were measured with the tables `lineitem` and `customer` of TPC-H at scale 1: the total
with all rows of `lineitem`, all others with the first 98,304 rows of a column. Polars takes 16
bytes for a string, and the text itself if it is longer than 12 bytes. After reading `lineitem` from
a buffer, where Peregrine cannot leave the data in a file, a process holds 1,307 MB with Polars and
200 MB with Peregrine.
