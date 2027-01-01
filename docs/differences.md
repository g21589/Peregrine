# Differences from Polars

Peregrine returns the same results as Polars 2.2.0, with these exceptions. None of them needs a
change in most programs.

## What may look different

- `pl.__version__` is the version of Peregrine. Programs that compare it with a version of Polars
  should use `pl.__polars_version__`, or `pereg.as_polars`.
- Sums, means and variances of floats can differ in the last digits, as they do between
  Polars' own engines and numbers of threads, because the order of the additions differs.
  The same goes for `cum_sum` and rolling statistics, such as `rolling_skew` and `rolling_corr`.
  Everything else that can follow a `group_by` gives the same result, also which of several rows
  with the same value `min_by`, `arg_max` or `sort_by(...).last()` pick.
  `python -m acceptance group-by` [checks this](../acceptance/README.md#running).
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
- `df.lazy().explain()` shows a scan of the file instead of a DataFrame if `df` was not read
  into memory. Damaged data in a Parquet file is noticed by the first operation that reads it.

## Not available

- There is no 64-bit runtime (`polars[rt64]`), so a frame holds at most 4.29 billion rows.
- The GPU engine and Polars Cloud are not available.
- When memory runs low, Polars writes intermediate data to disk. Peregrine never does: it
  compresses the data and keeps it in memory. It ignores `POLARS_OOC_SPILL_DIR` and
  `POLARS_OOC_DISK_BUDGET_MB`.

## Only in Peregrine

- `read_csv` and `scan_csv` also take a `separator` of several characters, such as `||`. Polars
  raises an error.
- `pl.Config.set_memory_compression` and the argument `memory_compression` of `read_parquet`, see
  [Configuration](configuration.md).

## Where Polars itself gives different results

In these cases the two engines of Polars disagree with each other, or a result of Polars is clearly an
error. Peregrine gives the same result for a `DataFrame` and a `LazyFrame`.

- `pl.scan_parquet(...).filter(-pl.col("a") > 0)` can lose rows in Polars, and so can filters on
  `pl.col("a") * 2`, `pl.col("a") + 100` and the like, and `top_k` of them, if some of the integers
  overflow: `-pl.col("a")` does for -128 in an `Int8` column. Polars then skips parts of the file
  that have matching rows. Peregrine reads them.
- Polars takes a sorted column for sorted after `cast(..., wrap_numerical=True)`, even if values
  wrapped around, so that a later sort does nothing. Peregrine sorts it.
- After `group_by_dynamic` with `group_by` and `label="datapoint"`, Polars takes the column of times
  for sorted, although they are only sorted within each group. A later sort by it does nothing, and
  a second `group_by_dynamic` loses rows. Peregrine sorts them.
- If a sort follows another one, the optimizer of Polars drops the first, also if the second goes by
  a value that depends on the order of the rows, such as `pl.col("a").cum_sum()`. A `LazyFrame` then
  gives another result than a `DataFrame`. Peregrine keeps both sorts.
- `group_by` with a Series of one row as the only key and `len()` as the only result counts one
  row in a `LazyFrame` of Polars, and all rows in a `DataFrame`. Peregrine always counts all rows.
- A `LazyFrame` that reads a Parquet file and compares an enum with a text that is none of its
  categories raises an error in Polars. In Peregrine no row matches, as in a `DataFrame`.
- The streaming engine of Polars does not notice when `rolling` gets unsorted data from
  `pl.concat`, and gives a result. Peregrine raises the error that the other engine raises.
- The streaming engine of Polars stops with an error or gives other values or types than the other
  engine for some operations: `peak_max` of a decimal or enum, `shift` with a fill value of another
  type, `interpolate` of a boolean column, and `cum_prod` of a literal, or of a column with a zero
  before large numbers. In Peregrine, both engines give the same.
- `df.select(pl.int_ranges(0, 3))`, and other functions that make lists of constants only, give one
  row. Polars repeats it for each part of a DataFrame that was read in several parts.
- `reverse` keeps the type of a list column in which all lists are null. Polars makes it
  `List(Null)`.
