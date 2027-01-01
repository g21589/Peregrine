# Benchmarks

Peak memory and run time of Peregrine 0.0.7 and Polars 2.2.0: every operation of the public API that
works on data, 40 whole programs and the 22 queries of TPC-H. [README](../README.md#performance)
shows a selection.

## How it was measured

Every operation is one line of code, which runs on its own in a new process, together with opening the
table that it uses. It is measured in three ways:

| Column | Code |
|---|---|
| DataFrame | Polars, `df = pl.read_parquet("fact.parquet")` and then `df.sort("price")` |
| LazyFrame | Polars, `df = pl.scan_parquet("fact.parquet")` and then `df.sort("price").collect()` |
| Peregrine | The same code as for DataFrame |

- **Memory** is the most that the process took on top of what it took before the first line, the median
  of three runs.
- **Time** is that of the fastest of three runs, with reading the file from the page cache and going
  through the whole result. The three ways take turns.
- **LazyFrame** uses the engine that Polars chooses by default, which is the streaming engine.
  Operations that write a file use `sink_parquet` and the like there. A dash means that a LazyFrame does
  not have the operation. A program has to call `collect()` for it, and then needs what it needs with a
  DataFrame.
- **Bold** marks where Peregrine takes more than the LazyFrame of Polars (more than 10% and 32 MB), or
  longer than either (more than 10% and 50 ms).
- **Memory saved** is what Peregrine takes less than Polars, and a **speed** of 2.0× means half the
  time. Both are medians over the operations of a group.
- `df` has 20 million rows and 8 columns, and takes 1.8 GB in memory. `dim` has 4 million rows, `types`
  20 million, `text` and `nested` 10 million each. [`datagen.py`](../acceptance/datagen.py) makes them
  up. Tables of less than 64 MB are read at once, and gain nothing.
- The whole programs are in [`queries.py`](../acceptance/queries.py) and
  [`tpch.py`](../acceptance/tpch.py). Most of them run unchanged as lazy queries if they scan the files.
  Those that look at a DataFrame in between were rewritten for that, in
  [`lazy_queries.py`](../acceptance/lazy_queries.py). "Peregrine, lazy" runs this code with Peregrine.
- The queries of TPC-H run on data of scale 2, with 12 million order lines. They are written for this
  comparison, so these are no official TPC-H results. "Failed" means that the system stopped the
  process, as it ran out of memory.
- This ran on a virtual machine with Linux, 4 cores of an Intel Xeon processor and 16 GB of RAM, in
  January 2027. [`acceptance/`](../acceptance/README.md#running) runs it again.

The results of all operations were compared as well. They are identical to the last bit, except for
sums of floats and what is computed from them (see
[Differences](differences.md)), and two that differ between two runs of Polars too:
`approx_quantile`, and the numbers that `cat.physical` returns.

## Results

<!-- results: start -->
<!-- results: end -->
