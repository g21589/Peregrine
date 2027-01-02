<img src="https://raw.githubusercontent.com/g21589/Peregrine/main/docs/logo/icon.png" width="128" height="128" alt="Icon: the head of a peregrine falcon, made of the columns of a table, with a cog as its eye.">

# Peregrine

**The DataFrames of Polars, in a fraction of the memory**

Peregrine is a DataFrame library for Python, for tables that are large compared with the memory of
your computer. It is a fork of [Polars](https://github.com/pola-rs/polars) with the same API and the
same results. Change one import, and a program that loads whole tables needs a fraction of the
memory, without being rewritten. It writes no temporary files to disk.

```sh
pip install pereg
```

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

## Compared with Polars

Peak memory and time of one operation on a Parquet file with 20 million rows (10 million in the CSV
file and the table of texts). Peregrine runs the code for the `DataFrame`, unchanged:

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

In the median of 797 operations, it takes 97% less memory than a `DataFrame` of Polars and 75% less
than a `LazyFrame`. It is 3.9 times as fast as the former and a little faster than the latter. A query that
joins many tables is still best written with a `LazyFrame`, which Peregrine has too.

[All results](https://github.com/g21589/Peregrine/blob/0.0.9/docs/benchmarks.md) lists about 800
operations, also those in which Polars is as good or better.

## Next to Polars

Peregrine does not need Polars and does not affect it. Both can be installed in the same environment
and used in the same program. To run a program or a package that imports `polars` without changing it,
import this first:

```python
import pereg.as_polars

import polars as pl  # Peregrine, in this program only.
```

## Compatibility

- This version has the API of Polars 2.2.0. Of the more than 35,000 tests that Polars passes, it passes
  all but 18. Twelve of these expect an error where Peregrine returns a result, and the others look at
  internal plans, at the version or for another package.
- A `LazyFrame` also has the methods and operators that Polars only has for a `DataFrame`, such as
  `sample`, `transpose`, `write_csv` and `lf["price"]`.
- Python 3.10 to 3.15 on Linux (x86-64 and ARM64, glibc 2.17 or later) and Windows (x86-64).
  Processors of the x86-64 kind need AVX2.
- There is no GPU engine, no Polars Cloud, and no 64-bit row index.
- Peregrine has version numbers of its own. `pl.__polars_version__` is the version of Polars that it is
  based on. If version 2.2.0 of this package is installed, which has been withdrawn,
  `pip install "pereg<2"` replaces it.

## More

- [Documentation](https://github.com/g21589/Peregrine#documentation)
- [Differences from Polars](https://github.com/g21589/Peregrine/blob/0.0.9/docs/differences.md)
- [Report a problem](https://github.com/g21589/Peregrine/issues), here and not to Polars

Peregrine is in beta. It is an independent project, not affiliated with or endorsed by the makers of
Polars. Most of the code is theirs, under the MIT license.
