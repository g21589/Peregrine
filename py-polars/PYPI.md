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
| Read a Parquet file | 1,894 MB · 0.97 s | 1,889 MB · 0.95 s | **111 MB · 0.67 s** |
| Read a CSV file | 1,767 MB · 1.04 s | 1,770 MB · 1.05 s | **226 MB · 1.05 s** |
| Filter rows | 2,118 MB · 0.90 s | 364 MB · 0.61 s | **54 MB · 0.59 s** |
| Add a column | 2,045 MB · 1.10 s | 2,042 MB · 1.07 s | **156 MB · 0.80 s** |
| Group by, 500 groups | 3,355 MB · 0.77 s | 55 MB · 0.18 s | **36 MB · 0.20 s** |
| Group by, 5 million text keys | 4,489 MB · 2.66 s | 1,613 MB · 1.47 s | **225 MB · 1.06 s** |
| Median of each group | 3,359 MB · 1.04 s | 680 MB · 0.42 s | **96 MB · 0.29 s** |
| Join with 4 million rows | 3,568 MB · 2.62 s | 2,024 MB · 1.50 s | **225 MB · 1.27 s** |
| Sort | 4,692 MB · 3.46 s | 3,795 MB · 2.37 s | **438 MB · 2.36 s** |
| Remove duplicates | 4,461 MB · 2.51 s | 1,130 MB · 4.13 s | **189 MB · 1.35 s** |
| Window function | 2,150 MB · 1.01 s | 489 MB · 0.28 s | **87 MB · 0.29 s** |
| Moving average | 2,175 MB · 0.89 s | 188 MB · 0.18 s | **40 MB · 0.17 s** |
| Search text with a regular expression | 2,185 MB · 0.78 s | 119 MB · 0.23 s | **43 MB · 0.23 s** |
| Write a Parquet file | 1,899 MB · 2.53 s | 257 MB · 2.32 s | **70 MB · 2.24 s** |
| Convert to pandas | 4,754 MB · 1.19 s | – | **2,024 MB · 1.23 s** |

<!-- headlines: end -->

In the median of 797 operations, it takes 98% less memory than a `DataFrame` of Polars and 75% less
than a `LazyFrame`. It is 3.8 times as fast as the former and about as fast as the latter. A query that
joins many tables is still best written with a `LazyFrame`, which Peregrine has too.

[All results](https://github.com/g21589/Peregrine/blob/0.0.7/docs/benchmarks.md) lists about 800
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
- [Differences from Polars](https://github.com/g21589/Peregrine/blob/0.0.7/docs/differences.md)
- [Report a problem](https://github.com/g21589/Peregrine/issues), here and not to Polars

Peregrine is in beta. It is an independent project, not affiliated with or endorsed by the makers of
Polars. Most of the code is theirs, under the MIT license.
