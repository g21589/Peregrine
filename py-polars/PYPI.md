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

Peak memory and time of one operation on a Parquet file with 20 million rows. Peregrine runs the code
for the `DataFrame`, unchanged:

@@TABLE@@

@@BELOW@@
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
  all but six, which look at internal plans, at the version or for another package.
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
