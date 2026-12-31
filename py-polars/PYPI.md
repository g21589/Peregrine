<img src="https://raw.githubusercontent.com/g21589/Peregrine/main/docs/logo/icon.png" width="128" height="128" alt="Icon: the head of a peregrine falcon, made of the columns of a table, with a cog as its eye.">

# Peregrine

A fork of [Polars](https://github.com/pola-rs/polars) that uses less memory on large data, with the
same Python API and the same results. It never writes intermediate data to disk.

```sh
pip install pereg
```

```python
import pereg as pl

pl.read_parquet("data.parquet").group_by("key").agg(pl.col("value").sum())
```

Existing Polars code runs on it after changing the import. This version is based on Polars 2.2.0
and passes its 35,000 tests, apart from three that check internals and one that checks the version.

## How much memory it saves

`pl.read_parquet` and similar functions do not load large files, and large results are kept
compressed. In a comparison with Polars 2.2.0 on Linux, 56 of 58 queries used at least 80% less
memory, most of them in less time. They read files with up to 20 million rows and compute at once,
without `scan_parquet`.

Programs that already use lazy queries on files save less, as Polars needs little memory for many
of them.

## Next to Polars

It does not need Polars and does not affect it. Both can be installed in the same environment and
used in the same program. To run a program or a package that imports `polars` without changing it,
import this first:

```python
import pereg.as_polars

import polars as pl  # Peregrine, in this program only.
```

## Versions

Peregrine has version numbers of its own. `pl.__polars_version__` is the version of Polars that it
is based on. The very first release still had the number of Polars, 2.2.0. It has been withdrawn, so
pip no longer installs it. Where it is installed already, `pip install "pereg<2"` replaces it.

## Platforms

Python 3.10 to 3.15 on Linux (x86-64 and ARM, glibc 2.17 or later) and Windows (x86-64). Processors
of the x86-64 kind need AVX2. There is no GPU engine, no Polars Cloud, and no 64-bit row index.

## More

The [repository](https://github.com/g21589/Peregrine) describes how it works, all
[differences from Polars](https://github.com/g21589/Peregrine#differences-from-polars), and how
results, memory and speed are checked. Report problems with this package
[there](https://github.com/g21589/Peregrine/issues), not to Polars.

Peregrine is an independent project, not affiliated with or endorsed by the makers of Polars. Most
of the code is theirs, under the MIT license.
