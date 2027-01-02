# Acceptance criteria

Peregrine is accepted when it beats these limits against Polars 2.2.0 on the same machine.

| | Limit |
|---|---|
| Memory, eager queries | median peak at most 20% of eager Polars |
| Memory, lazy queries | median peak at most 105% of lazy Polars, which already streams, plus 32 MB for noise |
| Speed | fastest run at most 110% of the fastest Polars run, plus 50 ms for noise |
| Output | bit-identical values, types, column order and documented row order |
| External storage | at most 1 MB written, tmpfs included |
| Compatibility | passes every Polars unit test that Polars passes in the same environment, except those in `KNOWN_DIFFERENCES` |

Three details affect how to read the results:

- **Unused results.** After each query, the benchmark writes the whole result out, in order,
  and discards the bytes. Peregrine can put off work until a result is used, and this makes
  it count.
- **Float sums.** Polars adds floats in parallel, so two runs of Polars itself can differ in
  the last bits. Queries marked `float_sum` may differ by a relative 1e-12, and the report
  then says `float noise`. All other queries must be bit-identical.
- **Large results.** A query that returns most of its input has to hold that result. The
  "Most possible" column shows the saving if nothing but the uncompressed result took
  memory. Where it is below 80%, the result has to be compressed or put off.

## Running

This runs on Linux and Windows. The baseline needs Polars 2.2.0:

```sh
python -m venv .venv
.venv/bin/pip install -r acceptance/requirements.txt
```

Memory, speed and output. `pereg` is the module to import from the candidate interpreter:

```sh
.venv/bin/python -m acceptance bench --candidate-python path/to/python --candidate-module pereg
```

The default of 20 million rows needs about 8 GB of free RAM. Use `--rows` for a smaller
run, and name queries to run only those. With `--lazy`, each query also runs with a `LazyFrame`, if it
can be written with one: the same code, which scans the files instead of reading them, or that in
[`lazy_queries.py`](lazy_queries.py). This only measures them, and does not change what the candidate
has to achieve.

Every operation of the API on its own, about 800 lines of code. This takes more than two hours. If it
stops, `--resume` leaves out what the report has already:

```sh
.venv/bin/python -m acceptance bench --candidate-python path/to/python --operations \
  --out operations.json --resume
```

`--no-compare` leaves out the comparison of the results, which takes about a third of the time. Use it
only if the results of this engine have been compared before.

[`operations.py`](operations.py) lists them, and those that are left out, with the reason. A test
fails if a method or function of Polars is in neither list. Here, the results are only compared in
the first of the runs. This writes the tables in the [README](../README.md) and in
[Benchmarks](../docs/benchmarks.md) from the reports of `--out`, which need `--lazy`:

```sh
.venv/bin/python -m acceptance.tables operations.json queries.json tpch.json
```

The 22 queries of the TPC-H benchmark stand in for programs that join many tables. They run on
data from [tpchgen-cli](https://pypi.org/project/tpchgen-cli/), here with 12 million order lines.
Polars needs more than 15 GB of RAM for two of them:

```sh
.venv/bin/tpchgen-cli parquet -s 2 --output-dir .acceptance/tpch-2
.venv/bin/python -m acceptance bench --candidate-python path/to/python --tpch .acceptance/tpch-2
```

They are written from scratch for this comparison, so these are no official TPC-H results.

Memory and speed of each format and algorithm for data that is kept compressed in memory, with the
same tables. This runs the Peregrine of the interpreter that starts it:

```sh
path/to/python -m acceptance.memory_formats .acceptance/tpch-2
```

Everything that can follow a `group_by`, on small data with many special cases: nulls, NaN and
infinities, equal values, empty and constant groups, sorted keys and values, and all data types:

```sh
.venv/bin/python -m acceptance group-by --candidate-python path/to/python --candidate-module pereg
```

This runs about 8,400 cases for each source of the DataFrame, once with the default settings and
once with the data divided into many small parts. Each result has to be identical to that of Polars,
except that floats may be rounded differently if they come from sums. About 1,500 of the cases
compare the order of groups and distinct values too, where Polars always returns the same.
`acceptance/exact_statistics.py` computes 73 statistics of each group, 42 of them quantiles, a
second time from their definitions, in exact arithmetic, so that an error of Polars itself would be
noticed too.

The Polars unit tests need its development requirements in both environments. This script creates
two in the current directory, `baseline` with Polars and `candidate` with Peregrine. The latter does
not contain Polars, so a test fails if Peregrine imports it. The candidate runs the same tests, in a
copy that `acceptance/rename.py` changed to import `pereg`:

```sh
acceptance/environments.sh 3.13 path/to/pereg.whl
baseline/bin/python -m acceptance upstream --candidate-python candidate/bin/python
```

Tests of the harness itself:

```sh
.venv/bin/python -m pytest acceptance/tests
```
