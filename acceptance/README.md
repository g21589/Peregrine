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

Linux only, because the measurements come from `/proc`. The baseline needs Polars 2.2.0:

```sh
python -m venv .venv
.venv/bin/pip install -r acceptance/requirements.txt
```

Memory, speed and output. `peregrine` is the module to import from the candidate interpreter:

```sh
.venv/bin/python -m acceptance bench --candidate-python path/to/python --candidate-module peregrine
```

The default of 20 million rows needs about 8 GB of free RAM. Use `--rows` for a smaller
run, and name queries to run only those.

The Polars unit tests need its development requirements in both environments, from
`py-polars/requirements-dev.txt` at the tag `py-2.2.0`. They also install
`polars-runtime-64`, which Polars prefers over the default 32-bit runtime. Remove it, and
remove Polars itself from the environment of the candidate before installing Peregrine:

```sh
.venv/bin/pip uninstall polars-runtime-64  # in the baseline environment
pip uninstall polars polars-runtime-32 polars-runtime-64 polars-nanook  # in the candidate's
.venv/bin/python -m acceptance upstream --candidate-python path/to/python --candidate-module peregrine
```

Tests of the harness itself:

```sh
.venv/bin/python -m pytest acceptance/tests
```
