# Development

## Building

Needs Rust and [maturin](https://www.maturin.rs). In a virtual environment:

```sh
cd py-polars
maturin develop --release
```

The memory-saving parts are in [`polars-ooc`](../crates/polars-ooc) (compression),
[`polars-stream`](../crates/polars-stream) (sorts, joins and groups) and
[`deferred.rs`](../crates/polars-lazy/src/frame/deferred.rs) (DataFrames that have not been read).

## Testing

[`acceptance/`](../acceptance/README.md) defines what Peregrine has to achieve compared with Polars:
memory, speed, output and compatibility. It contains the tools that check this and that write the
tables in [Benchmarks](benchmarks.md).

[CI](https://github.com/g21589/Peregrine/actions/workflows/ci.yml) checks every pull request. If it
changes the package, this builds the wheels, runs the tests of Polars with them, and keeps them with
the run.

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

To release a version:

1. Change it in `py-polars/pyproject.toml`, in a pull request. PyPI does not take a version twice. Its
   page there is [`PYPI.md`](../py-polars/PYPI.md), which cannot be changed afterwards.
2. Start [Publish](https://github.com/g21589/Peregrine/actions/workflows/publish.yml) on `main` with
   `release`, or push the tag: `git tag 0.0.9 && git push origin 0.0.9`.

This builds and tests the wheels, installs them on every version of Python, tags the commit, uploads
the wheels to PyPI, installs them again from there, and adds them to a
[release on GitHub](https://github.com/g21589/Peregrine/releases). Without `release`, it only builds
and tests, on any branch. The wheels have the Cargo profile `dist-release`, which optimizes all crates
together. Those of CI have `fast-release`, which is built faster, but is slower. Measure the
benchmarks with the former.

Until December 2026 the package was called `peregrine-df`, and `peregrine` in programs. Run
`pip uninstall peregrine-df peregrine-runtime` if you have it.
