"""
DataFrames whose contents are not in memory yet.

`read_parquet` of large files returns a DataFrame that holds the opened files and
reads what an operation needs when it runs. Results look the same as if the files had
been read at once:

* The files are pinned: they keep their contents if they are deleted or overwritten
  later.
* Only operations that cannot fail are deferred. All others run at once, and their
  results are kept compressed if they are large.
* From the second time on that a deferred result is used, the columns that are needed
  are computed and kept, unless computing them again takes hardly longer than reading
  them. The columns of files are kept once reading them again has cost as much as
  reading the files.
* Anything that needs the contents themselves reads them into memory.
"""

from __future__ import annotations

import os
import sys
from threading import RLock
from typing import TYPE_CHECKING

import polars._plr as plr
import polars._reexport as pl
from polars import functions as F
from polars._utils.wrap import wrap_df, wrap_ldf
from polars.datatypes import Array, Boolean, Categorical, Date, Enum, Struct
from polars.exceptions import PolarsError

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from polars import DataFrame, DataType, LazyFrame, Schema, Series
    from polars._plr import PyDataFrame
    from polars._typing import JoinStrategy, MaintainOrderJoin

DEFAULT_MIN_MB = 64

# Once the program has read as much as `min_size` from smaller files, these are deferred
# too, from this size on. Together they can take much memory.
MIN_SMALL_SIZE = 4 * 1024 * 1024

# Few files are this much smaller than their contents.
MAX_COMPRESSION = 100

# Slices of a deferred result that run the plan, instead of storing the result.
MAX_SLICES = 4
MAX_SLICE_ROWS = 10_000

_in_use = False
_small_files_size = 0.0


def in_use() -> bool:
    """Whether plans must be checked for deferred DataFrames, as there are any."""
    return _in_use


def min_size() -> float:
    """Return the estimated size in memory, in bytes, from which data is deferred."""
    return float(os.environ.get("PEREGRINE_DEFER_MIN_MB", DEFAULT_MIN_MB)) * 1024 * 1024


class Deferred:
    """The contents of a DataFrame as a plan that has not run yet."""

    def __init__(
        self,
        plan: LazyFrame,
        height: int | None,
        computed_columns: list[str] | None,
        *,
        inputs: list[LazyFrame] | None = None,
        rechunk: bool = False,
    ) -> None:
        self._plan = plan
        self._height = height
        # The columns to compute if the others can stay where they are, in a file or in
        # memory. `None` if the rows are not the same as there.
        self._computed_columns = computed_columns
        # The plans that `plan` concatenates.
        self._inputs = inputs
        # Whether the columns have a single chunk once they are read.
        self._rechunk = rechunk
        self._schema: Schema | None = None
        self._contents: PyDataFrame | None = None
        self._is_used = False
        self._is_cheap: bool | None = None
        self._n_slices = 0
        self._lock = RLock()

    @property
    def schema(self) -> Schema:
        if self._schema is None:
            self._schema = self._plan.collect_schema()
        return self._schema

    @property
    def height(self) -> int:
        if self._height is None:
            # Counting the rows takes less memory than keeping them.
            self._height = run(self._plan.select(F.len())).item()
        return self._height

    def _size(self) -> float:
        """Return the size in memory, in bytes, without variable-size data."""
        return _row_width(self.schema) * self.height

    def contents(self) -> PyDataFrame:
        """Read or compute all contents and keep them in memory."""
        with self._lock:
            if self._contents is None:
                if self._computed_columns:
                    self._store_computed_columns()
                if self._contents is not None:
                    return self._contents
                if self._computed_columns is None:
                    self._contents = run(self._plan)._df
                else:
                    self._contents = _collect_in_memory(self._plan)._df
                if self._rechunk:
                    self._contents = self._contents.rechunk()
            return self._contents

    def _store_computed_columns(self) -> None:
        assert self._computed_columns is not None
        try:
            ldf = self._plan._ldf.store_computed_columns(self._computed_columns)
        except PolarsError:
            # Raises the usual error.
            self._contents = _run_for_error(self._plan)._df
        else:
            self._plan = wrap_ldf(ldf)
        self._computed_columns = []

    def is_cheap(self) -> bool:
        """
        Return whether running the plan takes hardly longer than reading its result.

        Then storing the result would only take memory. Rows that are filtered out have
        to be read too, so most of them have to be kept.
        """
        if self._is_cheap is None:
            source_height = self._plan._ldf.height_if_cheap()
            self._is_cheap = (
                source_height is not None and 2 * self.height >= source_height
            )
        return self._is_cheap

    def _derive(self) -> None:
        """Let the columns of the result be computed once, when they are needed."""
        self._plan = wrap_ldf(self._plan._ldf.into_derived(self._height))
        self._computed_columns = []

    def plan(self) -> LazyFrame:
        """
        Return the plan for an operation on the contents.

        A plan that runs only once is best run as a part of the operation, which then
        reads only what it needs. This cannot know what the program does next, so it
        does so for the first operation.
        """
        with self._lock:
            if self._contents is not None:
                return wrap_ldf(self._contents.lazy())
            if self._is_used:
                if self._computed_columns is None:
                    if not self.is_cheap():
                        self._derive()
                elif self._computed_columns:
                    self._store_computed_columns()
                    if self._contents is not None:
                        return wrap_ldf(self._contents.lazy())
            self._is_used = True
            return self._plan

    def concat_inputs(self) -> list[LazyFrame]:
        """Return plans whose rows one after another are the contents, like `plan`."""
        with self._lock:
            if self._inputs is None or self._is_used or self._contents is not None:
                return [self.plan()]
            self._is_used = True
            return self._inputs

    def rechunk(self) -> DataFrame:
        with self._lock:
            deferred = Deferred(
                self._plan,
                self._height,
                self._computed_columns,
                inputs=self._inputs,
                rechunk=True,
            )
            deferred._is_used = self._is_used
            if self._contents is not None:
                deferred._contents = self._contents.rechunk()
        return frame(deferred)

    def reusable_plan(self) -> LazyFrame:
        """Return a plan for the contents that can run many times, in any query."""
        with self._lock:
            if self._contents is None:
                if self._computed_columns:
                    self._store_computed_columns()
                elif self._computed_columns is None:
                    if self._height is not None and self._size() < min_size():
                        self.contents()
                    else:
                        self._derive()
            if self._contents is not None:
                return wrap_ldf(self._contents.lazy())
            return self._plan

    def slice(self, offset: int, length: int | None) -> DataFrame:
        with self._lock:
            plan = self._plan
            if self._contents is not None or self._computed_columns is None:
                self._n_slices += 1
                if (
                    self._contents is not None
                    or self._n_slices > MAX_SLICES
                    or length is None
                    or length > MAX_SLICE_ROWS
                ):
                    plan = self.plan()
        n_rows = self.height if length is None else length
        plan = plan.slice(offset, length)
        if n_rows * _row_width(self.schema) < min_size():
            return run(plan)
        return run_and_keep(plan)

    def column(self, name: str) -> Series:
        if name not in self.schema:
            # Raises the usual error.
            return pl.DataFrame(schema=self.schema).get_column(name)
        with self._lock:
            plan = self._plan
            if (
                self._contents is not None
                or self._computed_columns is None
                or name in self._computed_columns
            ):
                plan = self.plan()
        column = _collect_in_memory(plan.select(F.col(name))).to_series()
        return column.rechunk() if self._rechunk else column

    def tail(self, n: int) -> DataFrame:
        return self.slice(-n, n) if n else self.slice(0, 0)

    def preview(self, n_rows: int) -> DataFrame | None:
        """
        Return the rows that are needed to display this DataFrame with at most `n_rows`.

        The result has more rows than that, and is displayed in the same way except for
        its height. Returns `None` if the contents have to be read to display them.
        """
        n = n_rows // 2 + 1
        if n_rows < 0 or self.height <= 2 * n or self._contents is not None:
            return None
        if self._computed_columns is None and self._size() < min_size():
            return None
        return self.slice(0, n).vstack(self.tail(n))

    def as_str(self) -> str:
        n_rows = int(os.environ.get("POLARS_FMT_MAX_ROWS") or 10)
        if (preview := self.preview(n_rows)) is None:
            return self.contents().as_str()
        text = preview._df.as_str()
        width = f"{preview.width:_}"
        shown = f"shape: ({preview.height:_}, {width})"
        actual = f"shape: ({self.height:_}, {width})"
        if text.startswith(shown):
            return actual + text.removeprefix(shown)
        if text.endswith(shown):
            return text.removesuffix(shown) + actual
        return text


def frame(deferred: Deferred) -> DataFrame:
    """Return a DataFrame with the given contents."""
    global _in_use
    _in_use = True
    df = pl.DataFrame.__new__(pl.DataFrame)
    df._deferred = deferred
    return df


def _collect_in_memory(plan: LazyFrame) -> DataFrame:
    """Read stored columns, in the same way as a file that is not deferred."""
    from polars.lazyframe.engine_config import _eager_engine
    from polars.lazyframe.opt_flags import DEFAULT_QUERY_OPT_FLAGS

    return _eager_engine().collect(
        plan, optimizations=DEFAULT_QUERY_OPT_FLAGS, background=False
    )


def run(plan: LazyFrame) -> DataFrame:
    """Run an eager operation on deferred DataFrames, storing only its result."""
    from polars.lazyframe.engine_config import _eager_engine
    from polars.lazyframe.opt_flags import QueryOptFlags

    engine = _eager_engine()
    # The flags tell the engine that this plan is an eager operation.
    try:
        return engine.collect(
            plan, optimizations=QueryOptFlags._eager(), background=False
        )
    except PolarsError:
        return _run_for_error(plan)


def _run_for_error(plan: LazyFrame) -> DataFrame:
    """
    Raise the error of the engine for DataFrames in memory.

    This runs one operation at a time. The words can differ otherwise.
    """
    from polars.lazyframe.engine_config import _eager_engine
    from polars.lazyframe.opt_flags import QueryOptFlags

    flags = QueryOptFlags.none(projection_pushdown=True)
    return _eager_engine().collect(plan, optimizations=flags, background=False)


def run_and_keep(plan: LazyFrame) -> DataFrame:
    """Run an eager operation, and keep its result compressed if it is large."""
    try:
        return _collect_compressed(plan, min_size())
    except PolarsError:
        return _run_for_error(plan)


def _collect_compressed(plan: LazyFrame, min_bytes: float) -> DataFrame:
    contents, compressed = plan._ldf.collect_compressed(
        int(min(min_bytes, sys.maxsize))
    )
    if contents is not None:
        return wrap_df(contents)
    ldf, height = compressed
    return frame(Deferred(wrap_ldf(ldf), height, []))


def collect(plan: LazyFrame) -> DataFrame | None:
    """
    Return the result of an eager operation, deferred if possible.

    Returns `None` if the operation has no deferred input.
    """
    if (deferral := plan._ldf.deferral()) is None:
        return None
    height, can_defer, computed_columns = deferral
    if not can_defer and computed_columns is None:
        if (with_stored_input := plan._ldf.with_stored_input()) is not None:
            plan = wrap_ldf(with_stored_input)
            # A small input is in memory now.
            return run(plan) if (df := collect(plan)) is None else df
    deferred = Deferred(plan, height, computed_columns)
    if can_defer:
        return frame(deferred)
    if computed_columns:
        # Compute what changes and leave the other columns where they are.
        deferred._store_computed_columns()
        if deferred._contents is not None:
            return wrap_df(deferred._contents)
        if (deferral := deferred._plan._ldf.deferral()) is not None:
            deferred._height = deferral[0]
            return frame(deferred)
    return run_and_keep(deferred._plan)


def concat(dfs: Sequence[DataFrame], *, rechunk: bool = False) -> DataFrame | None:
    """
    Return the rows of the DataFrames one after another, deferred if possible.

    Returns `None` if the caller has to do this: there is no deferred DataFrame, or the
    schemas differ.
    """
    if not _in_use or all(df._deferred is None for df in dfs):
        return None
    schema = dfs[0].schema
    if any(df.schema != schema for df in dfs[1:]):
        return None
    inputs: list[LazyFrame] = []
    for df in dfs:
        if (deferred := df._deferred) is not None:
            inputs += deferred.concat_inputs()
        else:
            inputs.append(wrap_ldf(df._df.lazy()))
    plan = wrap_ldf(
        plr.concat_lf(
            inputs,
            rechunk=False,
            parallel=True,
            to_supertypes=False,
            maintain_order=True,
        )
    )
    if (deferral := plan._ldf.deferral()) is None:
        # All contents have been read by now.
        return None
    height, can_defer, _ = deferral
    if not can_defer:
        df = run_and_keep(plan)
        return df.rechunk() if rechunk else df
    return frame(
        Deferred(
            plan,
            height,
            None,
            inputs=inputs,
            rechunk=rechunk,
        )
    )


def join_order(
    left: DataFrame, right: DataFrame, how: JoinStrategy
) -> MaintainOrderJoin | None:
    """
    Return the row order of a join for which the caller did not choose one.

    The engine that runs deferred operations returns the rows in any order. The engine
    for other DataFrames has a fixed order. This is not documented, but programs can
    rely on it.
    """
    if left._deferred is None and right._deferred is None:
        return None
    if how in ("left", "cross"):
        return "left_right"
    if how == "right":
        return "right_left"
    if how in ("semi", "anti"):
        return "left"
    if how == "inner":
        return "left_right" if left.height >= right.height else "right_left"
    return None


def read_files(
    scan: LazyFrame, select: Callable[[LazyFrame], LazyFrame]
) -> DataFrame | None:
    """
    Return the contents of the files that a plan scans, deferred if they are large.

    Returns `None` if the caller has to read them, as they cannot be deferred or as an
    error has to be raised.

    Parameters
    ----------
    scan
        The scan of the files, without any operation on it.
    select
        Selects the columns to read.
    """
    global _small_files_size

    min_bytes = min_size()
    if min_bytes == float("inf"):
        return None
    try:
        # Do not spend time on small files.
        min_file_bytes = int(min(min_bytes, MIN_SMALL_SIZE) / MAX_COMPRESSION)
        if (pinned := scan._ldf.pin_files(min_file_bytes)) is None:
            return None
        ldf, file_bytes = pinned
        plan = select(wrap_ldf(ldf))
        deferral = plan._ldf.deferral()
        if deferral is None:
            return None
        height, can_defer, computed_columns = deferral
        if not can_defer or computed_columns != []:
            return None
        deferred = Deferred(plan, height, computed_columns)
        size = max(file_bytes, deferred._size())
    except Exception:
        # Reading the files raises the right error.
        return None
    if size < min_bytes and (size < MIN_SMALL_SIZE or _small_files_size < min_bytes):
        if size >= MIN_SMALL_SIZE:
            _small_files_size += size
        return select(scan)._collect_eager()
    return frame(deferred)


def read(plan: LazyFrame) -> DataFrame:
    """
    Read files at once, and keep their contents compressed if they are large.

    Reading a part of a text file takes as long as reading all of it, and this has to
    raise an error if any part of it is invalid.
    """
    df = _read_compressed(plan)
    return plan._collect_eager() if df is None else df


def _read_compressed(plan: LazyFrame) -> DataFrame | None:
    global _small_files_size

    min_bytes = min_size()
    if min_bytes == float("inf"):
        return None
    try:
        size = plan._ldf.source_size()
        if size is not None and size < min(min_bytes, MIN_SMALL_SIZE):
            return None
        if _small_files_size >= min_bytes:
            min_bytes = min(min_bytes, MIN_SMALL_SIZE)
        df = _collect_compressed(plan, min_bytes)
    except Exception:
        # Reading the files again raises the right error.
        return None
    if df._deferred is None:
        _small_files_size += df.estimated_size()
    return df


def _row_width(schema: Schema) -> float:
    """Return the bytes that a row takes in memory, without variable-size data."""
    return sum(_width(dtype) for dtype in schema.values())


def _width(dtype: DataType) -> float:
    if dtype == Boolean:
        return 1 / 8
    if dtype.is_numeric():
        # `Int8` to `Float64`, or `Decimal`.
        bits = "".join(c for c in type(dtype).__name__ if c.isdigit())
        return int(bits or 128) / 8
    if dtype == Date:
        return 4
    if dtype.is_temporal():
        return 8
    if isinstance(dtype, Struct):
        return sum(_width(field.dtype) for field in dtype.fields)
    if isinstance(dtype, Array):
        return dtype.size * _width(dtype.inner)
    if isinstance(dtype, (Categorical, Enum)):
        return 4
    return 16
