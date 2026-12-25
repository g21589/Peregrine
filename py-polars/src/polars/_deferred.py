"""
DataFrames whose contents are not in memory yet.

`read_parquet` of a large file returns a DataFrame that holds the opened file and reads
what an operation needs when it runs. Results look the same as if the file had been read
at once:

* The file is pinned: it keeps its contents if it is deleted or overwritten later.
* Only operations that cannot fail are deferred. All others run at once.
* From the second time on that a deferred result is used, the columns that are needed
  are computed and kept in memory. The columns of a file are kept once reading them
  again has cost as much as reading the file.
* Anything that needs the contents themselves reads them into memory.
"""

from __future__ import annotations

import os
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Any

import polars._reexport as pl
from polars import functions as F
from polars._plr import PyPinnedFile
from polars._utils.various import normalize_filepath
from polars._utils.wrap import wrap_ldf
from polars.datatypes import Array, Boolean, Categorical, Date, Enum, Struct
from polars.exceptions import PolarsError

if TYPE_CHECKING:
    from collections.abc import Callable

    from polars import DataFrame, DataType, LazyFrame, Schema, Series
    from polars._plr import PyDataFrame
    from polars._typing import JoinStrategy, MaintainOrderJoin

DEFAULT_MIN_MB = 64

# Slices of a deferred result that run the plan, instead of storing the result.
MAX_SLICES = 4
MAX_SLICE_ROWS = 10_000

_in_use = False


def in_use() -> bool:
    """Whether plans must be checked for deferred DataFrames, as there are any."""
    return _in_use


def min_size() -> float:
    """Return the estimated size in memory, in bytes, from which files are deferred."""
    return float(os.environ.get("PEREGRINE_DEFER_MIN_MB", DEFAULT_MIN_MB)) * 1024 * 1024


class Deferred:
    """The contents of a DataFrame as a plan that has not run yet."""

    def __init__(
        self,
        plan: LazyFrame,
        height: int | None,
        computed_columns: list[str] | None,
        *,
        reads_only_files: bool,
    ) -> None:
        self._plan = plan
        self._height = height
        # The columns to compute if the others can stay where they are, in a file or in
        # memory. `None` if the rows are not the same as there.
        self._computed_columns = computed_columns
        self._reads_only_files = reads_only_files
        self._schema: Schema | None = None
        self._contents: PyDataFrame | None = None
        self._is_used = False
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

    def contents(self) -> PyDataFrame:
        """Read or compute all contents and keep them in memory."""
        with self._lock:
            if self._contents is None:
                if self._computed_columns:
                    self._store_computed_columns()
                if self._computed_columns is None:
                    self._contents = run(self._plan)._df
                else:
                    self._contents = _collect_in_memory(self._plan)._df
            return self._contents

    def _store_computed_columns(self) -> None:
        computed = run(self._plan.select(self._computed_columns))
        self._plan = wrap_ldf(self._plan._ldf.with_computed_columns(computed._df))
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
                    self._plan = wrap_ldf(self._plan._ldf.into_derived(self._height))
                    self._computed_columns = []
                    self._reads_only_files = False
                elif self._computed_columns:
                    self._store_computed_columns()
            self._is_used = True
            return self._plan

    def reusable_plan(self) -> LazyFrame:
        """Return a plan for the contents that can run many times, in any query."""
        with self._lock:
            if self._contents is None and self._computed_columns:
                self._store_computed_columns()
            if self._computed_columns is None or not self._reads_only_files:
                self.contents()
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
        return run(plan.slice(offset, length))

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
        return _collect_in_memory(plan.select(F.col(name))).to_series()

    def tail(self, n: int) -> DataFrame:
        return self.slice(-n, n) if n else self.slice(0, 0)

    def preview(self, n_rows: int) -> DataFrame | None:
        """
        Return the rows that are needed to display this DataFrame with at most `n_rows`.

        The result has more rows than that, and is displayed in the same way except for
        its height. Returns `None` if the contents have to be read to display them.
        """
        n = n_rows // 2 + 1
        if self._computed_columns is None or n_rows < 0 or self.height <= 2 * n:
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
        pass
    # Raise the error of the engine for DataFrames in memory, running one operation at a
    # time. The words can differ otherwise.
    flags = QueryOptFlags.none(projection_pushdown=True)
    return engine.collect(plan, optimizations=flags, background=False)


def collect(plan: LazyFrame) -> DataFrame | None:
    """
    Return the result of an eager operation, deferred if possible.

    Returns `None` if the operation has no deferred input.
    """
    if (deferral := plan._ldf.deferral()) is None:
        return None
    height, can_defer, computed_columns, reads_only_files = deferral
    deferred = Deferred(
        plan, height, computed_columns, reads_only_files=reads_only_files
    )
    if can_defer:
        return frame(deferred)
    if computed_columns:
        # Compute what changes and leave the other columns where they are.
        deferred._store_computed_columns()
        if (deferral := deferred._plan._ldf.deferral()) is not None:
            deferred._height = deferral[0]
            return frame(deferred)
    return run(deferred._plan)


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


def read_file(
    source: Any, scan: Callable[[Any], LazyFrame], *, glob: bool
) -> DataFrame | None:
    """
    Return the deferred contents of a file.

    Returns `None` if the caller has to read it: it is small or not a local file.

    Parameters
    ----------
    source
        The source as passed by the user.
    scan
        Returns the plan that reads a source.
    glob
        Whether the source can be a glob pattern.
    """
    if not isinstance(source, (str, Path)):
        return None
    path = normalize_filepath(source, check_not_directory=False)
    if "://" in path or (glob and any(c in path for c in "*?[")):
        return None
    try:
        file_size = Path(path).stat().st_size
        # Do not spend time on small files. Few files are this much smaller than their
        # contents.
        if not Path(path).is_file() or file_size * 100 < min_size():
            return None
        plan = scan(PyPinnedFile(path))
        deferral = plan._ldf.deferral()
        if deferral is None:
            return None
        height, can_defer, computed_columns, _ = deferral
        deferred = Deferred(plan, height, computed_columns, reads_only_files=True)
        size = max(file_size, _row_width(deferred.schema) * (height or 0))
    except Exception:
        # Reading the file raises the right error.
        return None
    if not can_defer or computed_columns != [] or size < min_size():
        return None
    return frame(deferred)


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
