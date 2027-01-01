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
* A program that takes many small slices, as when it goes through the rows, gets slices
  that read a column when it is used, together with the next rows of that column. If it
  takes them all over the place, the contents are read into memory.
* Anything that needs the contents themselves reads them into memory.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from threading import RLock
from typing import TYPE_CHECKING, Any, Literal

import pereg._plr as plr
import pereg._reexport as pl
from pereg import functions as F
from pereg import selectors as cs
from pereg._dependencies import _check_for_numpy
from pereg._dependencies import numpy as np
from pereg._utils.environment import get_option, resolve_memory_compression
from pereg._utils.parse.expr import (
    parse_into_list_of_expressions_require_selectors,
    parse_list_into_selector,
)
from pereg._utils.reduce_balanced import reduce_balanced
from pereg._utils.wrap import wrap_df, wrap_expr, wrap_ldf, wrap_s
from pereg.datatypes import (
    Array,
    Boolean,
    Categorical,
    Date,
    Enum,
    Int64,
    Null,
    Object,
    String,
    Struct,
    UInt8,
    UInt16,
)
from pereg.exceptions import ComputeError, PolarsError
from pereg.meta import get_index_type
from pereg.selectors import expand_selector

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Iterator

    from pereg import DataFrame, DataType, Expr, LazyFrame, Schema, Series
    from pereg._plr import PyDataFrame, PyLazyFrame
    from pereg._typing import (
        EngineType,
        IntoExpr,
        JoinStrategy,
        MaintainOrderJoin,
        MemoryCompression,
        PolarsIntegerType,
        UniqueKeepStrategy,
    )

DEFAULT_MIN_MB = 64

# Once the program has read as much as `min_size` from smaller files, these are deferred
# too, from this size on. Together they can take much memory.
MIN_SMALL_SIZE = 4 * 1024 * 1024

# Few files are this much smaller than their contents.
MAX_COMPRESSION = 100

# Slices of a deferred result that run the plan, instead of storing the result.
MAX_SLICES = 4
MAX_SLICE_ROWS = 10_000

# After that, slices of up to half this size in bytes, without variable-size data, are a
# `Part`. The rows are divided into windows of this size.
WINDOW_SIZE = 32 * 1024 * 1024
# Slices that are not in the window of the last one or next to it, before all contents
# are kept.
MAX_JUMPS = 32

# The engine holds this many rows at a time to reverse them.
REVERSED_ROWS = 500_000

# How often rows are gathered from anywhere in the contents before these are kept.
MAX_GATHERS = 2

# The most columns that `to_dummies` computes one value at a time.
MAX_DUMMIES = 1000

# A pivot computes its cells first if there are fewer than this for each row. It looks
# at so many rows to find out.
MAX_CELLS = 0.1
MAX_SAMPLE_ROWS = 100_000
PIVOT_FUNCTIONS = ("first", "last", "sum", "min", "max", "mean", "median", "len")

# How often a column is read before it is kept in memory. Only loops do this often.
MAX_COLUMN_READS = 16

# Up to this size, in bytes without variable-size data, a group is a `Part`: its columns
# are read as a whole when they are used.
MAX_PART_SIZE = 32 * 1024 * 1024

# Names of temporary columns. Errors can show the first, which `GroupBy` uses too.
ROW_INDEX = "__POLARS_GB_ROW_INDEX"
POSITION = "__POLARS_GB_POSITION"

_in_use = False
_small_files_size = 0.0


def in_use() -> bool:
    """Whether plans must be checked for deferred DataFrames, as there are any."""
    return _in_use


def min_size() -> float:
    """Return the estimated size in memory, in bytes, from which data is deferred."""
    return float(os.environ.get("PEREG_DEFER_MIN_MB", DEFAULT_MIN_MB)) * 1024 * 1024


def result_min_bytes(policy: MemoryCompression | None = None) -> int:
    """Size threshold for retained results, independent of deferring file reads."""
    policy = resolve_memory_compression(policy)
    if policy == "always":
        return 0
    if policy == "never":
        return sys.maxsize
    return int(min(min_size(), sys.maxsize))


class Deferred:
    """The contents of a DataFrame as a plan that has not run yet."""

    def __init__(
        self,
        plan: LazyFrame,
        height: int | None,
        computed_columns: list[str] | None,
        *,
        inputs: list[tuple[LazyFrame, int | None]] | None = None,
        rechunk: bool = False,
        is_small: bool = False,
    ) -> None:
        self._plan = plan
        self._height = height
        # The columns to compute if the others can stay where they are, in a file or in
        # memory. `None` if the rows are not the same as there.
        self._computed_columns = computed_columns
        # The plans that `plan` concatenates, with their heights if these are known.
        self._inputs = inputs
        # Whether the columns have a single chunk once they are read.
        self._rechunk = rechunk
        # Whether this is a file that is small enough to keep in memory. A program that
        # uses it once needs not read all columns.
        self._is_small = is_small
        self._schema: Schema | None = None
        self._contents: PyDataFrame | None = None
        self._is_used = False
        self._is_cheap: bool | None = None
        self._estimated_size: int | None = None
        self._n_slices = 0
        self._n_small_slices = 0
        self._n_jumps = 0
        self._n_gathers = 0
        # The number of the window that the last small slice was in.
        self._window: int | None = None
        # The plan that small slices are parts of.
        self._parts: LazyFrame | None = None
        # How often each column was read, and the columns that are kept.
        self._n_reads: dict[str, int] = {}
        self._columns: dict[str, Series] = {}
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
                    contents = run(self._plan)._df
                else:
                    contents = _collect_in_memory(self._plan)._df
                if self._rechunk:
                    contents = contents.rechunk()
                else:
                    # See `match_chunks`.
                    self._plan._ldf.match_all_chunks(contents)
                self._contents = contents
                self._parts = None
                self._columns.clear()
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
            heights = [
                (plan._ldf.height_if_cheap(), height)
                for plan, height in self._inputs or [(self._plan, self._height)]
            ]
            if any(source_height is None for source_height, _ in heights):
                self._is_cheap = False
            else:
                if self._inputs is None:
                    # Counting the rows can take long, so do it only if it matters.
                    heights = [(heights[0][0], self.height)]
                self._is_cheap = all(
                    height is not None and 2 * height >= source_height
                    for source_height, height in heights
                )
        return self._is_cheap

    def _derive(self) -> None:
        """Let the columns of the result be computed once, when they are needed."""
        self._plan = wrap_ldf(self._plan._ldf.into_derived(self._height))
        self._computed_columns = []
        self._inputs = None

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
                if self._is_small:
                    return wrap_ldf(self.contents().lazy())
                if self._computed_columns is None:
                    if not self.is_cheap():
                        self._derive()
                elif self._computed_columns:
                    self._store_computed_columns()
                    if self._contents is not None:
                        return wrap_ldf(self._contents.lazy())
            self._is_used = True
            return self._plan

    def concat_inputs(self) -> list[tuple[LazyFrame, int | None]]:
        """
        Return plans whose rows one after another are the contents, like `plan`.

        Also returns the height of each plan, if it is known.
        """
        with self._lock:
            if self._inputs is None or self._is_used or self._contents is not None:
                return [(self.plan(), self._height)]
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
            if (part := self._small_slice(offset, length)) is not None:
                return part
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
        # Finding out the height can take as long as the operation.
        if offset < 0 and offset >= -self.height:
            offset += self.height
        part = self._slice_inputs(offset, n_rows) if plan is self._plan else None
        plan = plan.slice(offset, length) if part is None else part
        if n_rows * _row_width(self.schema) < min_size():
            return run(plan)
        if (
            part is None
            and self._contents is None
            and 0 <= offset < self.height
            and (self.height <= 2 * n_rows or self._reads_file())
        ):
            # Storing these rows would take about as much memory as this DataFrame, or
            # take longer than to read them from the file.
            return frame(Deferred(plan, min(n_rows, self.height - offset), None))
        return run_and_keep(plan)

    def _reads_file(self) -> bool:
        """Return whether these are the rows of a file, and no others are in memory."""
        return self._computed_columns is not None and not self._plan._ldf.holds_rows()

    def _slice_inputs(self, offset: int, length: int) -> LazyFrame | None:
        """Return a plan that reads only the concatenated inputs with these rows."""
        if self._inputs is None or self._contents is not None:
            return None
        start = offset + self.height if offset < 0 else offset
        end = min(start + length, self.height)
        start = max(start, 0)
        parts = []
        first = 0
        for plan, height in self._inputs:
            if height is None:
                return None
            last = first + height
            if start < last and first < end:
                n_before = max(start - first, 0)
                n_rows = min(end, last) - first - n_before
                parts.append(plan if n_rows == height else plan.slice(n_before, n_rows))
            first = last
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else _concat_plans(parts)

    def _small_slice(self, offset: int, length: int | None) -> DataFrame | None:
        """Return a slice that is not read yet if the program has taken many of them."""
        if self._contents is not None or length is None:
            return None
        n_rows = int(WINDOW_SIZE / max(_row_width(self.schema), 1))
        if length > n_rows // 2:
            return None
        self._n_small_slices += 1
        if self._n_small_slices <= MAX_SLICES:
            return None
        start = offset if offset >= 0 else self.height + offset
        stop = min(start + length, self.height)
        start = max(start, 0)
        if start >= stop:
            return None
        window = start // n_rows
        if self._window is not None and abs(self._window - window) > 1:
            self._n_jumps += 1
            if self._n_jumps > MAX_JUMPS:
                return wrap_df(self.contents()).slice(start, stop - start)
        self._window = window
        if (parts := self.in_parts()) is None:
            return None
        return frame(Part(parts, self.schema, start, stop - start, self._plan))

    def in_parts(self) -> LazyFrame | None:
        """
        Return the plan that a `Part` of the contents reads.

        Returns `None` if the contents are in memory.
        """
        with self._lock:
            if self._parts is None:
                plan = self.reusable_plan()
                if self._contents is not None:
                    return None
                self._parts = wrap_ldf(plan._ldf.in_parts(self.height))
            return self._parts

    def estimated_size(self) -> int:
        """Return the size of the contents in memory, reading a few rows at a time."""
        with self._lock:
            if self._estimated_size is None:
                plan = self.reusable_plan()
                if self._contents is not None:
                    return self._contents.estimated_size()
                self._estimated_size = (
                    sum(
                        self._read_column(name).estimated_size() for name in self.schema
                    )
                    if self._rechunk or self.height == 0
                    else plan._ldf.estimated_size()
                )
            return self._estimated_size

    def column(self, name: str) -> Series:
        if name not in self.schema:
            # Raises the usual error.
            return pl.DataFrame(schema=self.schema).get_column(name)
        with self._lock:
            if (column := self._columns.get(name)) is not None:
                return column.clone()
            n_reads = self._n_reads[name] = self._n_reads.get(name, 0) + 1
            column = self._read_column(name)
            if n_reads >= MAX_COLUMN_READS and self._contents is None:
                self._columns[name] = column.clone()
            return column

    def plan_for(self, names: Sequence[str]) -> LazyFrame:
        """Return the plan for an operation that only needs these columns."""
        with self._lock:
            if (
                self._contents is None
                and self._computed_columns is not None
                and not any(name in self._computed_columns for name in names)
                and not (self._is_small and self._is_used)
            ):
                if self._is_small:
                    self._is_used = True
                return self._plan
            return self.plan()

    def _read_column(self, name: str) -> Series:
        # `F.col` takes some names for patterns.
        column_of = cs.by_name(name)
        plan = self.plan_for([name]).select(column_of)
        is_stored = self._contents is not None or (
            self._computed_columns is not None and name not in self._computed_columns
        )
        column = match_chunks((_collect_in_memory if is_stored else run)(plan), plan)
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
        if self._computed_columns is None:
            if self._size() < min_size():
                return None
            with self._lock:
                if self._computed_columns is None and not self.is_cheap():
                    # Finding the last rows takes as long as computing all.
                    self._derive()
        return self.slice(0, n).vstack(self.tail(n))

    def as_str(self) -> str:
        n_rows = int(get_option("POLARS_FMT_MAX_ROWS") or 10)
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


class Part(Deferred):
    """
    Some rows of a deferred DataFrame, such as a group.

    A column is read when it is used. It is kept until the program uses another part of
    the same DataFrame, so that many parts do not take memory.

    `source` is a plan with the same rows as `whole` for operations that read many
    parts, if there is a better one.
    """

    def __init__(
        self,
        whole: LazyFrame,
        schema: Schema,
        offset: int,
        length: int,
        source: LazyFrame | None = None,
    ) -> None:
        super().__init__(whole, length, None)
        self._schema = schema
        self._whole = whole._ldf
        self._source = whole if source is None else source
        self._rows = (offset, length)

    @property
    def _plan(self) -> LazyFrame:
        return wrap_ldf(self._whole.part(*self._rows))

    @_plan.setter
    def _plan(self, plan: LazyFrame) -> None:
        pass

    @property
    def _contents(self) -> PyDataFrame:
        return self._whole.read_part(self._rows, self._rows, None, copy=False)

    @_contents.setter
    def _contents(self, contents: PyDataFrame | None) -> None:
        # There is nothing to keep.
        pass

    def contents(self) -> PyDataFrame:
        return self._contents

    def plan(self) -> LazyFrame:
        return self._plan

    def reusable_plan(self) -> LazyFrame:
        return self._plan

    def plan_for(self, names: Sequence[str]) -> LazyFrame:  # noqa: ARG002
        return self._plan

    def concat_inputs(self) -> list[tuple[LazyFrame, int | None]]:
        # The result is not a part, so it can only read the rows time and again.
        offset, length = self._rows
        return [(self._source.slice(offset, length), length)]

    def with_next(self, other: Part) -> Part | None:
        """Return the rows of both parts if the other one follows this one."""
        offset, length = self._rows
        next_offset, next_length = other._rows
        if self._whole is not other._whole or offset + length != next_offset:
            return None
        whole = wrap_ldf(self._whole)
        length += next_length
        return Part(whole, self.schema, offset, length, self._source)

    def column(self, name: str) -> Series:
        if name not in self.schema:
            # Raises the usual error.
            return pl.DataFrame(schema=self.schema).get_column(name)
        df = self._whole.read_part(self._rows, self._rows, name, copy=False)
        return wrap_s(df.to_series(0))

    def slice(self, offset: int, length: int | None) -> DataFrame:
        first, height = self._rows
        start = offset if offset >= 0 else height + offset
        stop = height if length is None else min(start + length, height)
        start = min(max(start, 0), height)
        rows = (first + start, max(stop - start, 0))
        # A program that keeps a few rows of each part does not keep the others.
        return wrap_df(self._whole.read_part(self._rows, rows, None, copy=True))

    def rechunk(self) -> DataFrame:
        # Every column has one chunk.
        return frame(self)


def frame(deferred: Deferred) -> DataFrame:
    """Return a DataFrame with the given contents."""
    global _in_use
    _in_use = True
    df = pl.DataFrame.__new__(pl.DataFrame)
    df._deferred = deferred
    return df


def _collect_in_memory(plan: LazyFrame) -> DataFrame:
    """Read stored columns, in the same way as a file that is not deferred."""
    from pereg.lazyframe.engine_config import _eager_engine
    from pereg.lazyframe.opt_flags import DEFAULT_QUERY_OPT_FLAGS

    return _eager_engine()._collect_in_memory(plan, DEFAULT_QUERY_OPT_FLAGS)


def run(plan: LazyFrame) -> DataFrame:
    """Run an eager operation on deferred DataFrames, storing only its result."""
    from pereg.lazyframe.engine_config import _eager_engine
    from pereg.lazyframe.opt_flags import QueryOptFlags

    engine = _eager_engine()
    # The flags tell the engine that this plan is an eager operation.
    try:
        return engine._collect_in_memory(plan, QueryOptFlags._eager())
    except PolarsError:
        return _run_for_error(plan)


def _run_for_error(plan: LazyFrame) -> DataFrame:
    """
    Raise the error of the engine for DataFrames in memory.

    This runs one operation at a time, on all rows. The words can differ otherwise.
    """
    from pereg.lazyframe.engine_config import _eager_engine
    from pereg.lazyframe.opt_flags import QueryOptFlags

    engine = _eager_engine()
    flags = QueryOptFlags.none(projection_pushdown=True)
    try:
        ldf = plan._ldf.with_input_in_memory()
    except PolarsError:
        ldf = None
    if ldf is not None:
        engine._collect_in_memory(wrap_ldf(ldf), flags)
    return engine._collect_in_memory(plan, flags)


def match_chunks(result: DataFrame, plan: LazyFrame) -> Series:
    """
    Return the only column of a result, in the same chunks as in Polars.

    Later operations add floats one chunk after another, and round after each addition.
    """
    return wrap_s(plan._ldf.match_chunks(result._df.to_series(0)))


def run_and_keep(plan: LazyFrame, policy: MemoryCompression | None = None) -> DataFrame:
    """Run an eager operation and apply the storage policy to its result."""
    min_bytes = result_min_bytes(policy)
    try:
        return _collect_compressed(plan, min_bytes)
    except PolarsError:
        return _run_for_error(plan)


def collect_query(
    ldf: PyLazyFrame, engine: EngineType, *, call_functions: bool = True
) -> DataFrame:
    """
    Return the result of a query of the user, which is kept compressed if large.

    A function on a whole DataFrame at the end of the query gets one that is deferred,
    unless `call_functions` is not set.
    """
    from pereg import _deferred_functions

    if (
        call_functions
        and (df := _deferred_functions.call_on_frame(ldf, engine)) is not None
    ):
        return df
    return _collected(ldf.collect_query(engine, result_min_bytes()))


def _collect_compressed(plan: LazyFrame, min_bytes: float) -> DataFrame:
    return _collected(plan._ldf.collect_compressed(int(min(min_bytes, sys.maxsize))))


def _collected(
    result: tuple[PyDataFrame | None, tuple[PyLazyFrame, int] | None],
) -> DataFrame:
    contents, compressed = result
    if contents is not None:
        return wrap_df(contents)
    ldf, height = compressed
    return frame(Deferred(wrap_ldf(ldf), height, []))


def with_parts_in_memory(plan: LazyFrame) -> LazyFrame:
    """Read the groups that an eager operation needs, so that it runs as in Polars."""
    if not _in_use or (ldf := plan._ldf.with_parts_in_memory()) is None:
        return plan
    return wrap_ldf(ldf)


def collect_eager(plan: LazyFrame) -> DataFrame | None:
    """
    Return the result of an eager operation in a way that takes less memory.

    Returns `None` if the caller has to run it.
    """
    if _in_use and (df := collect(plan)) is not None:
        return df
    if not _is_large_operation(plan):
        return None
    # This runs at once, so that the input need not stay in memory.
    try:
        return _collect_compressed(plan, result_min_bytes())
    except Exception:
        # The caller raises the usual error.
        return None


def _is_large_operation(plan: LazyFrame) -> bool:
    """Return whether an operation on DataFrames in memory can have a large result."""
    min_bytes = min_size()
    return min_bytes != float("inf") and plan._ldf.copies_large_frame(int(min_bytes))


def collect(plan: LazyFrame) -> DataFrame | None:
    """
    Return the result of an eager operation, deferred if possible.

    Returns `None` if the operation has no deferred input.
    """
    if (deferral := plan._ldf.deferral()) is None:
        return None
    height, can_defer, computed_columns = deferral
    if can_defer and height is None:
        try:
            with_computed_predicate = plan._ldf.with_computed_predicate()
        except PolarsError:
            pass
        else:
            if with_computed_predicate is not None:
                return collect(wrap_ldf(with_computed_predicate))
    if not can_defer:
        from pereg import _deferred_functions

        try:
            if (df := _deferred_functions.call(plan)) is not None:
                return df
            simpler = (
                plan._ldf.with_streamable_functions()
                or plan._ldf.with_computed_scalars()
                or plan._ldf.with_distinct_rows()
                or plan._ldf.with_computed_predicate()
                or plan._ldf.with_distinct_top_k()
                or plan._ldf.with_simpler_rows()
                or plan._ldf.with_verified_operation()
            )
            if simpler is not None:
                simpler = wrap_ldf(simpler)
                return run(simpler) if (df := collect(simpler)) is None else df
        except PolarsError:
            # Running the plan as it is raises the usual error.
            pass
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


def _concat_plans(plans: list[LazyFrame]) -> LazyFrame:
    return wrap_ldf(
        plr.concat_lf(
            plans,
            rechunk=False,
            parallel=True,
            to_supertypes=False,
            maintain_order=True,
        )
    )


def concat(dfs: Sequence[DataFrame], *, rechunk: bool = False) -> DataFrame | None:
    """
    Return the rows of the DataFrames one after another, deferred if possible.

    Returns `None` if the caller has to do this: there is no deferred DataFrame, or the
    schemas differ.
    """
    if not _in_use or all(df._deferred is None for df in dfs):
        return None
    whole = {
        df._deferred._whole if isinstance(df._deferred, Part) else None for df in dfs
    }
    if len(whole) > 1 or None in whole:
        schema = dfs[0].schema
        if any(df.schema != schema for df in dfs[1:]):
            return None
    inputs: list[tuple[LazyFrame, int | None]] = []
    part: Part | None = None
    for df in dfs:
        last, part = part, None
        if isinstance(deferred := df._deferred, Part):
            if last is not None and (part := last.with_next(deferred)) is not None:
                inputs.pop()
            else:
                part = deferred
            inputs += part.concat_inputs()
        elif deferred is not None:
            inputs += deferred.concat_inputs()
        else:
            inputs.append((wrap_ldf(df._df.lazy()), df.height))
    plan = _concat_plans([plan for plan, _ in inputs])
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


def concat_diagonal(
    dfs: Sequence[DataFrame], *, rechunk: bool = False
) -> DataFrame | None:
    """
    Return the rows of the DataFrames one after another, with the columns of all.

    Returns `None` if the caller has to do this, see `concat`.
    """
    if not _in_use or all(df._deferred is None for df in dfs):
        return None
    schema: dict[str, DataType] = {}
    for df in dfs:
        for name, dtype in df.schema.items():
            if schema.setdefault(name, dtype) != dtype:
                return None
    return concat(
        [
            df.select(
                _column(name) if name in df.schema else F.lit(None, dtype).alias(name)
                for name, dtype in schema.items()
            )
            if df.columns
            else pl.DataFrame(schema=schema)
            for df in dfs
        ],
        rechunk=rechunk,
    )


def concat_horizontal(dfs: Sequence[DataFrame]) -> DataFrame | None:
    """
    Return the columns of the DataFrames next to each other, deferred if possible.

    Returns `None` if the caller has to do this: there is no deferred DataFrame, or this
    fails.
    """
    if not _in_use or all(df._deferred is None for df in dfs):
        return None
    names = [name for df in dfs for name in df.columns]
    if len(set(names)) < len(names) or len({df.height for df in dfs}) > 1:
        return None
    plans = [
        wrap_ldf(df._df.lazy())
        if df._deferred is None
        else df._deferred.reusable_plan()
        for df in dfs
        if df.columns
    ]
    return collect(
        wrap_ldf(plr.concat_lf_horizontal(plans, parallel=True, strict=True))
    )


def shift(df: DataFrame, n: int) -> DataFrame | None:
    """
    Shift the rows of a deferred DataFrame.

    Returns `None` if the caller has to do this.
    """
    if (
        (deferred := df._deferred) is None
        or deferred._contents is not None
        or not isinstance(n, int)
        or not 0 < abs(n) < df.height
        # `clear` can fail for these.
        or any(_is_pattern(name) for name in df.columns)
    ):
        return None
    nulls = df.clear(abs(n))
    if n > 0:
        return concat([nulls, df.slice(0, df.height - n)], rechunk=True)
    return concat([df.slice(-n), nulls], rechunk=True)


def reverse(df: DataFrame) -> DataFrame | None:
    """
    Reverse the rows of a deferred DataFrame.

    Returns `None` if the caller has to do this.
    """
    if (deferred := df._deferred) is None or deferred._contents is not None:
        return None
    if not df.columns or df.is_empty():
        return None
    plan = deferred.reusable_plan()
    # The engine reverses all rows that it gets at once.
    end = df.height
    parts = []
    for length in reversed(plan._ldf.block_lengths(df.height, REVERSED_ROWS)):
        end -= length
        parts.append((plan.slice(end, length).reverse(), length))
    plan = _concat_plans([part for part, _ in parts])
    return frame(Deferred(plan, df.height, None, inputs=[*parts]))


def merge_sorted(dfs: Sequence[DataFrame], key: str) -> DataFrame | None:
    """
    Merge DataFrames that are sorted by a column.

    Rows with the same key are in the order of the DataFrames.

    Returns `None` if the caller has to do this.
    """
    if (
        any(df.schema != dfs[0].schema for df in dfs)
        or (dtype := dfs[0].schema.get(key)) is None
        or not (dtype.is_numeric() or dtype.is_temporal())
    ):
        return None
    is_float = dtype.is_float()
    is_deferred = [
        df._deferred is not None and df._deferred._contents is None for df in dfs
    ]
    if not any(is_deferred) and not (
        is_float and sum(df._df.estimated_size() for df in dfs) >= min_size()
    ):
        # The caller does not read these in parts.
        return None
    plans = []
    heights = []
    for i, df in enumerate(dfs):
        deferred = df._deferred
        if is_deferred[i] and deferred._plan._ldf.height_if_cheap() is None:  # type: ignore[union-attr]
            # This would have to run twice.
            if not is_float:
                return None
            is_deferred[i] = False
        if is_deferred[i]:
            plans.append(deferred._plan)  # type: ignore[union-attr]
            heights.append(deferred._height)  # type: ignore[union-attr]
        else:
            plans.append(wrap_ldf(df._df.lazy()))
            heights.append(df.height)
    for plan in plans:
        keys = _column(key)
        has_nan = keys.is_nan().any() if is_float else F.lit(False)
        in_order = keys.is_sorted() & (keys.null_count() == 0)
        has_nan, in_order = run(plan.select(a=has_nan, b=in_order)).row(0)
        if has_nan:
            return _merge_sorted_in_memory(dfs, key)
        if not in_order:
            return None
    if not any(is_deferred):
        return None
    plans = [
        df._deferred.plan() if is_deferred[i] else plan  # type: ignore[union-attr]
        for i, (plan, df) in enumerate(zip(plans, dfs, strict=True))
    ]
    plan = reduce_balanced(
        lambda x, y: x.merge_sorted(y, key, maintain_order=True), plans
    )
    height = None if None in heights else sum(heights)
    return frame(Deferred(plan, height, None))


def _merge_sorted_in_memory(dfs: Sequence[DataFrame], key: str) -> DataFrame:
    """
    Merge DataFrames with the in-memory engine.

    NaN is neither smaller nor larger than other keys there. For the streaming engine it
    is the largest one, and the order of the rows depends on how it reads them.
    """
    from pereg.lazyframe.opt_flags import QueryOptFlags

    plan = reduce_balanced(
        lambda x, y: x.merge_sorted(y, key), [wrap_ldf(df._df.lazy()) for df in dfs]
    )
    return plan.collect(engine="in-memory", optimizations=QueryOptFlags._eager())


def equals(df: DataFrame, other: DataFrame, *, null_equal: bool) -> bool | None:
    """
    Compare two DataFrames, of which one is deferred, without reading them as a whole.

    Returns `None` if the caller has to do this.
    """
    if all(
        d._deferred is None or d._deferred._contents is not None for d in (df, other)
    ):
        return None
    if df.columns != other.columns or df.height != other.height:
        return False
    if not df.columns or df.is_empty():
        return True
    if df.schema != other.schema or any(
        dtype.is_nested() or dtype == Object for dtype in df.dtypes
    ):
        # Reads one column at a time.
        return all(
            df.get_column(name).equals(other.get_column(name), null_equal=null_equal)
            for name in df.columns
        )
    plans = []
    for i, d in enumerate((df, other)):
        plan = d.lazy() if d._deferred is None else d._deferred.reusable_plan()
        names = {name: f"{j}_{i}" for j, name in enumerate(d.columns)}
        plans.append(plan.rename(names))
    pairs = [(F.col(f"{j}_0"), F.col(f"{j}_1")) for j in range(df.width)]
    are_equal = [
        a.eq_missing(b) if null_equal else (a == b).fill_null(False) for a, b in pairs
    ]
    rows = F.concat(plans, how="horizontal")
    return run(rows.select(F.all_horizontal(are_equal).all())).item()


def can_add(df: DataFrame, columns: Sequence[Series]) -> bool:
    """
    Return whether these can become new columns of a deferred DataFrame.

    If not, the caller adds them to its contents, which can fail.
    """
    names = {s.name for s in columns}
    return (
        df._deferred is not None
        and len(names) == len(columns)
        and names.isdisjoint(df.columns)
        and all(s.len() == df.height and s.dtype != Object for s in columns)
    )


def gather(df: DataFrame, indices: Series) -> DataFrame | None:
    """
    Return the rows at the given indices.

    Returns `None` if the caller has to do this, as `df` is not deferred, as an index is
    not valid, or as the program does this many times.
    """
    if (
        (deferred := df._deferred) is None
        or deferred._contents is not None
        or indices.is_empty()
        or indices.null_count() > 0
        or indices.max() >= df.height  # type: ignore[operator]
    ):
        return None
    deferred._n_gathers += 1
    if deferred._n_gathers > MAX_GATHERS:
        return None
    if not df.columns:
        return None
    min_bytes = result_min_bytes()
    if min_bytes == sys.maxsize:
        return None
    plan = deferred.reusable_plan()._ldf
    try:
        return _collected(plan.gather_rows(indices._s, df.height, min_bytes))
    except PolarsError:
        # The caller raises the usual error.
        return None


def gather_any(
    df: DataFrame,
    indices: int | Sequence[int] | IntoExpr | Series | np.ndarray[Any, Any],
) -> DataFrame | None:
    """
    Return the rows for `DataFrame.gather`.

    Returns `None` if the caller has to do this, see `gather`.
    """
    if df._deferred is None or df._deferred._contents is not None:
        return None
    from pereg._utils.getitem import (
        _convert_np_ndarray_to_indices,
        _convert_series_to_indices,
    )

    try:
        if isinstance(indices, (str, pl.Expr)):
            indices = df._lazy().select(indices)._collect_eager().to_series()
        if isinstance(indices, pl.Series):
            if indices.null_count() > 0 or any(indices.flags.values()):
                # The flags also say if columns of the result are sorted.
                return None
            rows = _convert_series_to_indices(indices, df.height)
        elif isinstance(indices, Sequence):
            rows = _convert_series_to_indices(
                pl.Series("", indices, dtype=Int64), df.height
            )
        elif _check_for_numpy(indices) and isinstance(indices, np.ndarray):
            rows = _convert_np_ndarray_to_indices(indices, df.height)
        else:
            return None
    except Exception:
        # The caller raises the usual error.
        return None
    return gather(df, rows)


def sample(
    df: DataFrame, take: Callable[[PyDataFrame], PyDataFrame]
) -> DataFrame | None:
    """
    Return a sample of the rows, given a function that takes a sample.

    Returns `None` if the caller has to do this.
    """
    if df._deferred is None or df._deferred._contents is not None:
        return None
    # Which rows are taken does not depend on their values.
    dtype = get_index_type()
    rows = F.int_range(0, df.height, dtype=dtype, eager=True).to_frame()
    return gather(df, wrap_df(take(rows._df)).to_series())


def sort_by_group(
    df: DataFrame,
    keys: Sequence[Expr],
    columns: Sequence[str] | None = None,
    *,
    keep_flags: Literal["never", "of sorted groups", "always"] = "never",
) -> tuple[DataFrame, DataFrame] | None:
    """
    Sort a deferred DataFrame by group, in the order of the first row of each group.

    This finds out where the rows of each group are, and leaves the columns where they
    are until they are used. Also returns the keys of the groups, with their number of
    rows as the last column. The other DataFrame has all columns if none are given.
    Returns `None` if the caller has to find the groups.

    Depending on `keep_flags`, columns that are flagged as sorted are so in each group.
    Polars takes slices if the groups are next to each other, which it knows if the only
    key is flagged.
    """
    if (
        (deferred := df._deferred) is None
        or deferred._contents is not None
        or not keys
        or any(key.meta.has_multiple_outputs() for key in keys)
    ):
        return None
    plan = deferred.reusable_plan()
    if deferred._contents is not None:
        # It is a small one.
        return None
    rows = plan.with_row_index(ROW_INDEX)
    first_row = F.col(ROW_INDEX).min().alias(POSITION)
    try:
        groups = run(
            rows.group_by(keys).agg(first_row, F.len().alias(ROW_INDEX)).sort(POSITION)
        )
        groups = groups.select(*groups.columns[: len(keys)], ROW_INDEX, POSITION)
        number = F.int_range(0, F.len(), dtype=_type_of_numbers(groups.height))
        order = groups.lazy().with_columns(number.alias(ROW_INDEX))
        if any(dtype.is_nested() or dtype == Null for dtype in groups.dtypes):
            names = [POSITION]
            rows = rows.select(first_row.over(keys))
            order = order.select(POSITION, ROW_INDEX)
        else:
            names = [f"{POSITION}_{i}" for i in range(len(keys))]
            rows = rows.select(
                key.alias(name) for key, name in zip(keys, names, strict=True)
            )
            order = order.drop(POSITION)
            order = order.rename(dict(zip(groups.columns, names, strict=False)))
        numbers = rows.join(
            order, on=names, how="left", nulls_equal=True, maintain_order="left"
        ).select(ROW_INDEX)
        lengths = groups.to_series(-2)
        keeps_flags = keep_flags == "always" or (
            keep_flags == "of sorted groups"
            and len(keys) == 1
            and not (groups.dtypes[0].is_nested() or groups.dtypes[0] == Boolean)
            and plan._ldf.is_flagged_as_sorted(groups.columns[0])
        )
        if columns is not None:
            plan = plan.select(cs.by_name(columns))
        ldf = plan._ldf.in_order_of_groups(numbers._ldf, lengths._s, keeps_flags)
    except PolarsError:
        # The caller raises the usual error.
        return None
    return frame(Deferred(wrap_ldf(ldf), df.height, [])), groups.drop(POSITION)


def _type_of_numbers(n: int) -> PolarsIntegerType:
    """Return the smallest type for the numbers up to `n`."""
    if n < 2**8:
        return UInt8
    return UInt16 if n < 2**16 else get_index_type()


def map_groups(
    df: DataFrame, by: Sequence[str], function: Callable[[DataFrame], DataFrame]
) -> DataFrame | None:
    """
    Apply a function to each group of a deferred DataFrame, and concatenate the results.

    Returns `None` if the caller has to do this.
    """
    if any(_is_pattern(name) for name in by):
        return None
    groups = sort_by_group(
        df, [F.col(name) for name in by], keep_flags="of sorted groups"
    )
    if groups is None:
        return None
    rows, keys = groups
    if keys.is_empty():
        return None
    results: list[DataFrame] = []
    small: list[DataFrame] = []
    size = 0
    for part in parts(rows, keys.to_series(-1)):
        try:
            result = function(part)
        except Exception as exc:
            msg = f"UDF failed: {exc}"
            raise ComputeError(msg) from None
        if not isinstance(result, pl.DataFrame):
            msg = f"failed to extract DataFrame from UDF return value: {result!r}"
            raise ComputeError(msg)
        small.append(result)
        size += result.estimated_size()
        if size >= min_size():
            results.append(run_and_keep(wrap_ldf(_stack_groups(small)._df.lazy())))
            small, size = [], 0
    if small:
        results.append(_stack_groups(small))
    if any(result.schema != results[0].schema for result in results):
        _stack_groups([result.clear() for result in results])
    return F.concat(results)


def _stack_groups(dfs: list[DataFrame]) -> DataFrame:
    """Concatenate results of `GroupBy.map_groups`, with the same errors as there."""
    groups = pl.DataFrame({"": range(len(dfs))})
    next_df = iter(dfs).__next__
    return wrap_df(groups._df.group_by_map_groups([""], lambda _: next_df(), True))


def parts(df: DataFrame, lengths: Series) -> Iterator[DataFrame]:
    """Divide the rows of a DataFrame from `sort_by_group` into groups."""
    assert df._deferred is not None
    plan = df._deferred._plan
    return _parts(plan, plan, df.schema, lengths)


def _parts(
    plan: LazyFrame, source: LazyFrame, schema: Schema, lengths: Iterable[int]
) -> Iterator[DataFrame]:
    max_rows = MAX_PART_SIZE / max(_row_width(schema), 1)
    offset = 0
    for length in lengths:
        if length <= max_rows:
            yield frame(Part(plan, schema, offset, length, source))
        else:
            yield frame(Deferred(source.slice(offset, length), length, None))
        offset += length


def iter_slices(df: DataFrame, n_rows: int) -> Iterator[DataFrame] | None:
    """
    Divide the rows of a deferred DataFrame into slices with `n_rows` rows.

    The columns of a slice are read when they are used. Returns `None` if the caller has
    to do this.
    """
    if (
        (deferred := df._deferred) is None
        or isinstance(deferred, Part)
        or deferred._contents is not None
        or not isinstance(n_rows, int)
        or not 0 < n_rows < df.height
        or not df.columns
        or (plan := deferred.in_parts()) is None
    ):
        return None
    height = df.height
    offsets = range(0, height, n_rows)
    lengths = (min(n_rows, height - offset) for offset in offsets)
    parts = _parts(plan, deferred._plan, df.schema, lengths)

    def slices() -> Iterator[DataFrame]:
        for offset in offsets:
            # The program may change the DataFrame in place on the way.
            if df._deferred is deferred:
                yield next(parts)
            else:
                yield df.slice(offset, n_rows)

    return slices()


def _distinct_rows(
    df: DataFrame,
    subset: IntoExpr | Collection[IntoExpr] | None,
    keep: UniqueKeepStrategy,
) -> tuple[int, Series | None] | None:
    """
    Find the rows that `unique` keeps.

    Returns their number and a mask, or no mask if these are all rows. Returns `None` if
    the caller has to find them.
    """
    if (deferred := df._deferred) is None or deferred._contents is not None:
        return None
    keys = None
    if subset is not None:
        parsed = parse_into_list_of_expressions_require_selectors(subset)
        keys = [wrap_expr(e) for e in parsed]
        if not all(e.meta.is_column_selection() for e in keys):
            return None
    try:
        # This can read the keys twice.
        deferred._is_used = True
        plan = deferred.plan()
        if keys is not None:
            plan = plan.select(keys)
        names = plan.collect_schema().names()
        rows = plan._ldf.distinct_rows(names, keep, df.height)
    except PolarsError:
        # The caller raises the usual error.
        return None
    if rows is None:
        return None
    count, mask = rows
    return count, None if mask is None else wrap_s(mask)


def _distinct_keys(
    df: DataFrame, keep: UniqueKeepStrategy, *, maintain_order: bool
) -> DataFrame | None:
    """
    Return the rows that are left without duplicates if these are not too many.

    Returns `None` if the caller has to find them.
    """
    if (deferred := df._deferred) is None or deferred._contents is not None:
        return None
    try:
        if deferred._plan._ldf.height_if_cheap() is None:
            # This can read all rows twice.
            deferred._is_used = True
            plan = deferred.plan()
        else:
            plan = deferred._plan
            deferred._is_used = True
        result = plan._ldf.with_distinct_keys(keep, maintain_order, deferred._height)
    except PolarsError:
        # The caller raises the usual error.
        return None
    return None if result is None else run_and_keep(wrap_ldf(result))


def unique(
    df: DataFrame,
    subset: IntoExpr | Collection[IntoExpr] | None,
    keep: UniqueKeepStrategy,
    *,
    maintain_order: bool,
) -> DataFrame | None:
    """
    Drop duplicate rows of a deferred DataFrame, storing only which rows are kept.

    Returns `None` if the caller has to do this.
    """
    if (
        subset is None
        and (result := _distinct_keys(df, keep, maintain_order=maintain_order))
        is not None
    ):
        return result
    if (rows := _distinct_rows(df, subset, keep)) is None:
        return None
    count, mask = rows
    if mask is None:
        return df.rechunk()
    result = df.with_columns(mask.alias(ROW_INDEX)).filter(ROW_INDEX).drop(ROW_INDEX)
    if (deferred := result._deferred) is None:
        return result
    deferred._height = count
    if deferred._size() < min_size():
        return run(deferred._plan)
    return result


def n_unique(
    df: DataFrame, subset: IntoExpr | Collection[IntoExpr] | None
) -> int | None:
    """
    Count the unique rows of a deferred DataFrame.

    Returns `None` if the caller has to do this.
    """
    rows = _distinct_rows(df, subset, "any")
    return None if rows is None else rows[0]


def is_unique(df: DataFrame) -> Series | None:
    """
    Return which rows of a deferred DataFrame have no duplicate.

    Returns `None` if the caller has to do this.
    """
    if (rows := _distinct_rows(df, None, "none")) is None:
        return None
    _, mask = rows
    if mask is None:
        return F.repeat(True, df.height, dtype=Boolean, eager=True).alias("")
    return mask


def pivot_cells(
    df: DataFrame,
    on: Any,
    index: Any,
    values: Any,
    aggregate_function: Any,
) -> tuple[DataFrame, list[str], list[str], list[str], Literal["first", "sum"]] | None:
    """
    Aggregate the values of each cell of a pivot.

    Polars computes every column of a pivot from all rows. Afterwards, there is at most
    one row for each cell, so that few rows are left. Returns the remaining arguments of
    the pivot too, or `None` if the caller has to pivot `df`.
    """
    if (
        (deferred := df._deferred) is None
        or deferred._contents is not None
        or not (aggregate_function is None or isinstance(aggregate_function, str))
        or aggregate_function not in (None, *PIVOT_FUNCTIONS)
        or (index is None and values is None)
    ):
        return None
    try:
        on = _names(df, on)
        index = None if index is None else _names(df, index)
        values = None if values is None else _names(df, values)
        if index is None:
            index = [name for name in df.columns if name not in {*on, *values}]
        if values is None:
            values = [name for name in df.columns if name not in {*on, *index}]
        keys = [*index, *on]
        names = [*keys, *values]
        if len(set(names)) < len(names) or not (on and index and values):
            return None
        # This takes longer if there are many cells. Their number follows from how often
        # the first rows share one, if these are like the others.
        n_rows = min(df.height, MAX_SAMPLE_ROWS)
        n_cells = df.head(n_rows).select(keys).n_unique()
        if n_cells * n_rows > (n_rows - n_cells) * df.height * MAX_CELLS:
            return None
        rows = deferred.plan().with_row_index(ROW_INDEX)
        value, function = cs.by_name(values), aggregate_function or "first"
        cells = run_and_keep(
            rows.group_by(cs.by_name(keys, require_all=True))
            .agg(
                getattr(value, function)(),
                F.col(ROW_INDEX).min(),
                F.len().alias(POSITION),
            )
            .sort(ROW_INDEX)
            .drop(ROW_INDEX)
        )
        if aggregate_function is None and cells[POSITION].max() > 1:
            return None
    except Exception:
        # Pivoting the rows raises the usual error.
        return None
    # A cell without rows has no value, but a sum and a number of rows.
    is_sum = aggregate_function in ("sum", "len")
    return cells.select(names), on, index, values, "sum" if is_sum else "first"


def _is_pattern(name: str) -> bool:
    """Return whether `F.col` takes the name of a column for that of others too."""
    return name == "*" or (name.startswith("^") and name.endswith("$"))


def _column(name: str) -> Expr:
    """Return the column with this name, whatever it is."""
    return cs.by_name(name).as_expr().alias(name) if _is_pattern(name) else F.col(name)


def _names(df: DataFrame, columns: Any) -> list[str]:
    selector = parse_list_into_selector(columns)
    return list(expand_selector(df, selector))


def unpivot(
    df: DataFrame,
    on: Sequence[str] | None,
    index: Sequence[str],
    schema: Schema,
) -> DataFrame | None:
    """
    Unpivot a deferred DataFrame, without storing the result, which has this schema.

    Returns `None` if the caller has to do this.
    """
    if (deferred := df._deferred) is None or deferred._contents is not None:
        return None
    if on is None:
        on = [name for name in df.columns if name not in index]
    *names, variable, value = schema
    dtype = schema[value]
    if (
        not on
        or names != list(index)
        or any(
            df.schema[name] != dtype
            and not (df.schema[name].is_numeric() and dtype.is_numeric())
            for name in on
        )
    ):
        return None
    plan = deferred.reusable_plan()
    plans = [
        plan.select(
            *map(_column, index),
            F.lit(name, dtype=String).alias(variable),
            (
                _column(name) if df.schema[name] == dtype else _column(name).cast(dtype)
            ).alias(value),
        )
        for name in on
    ]
    return collect(_concat_plans(plans))


def to_dummies(
    df: DataFrame,
    columns: Sequence[str],
    to_dummies: Callable[[DataFrame], DataFrame],
) -> DataFrame | None:
    """
    Encode columns as dummy variables, given a function that does this in memory.

    Returns `None` if the caller has to do this.
    """
    if (
        (deferred := df._deferred) is None
        or deferred._contents is not None
        or not all(isinstance(name, str) for name in columns)
    ):
        return None
    exprs = []
    for name, dtype in df.schema.items():
        if name not in columns:
            exprs.append(_column(name))
            continue
        if not (dtype.is_integer() or dtype in (Boolean, Date, String)):
            return None
        # Every value has a column. These are the same for the rows without duplicates.
        column = _column(name)
        values = run(
            deferred.reusable_plan().select(column).unique(maintain_order=True)
        )
        if len(exprs) + values.height > MAX_DUMMIES:
            return None
        for dummies in to_dummies(values):
            value = F.lit(values.item(dummies.arg_max(), 0), dtype=dtype)
            is_value = column.eq_missing(value)
            exprs.append(is_value.cast(UInt8).alias(dummies.name))
    if not exprs or len({expr.meta.output_name() for expr in exprs}) < len(exprs):
        return None
    return df.select(exprs)


def join_order(
    left: DataFrame, right: DataFrame, how: JoinStrategy
) -> MaintainOrderJoin | None:
    """
    Return the row order of a join for which the caller did not choose one.

    The engine that runs deferred operations, and those on large DataFrames, returns the
    rows in any order. The engine for other DataFrames has a fixed order. This is not
    documented, but programs can rely on it.

    The order of an inner join depends on which DataFrame has more rows, see
    :func:`in_order_of_longer`.
    """
    if how == "cross":
        # The result can be large even if the DataFrames are not.
        return "left_right"
    if all(df._deferred is None and not _is_large(df) for df in (left, right)):
        return None
    if how == "right":
        return "right_left"
    if how in ("semi", "anti"):
        return "left"
    if how in ("left", "inner"):
        return "left_right"
    return None


def in_order_of_longer(joined: LazyFrame, left: DataFrame, right: DataFrame) -> None:
    """
    Let an inner join return its rows in the order of the DataFrame that has more.

    If it is not known which one that is, it is found out once the order of the rows
    turns out to matter.
    """
    heights = [
        df.height if df._deferred is None else df._deferred._height
        for df in (left, right)
    ]
    joined._ldf = joined._ldf.in_order_of_longer_input(*heights)


def has_sortable_keys(dfs: Sequence[DataFrame], keys: Sequence[str]) -> bool:
    """Return whether an input is deferred, and all have keys of simple types."""

    def is_simple(dtype: DataType | None) -> bool:
        return dtype is not None and (
            dtype.is_numeric() or dtype.is_temporal() or dtype == String
        )

    return any(df._deferred is not None for df in dfs) and all(
        is_simple(df.schema.get(key)) for df in dfs for key in keys
    )


def with_stored_inputs(
    left: DataFrame, right: DataFrame
) -> tuple[DataFrame, DataFrame]:
    """
    Return the inputs of a cross join in a form that lets the join wait, if it is large.

    Its result is then computed when it is used, instead of being kept.
    """
    if _is_plain(left) and _is_plain(right):
        size = left._df.estimated_size() * right.height
        size += right._df.estimated_size() * left.height
        if size >= min_size() and resolve_memory_compression() != "never":
            left = _collect_compressed(left.lazy(), 0)
            right = _collect_compressed(right.lazy(), 0)
    return left, right


def _is_plain(df: DataFrame) -> bool:
    return df._deferred is None and Object not in df.schema.values()


def _is_large(df: DataFrame) -> bool:
    """Return whether the results of operations on this DataFrame are compressed."""
    return df._df.estimated_size() >= min_size()


def _has_rows(df: DataFrame, n: int) -> bool:
    """Return whether there are at least so many rows, without counting all of them."""
    if (deferred := df._deferred) is None or deferred._height is not None:
        return df.height >= n
    n_rows: int = run(deferred._plan.head(n).select(F.len())).item()
    if n_rows < n:
        deferred._height = n_rows
    return n_rows >= n


def read_files(
    scan: LazyFrame,
    select: Callable[[LazyFrame], LazyFrame],
    policy: MemoryCompression | None = None,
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
    policy
        How to store the result and any columns cached on repeated reads.
    """
    global _small_files_size

    policy = resolve_memory_compression(policy)
    min_bytes = min_size()
    if min_bytes == float("inf"):
        return None
    try:
        # Do not spend time on small files.
        min_file_bytes = int(min(min_bytes, MIN_SMALL_SIZE) / MAX_COMPRESSION)
        pinned = scan._ldf.pin_files(min_file_bytes, cache_columns=policy != "never")
        if pinned is None:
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
        if size < MIN_SMALL_SIZE or policy != "auto":
            return _read_now(select(scan), policy)
        _small_files_size += size
        deferred._is_small = True
    return frame(deferred)


def _read_now(plan: LazyFrame, policy: MemoryCompression) -> DataFrame:
    if policy == "always":
        return run_and_keep(plan, policy)
    if policy == "never":
        return _collect_in_memory(plan)
    # A per-read "auto" must not inherit a different global policy on fallback.
    if resolve_memory_compression() != "auto":
        return run_and_keep(plan, policy)
    return plan._collect_eager()


def read(plan: LazyFrame, policy: MemoryCompression | None = None) -> DataFrame:
    """
    Read files at once, and keep their contents compressed if they are large.

    Reading a part of a text file takes as long as reading all of it, and this has to
    raise an error if any part of it is invalid.
    """
    policy = resolve_memory_compression(policy)
    if policy == "auto":
        df = _read_compressed(plan)
        if df is not None:
            return df
    return _read_now(plan, policy)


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
