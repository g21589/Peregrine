"""
Operations on whole deferred DataFrames that need each row only once.

These go through the contents one block of rows, or one column, after another, so that
the contents are never in memory as a whole. All of them return `None` if the caller has
to read the contents, as these are in memory already or as the result could differ.

The functions that read files are the counterpart: what they read arrives in blocks and
is kept compressed.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

import pereg._reexport as pl
from pereg import _deferred, _deferred_series
from pereg import functions as F
from pereg._dependencies import numpy as np
from pereg._dependencies import pandas as pd
from pereg._utils.wrap import wrap_df, wrap_s
from pereg.datatypes import (
    Boolean,
    Categorical,
    Datetime,
    Decimal,
    Enum,
    Float16,
    Int64,
    Int128,
    Null,
    Object,
    String,
    UInt128,
)
from pereg.exceptions import PolarsError

BLOCK_ROWS = 96 * 1024
"""The rows that are computed at once, as many as are compressed at once."""

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from pereg import DataFrame, DataType, LazyFrame, Series
    from pereg._deferred import Deferred
    from pereg._plr import PyDataFrame, PyLazyFrame


def _contents(df: DataFrame) -> Deferred | None:
    """Return the contents of a DataFrame unless they are in memory."""
    if (
        (deferred := df._deferred) is None
        or deferred._contents is not None
        or isinstance(deferred, _deferred.Part)
        or not df.columns
        or Object in df.dtypes
        or df.height == 0
    ):
        return None
    return deferred


def _align_chunks(df: DataFrame, deferred: Deferred) -> None:
    """
    Do to the chunks what reading all columns at once does in Polars.

    If the columns are not divided at the same rows, it merges the chunks of the
    DataFrame itself.
    """
    if not (deferred._rechunk or deferred._plan._ldf.has_aligned_chunks()):
        df._deferred = deferred.rechunk()._deferred


def _blocks(plan: LazyFrame) -> Iterator[DataFrame]:
    return map(wrap_df, plan._ldf.blocks(None))


def write_json(df: DataFrame, file: Any) -> bool | None:
    if (deferred := _contents(df)) is None:
        return None
    deferred.plan()._ldf.write_json(file)
    _align_chunks(df, deferred)
    return True


def write_ipc_stream(
    df: DataFrame, file: Any, *, compression: str, compat_level: int | bool
) -> bool | None:
    if (deferred := _contents(df)) is None:
        return None
    deferred.plan()._ldf.write_ipc_stream(
        file, compression, compat_level, deferred._rechunk
    )
    _align_chunks(df, deferred)
    return True


def write_avro(df: DataFrame, file: Any, compression: str, name: str) -> bool | None:
    # Its blocks are the chunks of the DataFrame.
    if (deferred := _contents(df)) is None or deferred._rechunk:
        return None
    deferred.plan()._ldf.write_avro(file, compression, name)
    return True


def serialize(df: DataFrame, file: Any) -> bool | None:
    if (deferred := _contents(df)) is None:
        return None
    return deferred.plan()._ldf.serialize_rows(file, deferred._rechunk) or None


def to_arrow(df: DataFrame, *, compat_level: int | bool) -> list[Any] | None:
    """Return the record batches of the contents."""
    if (deferred := _contents(df)) is None or deferred._rechunk:
        return None
    batches = deferred.plan()._ldf.to_arrow(compat_level, False)
    _align_chunks(df, deferred)
    return batches


def to_struct(df: DataFrame, name: str) -> Series | None:
    if (deferred := _contents(df)) is None:
        return None
    rows = deferred.plan().select(F.struct(F.all()).alias(name))
    if (struct := _deferred.collect(rows)) is None:
        return None
    return struct.to_series()


def hash_rows(df: DataFrame, seed: int) -> Series | None:
    if (deferred := _contents(df)) is None:
        return None
    return wrap_s(deferred.plan()._ldf.hash_rows(seed, df.height))


def is_sorted(
    df: DataFrame,
    by: list[str],
    descending: Sequence[bool],
    nulls_last: Sequence[bool],
) -> bool | None:
    if (
        (deferred := _contents(df)) is None
        or not by
        or not set(by) <= set(df.columns)
        or len(set(by)) < len(by)
        or not len(by) == len(descending) == len(nulls_last)
    ):
        return None
    plan = deferred.plan_for(by)
    result = plan._ldf.is_sorted(by, descending, nulls_last)
    if result is None:
        # A flag tells whether a column is sorted.
        return df.select(by)._df.is_sorted(by, descending, nulls_last)
    return result


def extend(df: DataFrame, other: DataFrame) -> DataFrame | None:
    """Return the rows of both, for a DataFrame that is extended in place."""
    if (
        (_contents(df) is None and _contents(other) is None)
        or df.is_empty()
        or df.schema != other.schema
        or Object in df.dtypes
    ):
        return None
    # The values that are added end up in the same chunk as the ones before.
    return _deferred.concat([df, other], rechunk=True)


def upsample(df: DataFrame, time_column: str, every: str) -> DataFrame | None:
    """Add a row for each point in time between the first and the last one."""
    if (
        (deferred := _contents(df)) is None
        or not isinstance(dtype := df.schema.get(time_column), Datetime)
        or _deferred._is_pattern(time_column)
        or not df.get_column(time_column).is_sorted()
    ):
        return None
    plan = deferred.reusable_plan()
    times = F.col(time_column)
    ends = _deferred.run(
        plan.select(first=times.min().cast(Int64), last=times.max().cast(Int64))
    )
    if None in (ends := ends.row(0)):
        return None
    start, end = (F.lit(value, dtype=Int64).cast(dtype) for value in ends)
    try:
        range_ = F.select(
            F.datetime_range(start, end, every).alias(time_column), eager=False
        )
        rows = range_.with_columns(times.set_sorted()).join(
            plan.with_columns(times.set_sorted()),
            on=time_column,
            how="left",
            maintain_order="left_right",
        )
        return _deferred.run_and_keep(rows)
    except PolarsError:
        # The usual way gives the usual error.
        return None


def _are_numbers(df: DataFrame, *, allow_boolean: bool = False) -> bool:
    return all(
        (dtype.is_numeric() and dtype not in (Decimal, Int128, UInt128, Float16))
        or (allow_boolean and dtype == Boolean)
        for dtype in df.dtypes
    )


def to_numpy(df: DataFrame, order: str) -> np.ndarray[Any, Any] | None:
    if (deferred := _contents(df)) is None or df.is_empty() or not _are_numbers(df):
        return None
    if df.width == 1 and (
        deferred._rechunk or deferred.reusable_plan()._ldf.is_single_chunk()
    ):
        # The array shares the memory of the column.
        return None
    # Integers become floats if there are nulls, which only the values show.
    nullable: set[str] = set()
    while True:
        new = _fill_array(deferred.plan(), df, order, nullable)
        if not isinstance(new, set):
            return new
        nullable |= new


def _fill_array(
    plan: LazyFrame, df: DataFrame, order: str, nullable: set[str]
) -> np.ndarray[Any, Any] | set[str] | None:
    """
    Copy all values into an array, given the columns that have nulls.

    Returns the names of others with nulls if there are any.
    """
    columns = df.columns
    # A row with these nulls gives every block the same type.
    nulls = pl.DataFrame(
        {name: [None if name in nullable else 0] for name in columns}, schema=df.schema
    )
    array = None
    offset = 0
    for block in _blocks(plan):
        found = {
            name
            for name, n in zip(columns, block.null_count().row(0), strict=True)
            if n > 0 and not df.schema[name].is_float()
        }
        if not found <= nullable:
            return found
        rows = block.vstack(nulls)._df.to_numpy(order, writable=False, allow_copy=True)
        if array is None:
            shape = (df.height, df.width)
            array = np.empty(shape, rows.dtype, "C" if order == "c" else "F")
        end = offset + block.height
        array[offset:end] = rows[:-1]
        offset = end
    if offset != df.height:
        return None
    return array


def corr(df: DataFrame) -> np.ndarray[Any, Any] | None:
    """
    Return what `np.corrcoef` does for the columns.

    This takes the same steps, as others would round in another way, but without the
    copies that it makes.
    """
    if (
        (deferred := _contents(df)) is None
        or df.width < 2
        or df.height < 2
        or not _are_numbers(df)
    ):
        return None
    values = np.empty((df.width, df.height))
    offset = 0
    for block in _blocks(deferred.plan()):
        end = offset + block.height
        for i, column in enumerate(block.iter_columns()):
            values[i, offset:end] = column.to_numpy()
        offset = end
    if offset != df.height:
        return None
    values -= values.mean(axis=1)[:, None]
    result = np.dot(values, values.T)
    result *= np.true_divide(1, df.height - 1)
    deviation = np.sqrt(np.diag(result))
    result /= deviation[:, None]
    result /= deviation[None, :]
    np.clip(result, -1, 1, out=result)
    return result


def to_pandas(df: DataFrame, **kwargs: Any) -> pd.DataFrame | None:
    """Convert one column after another, or two of text, which take one thread each."""
    if (deferred := _contents(df)) is None or df.is_empty() or len(df.columns) < 2:
        return None
    deferred.reusable_plan()
    if deferred._contents is not None:
        return None

    def convert(names: list[str]) -> pd.DataFrame:
        part = df.select(names)
        return part._to_pandas_without_object_columns(
            part, use_pyarrow_extension_array=False, **kwargs
        )

    columns: dict[str, Any] = dict.fromkeys(df.columns)
    # First, as they take the most memory while they are converted.
    text = [name for name, dtype in df.schema.items() if dtype == String]
    for i in range(0, len(text), 2):
        part = convert(text[i : i + 2])
        columns.update({name: part[name] for name in part.columns})
        del part
    for name in df.columns:
        if columns[name] is not None:
            continue
        if (values := df.get_column(name)._deferred) is not None:
            columns[name] = values.to_numpy(writable=True, for_pandas=True)
        if columns[name] is None:
            columns[name] = convert([name])[name]
    # This merges the chunks of the DataFrame itself, in Polars too.
    if not deferred._rechunk:
        df._deferred = deferred.rechunk()._deferred
    return pd.DataFrame(columns, index=pd.RangeIndex(df.height), copy=False)


def map_elements(
    s: Series,
    function: Callable[[Any], Any],
    dtype: DataType | None,
    *,
    skip_nulls: bool,
) -> Series | None:
    """Call a function on each value, given the type of its results."""
    if (
        (deferred := s._deferred) is None
        or dtype is None
        or dtype.is_nested()
        or dtype in (Object, Categorical, Enum, Null)
        or len(s) == 0
    ):
        return None
    from pereg._plr import PyCollector

    results = PyCollector(_min_bytes())
    empty = pl.DataFrame(schema={s.name: dtype})
    for block in _blocks(deferred.to_plan()):
        values = block.to_series()._s.map_elements(
            function, return_dtype=dtype, skip_nulls=skip_nulls
        )
        results.push(wrap_s(values).to_frame()._df)
    return _compressed(results.finish(empty._df), rechunk=True).to_series()


def to_list(s: Series) -> list[Any] | None:
    if (deferred := s._deferred) is None or deferred.source._contents is not None:
        return None
    values: list[Any] = [None] * len(s)
    start = 0
    for block in _blocks(deferred.to_plan()):
        values[start : start + block.height] = block.to_series()._s.to_list()
        start += block.height
    return values


def scatter(s: Series, indices: Series, values: Series) -> bool:
    """Replace a few values, or return `False` if that needs all values."""
    dtype = s.dtype
    if (
        s._deferred is None
        or dtype.is_nested()
        or dtype in (Object, Categorical, Enum, Null)
        or not indices.dtype.is_integer()
        or len(values) not in (1, len(indices))
        or indices.has_nulls()
    ):
        return False
    from pereg._plr import PyCollector

    rows = indices.to_numpy()
    if rows.min() < 0 or rows.max() >= len(s):
        # These count from the end or give an error.
        return False
    # The last value for a row stays the last one.
    order = np.argsort(rows, kind="stable")
    rows = rows[order]
    results = PyCollector(_min_bytes())
    empty = pl.DataFrame(schema={s.name: dtype})
    start = 0
    try:
        for block in _blocks(s._deferred.to_plan()):
            stop = start + block.height
            first, last = np.searchsorted(rows, [start, stop])
            if first < last:
                part = block.to_series()
                new = values if len(values) == 1 else values[order[first:last]]
                part._s.scatter(pl.Series(rows[first:last] - start)._s, new._s)
                block = part.to_frame()
            results.push(block._df)
            start = stop
    except Exception:
        # The usual way gives the usual error.
        return False
    result = _compressed(results.finish(empty._df), rechunk=True).to_series()
    _deferred_series.replace(s, result)
    return True


def new_from_index(s: Series, index: int, length: int) -> Series | None:
    """Repeat a value, or return `None` if this does not take much memory."""
    dtype = s.dtype
    if (
        dtype.is_nested()
        or dtype in (Object, Categorical, Enum, Null)
        or not 0 <= index < len(s)
        or length * _deferred._row_width({s.name: dtype}) < _deferred.min_size()
    ):
        return None
    from pereg._plr import PyCollector

    value = s.slice(index, 1)._s
    results = PyCollector(_min_bytes())
    empty = pl.DataFrame(schema={s.name: dtype})
    block = wrap_s(value.new_from_index(0, BLOCK_ROWS)).to_frame()
    for start in range(0, length, BLOCK_ROWS):
        results.push(block.head(length - start)._df)
    return _compressed(results.finish(empty._df), rechunk=True).to_series()


def _compressed(
    result: tuple[PyDataFrame | None, tuple[PyLazyFrame, int] | None],
    *,
    rechunk: bool = False,
) -> DataFrame:
    df = _deferred._collected(result)
    return df.rechunk() if rechunk else df


def _min_bytes() -> int:
    return int(min(_deferred.min_size(), sys.maxsize))


def read_ipc_stream(*args: Any) -> DataFrame:
    from pereg._plr import PyDataFrame

    return _compressed(PyDataFrame.read_ipc_stream_compressed(*args, _min_bytes()))


def read_avro(*args: Any) -> DataFrame:
    from pereg._plr import PyDataFrame

    result = PyDataFrame.read_avro_compressed(*args, _min_bytes())
    return _compressed(result, rechunk=True)


def read_json(*args: Any) -> DataFrame:
    from pereg._plr import PyDataFrame

    result = PyDataFrame.read_json_compressed(*args, _min_bytes())
    return _compressed(result, rechunk=True)


def deserialize(file: Any) -> DataFrame:
    from pereg._plr import PyDataFrame

    return _compressed(PyDataFrame.deserialize_compressed(file, _min_bytes()))
