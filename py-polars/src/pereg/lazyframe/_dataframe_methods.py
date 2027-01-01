"""
The methods and operators of a DataFrame that a LazyFrame of Polars does not have.

They have the names and arguments of the DataFrame, so that the same program works with
both:

* What returns a DataFrame there returns a LazyFrame here, and does not run anything.
* What returns something else, such as a Series, a number or a NumPy array, runs the
  query once, and returns the same as there. So do methods that return several
  DataFrames, such as `partition_by`.
* What changes a DataFrame in place changes the LazyFrame in place.

Only the comments here say what differs. A test compares the two classes.
"""

from __future__ import annotations

import contextlib
import operator
from collections.abc import Generator, Sequence
from io import BytesIO
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast, overload

import pereg._reexport as pl
from pereg import functions as F
from pereg._dependencies import _check_for_numpy
from pereg._dependencies import numpy as np
from pereg._utils.getitem import _select_columns
from pereg._utils.slice import LazyPolarsSlice
from pereg._utils.unstable import unstable
from pereg._utils.various import (
    NO_DEFAULT,
    is_bool_sequence,
    normalize_filepath,
    qualified_type_name,
    range_to_slice,
    warn_null_comparison,
)
from pereg._warnings import issue_warning
from pereg.datatypes import Boolean, Duration, Float64, Int64, Null, String
from pereg.exceptions import (
    InvalidOperationError,
    NoRowsReturnedError,
    OutOfBoundsError,
    PerformanceWarning,
    SchemaError,
    ShapeError,
    TooManyRowsReturnedError,
    UnstableWarning,
)
from pereg.lazyframe._whole_frame import on_whole_frame, read, snapshot
from pereg.selectors import by_name

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Iterator
    from datetime import timedelta
    from io import IOBase
    from typing import IO, Concatenate, Literal, ParamSpec

    import deltalake
    import jax
    import pandas as pd
    import pyarrow as pa
    import pyiceberg.table
    import torch
    from great_tables import GT
    from xlsxwriter import Workbook
    from xlsxwriter.worksheet import Worksheet

    from pereg import DataFrame, DataType, Expr, LazyFrame, Schema, Series
    from pereg._plr import PyLazyFrame
    from pereg._typing import (
        ArrowSchemaExportable,
        AvroCompression,
        ColumnFormatDict,
        ColumnNameOrSelector,
        ColumnTotalsDefinition,
        ColumnWidthsDefinition,
        ConditionalFormatDict,
        ConnectionOrCursor,
        CsvQuoteStyle,
        DbWriteEngine,
        DbWriteMode,
        IndexOrder,
        IntoExpr,
        IntoExprColumn,
        IpcCompression,
        JaxExportType,
        OneOrMoreDataTypes,
        ParquetCompression,
        ParquetEncryption,
        ParquetMetadata,
        PolarsDataType,
        RowTotalsDefinition,
        SchemaDict,
        SelectorType,
        SizeUnit,
        StorageOptionsDict,
        TorchExportType,
        UnstackDirection,
    )
    from pereg._utils.various import NoDefault
    from pereg.dataframe.plotting import DataFramePlot
    from pereg.interchange.protocol import CompatLevel
    from pereg.io.cloud import CredentialProviderFunction
    from pereg.io.partition import PartitionBy
    from pereg.lazyframe._whole_frame import WholeFrame
    from pereg.ml.torch import PolarsDataset

    P = ParamSpec("P")

# Put behind the names of the columns of the second LazyFrame in an operation on two.
OTHER = "__POLARS_OTHER"
# The name of a column while another one replaces it.
REPLACED = "__POLARS_REPLACED"


def _warn_runs_query(what: str, instead: str) -> None:
    issue_warning(
        f"{what} of a LazyFrame runs the query, which is a potentially expensive"
        f" operation. Use `{instead}` to do this without this warning.",
        category=PerformanceWarning,
    )


def _supertype(dtypes: Iterable[PolarsDataType]) -> DataType:
    """Return the data type to which an operation converts all of these."""
    frames = [pl.DataFrame(schema={"": dtype}) for dtype in dict.fromkeys(dtypes)]
    return F.concat(frames, how="vertical_relaxed").dtypes[0]


def _value(s: Series) -> Expr:
    """Return the values of a Series, or a scalar if it has a single one."""
    return F.lit(s).first() if len(s) == 1 else F.lit(s)


def _column(name: str) -> Expr:
    """Return the column with this name. `F.col` takes some names for patterns."""
    return by_name(name).as_expr()


def _selects_rows(key: Any) -> bool:
    """Return whether `df[key]` selects rows, and not columns."""
    if isinstance(key, (int, range)):
        return True
    if isinstance(key, slice):
        return not (isinstance(key.start, str) or isinstance(key.stop, str))
    if isinstance(key, pl.Series):
        return key.dtype.is_integer()
    if _check_for_numpy(key) and isinstance(key, np.ndarray):
        return key.dtype.kind in ("i", "u")
    if isinstance(key, Sequence) and not isinstance(key, str):
        return not key or (isinstance(key[0], int) and not isinstance(key[0], bool))
    return False


def _on_same_dtype(
    op: Callable[[Any, Any], Any], left: Expr, right: Expr, dtype: PolarsDataType
) -> Expr:
    if op is operator.mod and dtype == Duration:
        # Only Series can do this, not expressions.
        return op(left.cast(Int64), right.cast(Int64)).cast(dtype)
    return op(left, right)


def _on_pair(
    op: Callable[[Any, Any], Any],
    left: Expr,
    left_dtype: DataType,
    right: Expr,
    right_dtype: PolarsDataType,
) -> Expr:
    """Combine a column with another one, or with a value, like two DataFrames."""
    if op is operator.truediv and right_dtype.is_integer():
        right, right_dtype = right.cast(Float64), Float64
    dtype = _supertype([left_dtype, right_dtype])
    if op is operator.truediv and dtype.is_integer():
        # Divided by a boolean or a date, integers stay integers.
        op = operator.floordiv
    elif dtype == Null:
        op = operator.add
    result = _on_same_dtype(
        op, left.cast(dtype, strict=False), right.cast(dtype, strict=False), dtype
    )
    if (
        op is operator.floordiv
        and left_dtype.is_integer()
        and (right_dtype.is_integer() or right_dtype == Null)
    ):
        result = result.cast(left_dtype)
    return result


class DataFrameMethods:
    """Base class of `LazyFrame` with the methods that are there for a DataFrame."""

    if TYPE_CHECKING:
        _ldf: PyLazyFrame

    # The plan and the operation on a whole DataFrame that is its only step.
    _whole_frame: tuple[PyLazyFrame, WholeFrame] | None = None

    def _replace_plan(self, other: LazyFrame) -> LazyFrame:
        """Change this LazyFrame in place."""
        self._ldf = other._ldf
        self._whole_frame = other._whole_frame
        return cast("LazyFrame", self)

    def _series(self, name: str) -> Series:
        """Run the query for one column."""
        return read(cast("LazyFrame", self), [name]).get_column(name)

    def _count_rows(self) -> int:
        lf = cast("LazyFrame", self)
        return lf.select(F.len()).collect().item()

    # ---------------------------------------
    # Attributes
    # ---------------------------------------

    @property
    def height(self) -> int:
        """
        Get the number of rows, which runs the query.

        Examples
        --------
        >>> lf = pl.LazyFrame({"foo": [1, 2, 3, 4, 5]})
        >>> lf.height  # doctest: +SKIP
        5
        """
        _warn_runs_query("counting the rows", "lf.select(pl.len()).collect().item()")
        return self._count_rows()

    @property
    def shape(self) -> tuple[int, int]:
        """
        Get the number of rows and columns, which runs the query.

        Examples
        --------
        >>> lf = pl.LazyFrame({"foo": [1, 2, 3, 4, 5]})
        >>> lf.shape  # doctest: +SKIP
        (5, 1)
        """
        _warn_runs_query("counting the rows", "lf.collect().shape")
        lf = cast("LazyFrame", self)
        return self._count_rows(), lf.collect_schema().len()

    @property
    def flags(self) -> dict[str, dict[str, bool]]:
        """
        Get the flags that are set on each column of the result, which runs the query.

        See Also
        --------
        DataFrame.flags
        """
        _warn_runs_query("reading the flags", "lf.collect().flags")
        return read(cast("LazyFrame", self)).flags

    @property
    def plot(self) -> DataFramePlot:
        """
        Create a plot of the result, which runs the query.

        See Also
        --------
        DataFrame.plot
        """
        return read(cast("LazyFrame", self)).plot

    @property
    def style(self) -> GT:
        """
        Create a Great Table of the result, which runs the query.

        See Also
        --------
        DataFrame.style
        """
        return read(cast("LazyFrame", self)).style

    # The number of rows that was found out on the way, for `list(lf)`.
    _known_height: tuple[PyLazyFrame, int] | None = None

    def __len__(self) -> int:
        known, self._known_height = self._known_height, None
        if known is not None and known[0] is self._ldf:
            return known[1]
        _warn_runs_query("counting the rows", "lf.select(pl.len()).collect().item()")
        return self._count_rows()

    def is_empty(self) -> bool:
        """
        Return whether the result has no rows, which runs the query for one row.

        Examples
        --------
        >>> lf = pl.LazyFrame({"foo": [1, 2, 3], "bar": [4, 5, 6]})
        >>> lf.filter(pl.col("foo") > 99).is_empty()
        True
        """
        return cast("LazyFrame", self).head(1)._count_rows() == 0

    def get_column_index(self, name: str) -> int:
        """
        Find the index of a column by its name.

        Parameters
        ----------
        name
            Name of the column to find.

        Examples
        --------
        >>> lf = pl.LazyFrame({"foo": [1, 2, 3], "bar": [6, 7, 8]})
        >>> lf.get_column_index("bar")
        1
        """
        schema = cast("LazyFrame", self).collect_schema()
        return pl.DataFrame(schema=schema).get_column_index(name)

    def _ipython_key_completions_(self) -> list[str]:
        return cast("LazyFrame", self).collect_schema().names()

    # ---------------------------------------
    # Operators
    # ---------------------------------------

    def _with_other(
        self, other: LazyFrame | DataFrame, *, strict: bool
    ) -> tuple[LazyFrame, Callable[[Schema], tuple[list[str], list[str]]]]:
        """Put the columns of another LazyFrame next to the ones of this one."""
        renamed = other.lazy().select(F.all().name.suffix(OTHER))
        how: Any = "horizontal" if strict else "horizontal_extend"
        both = F.concat([cast("LazyFrame", self), renamed], how=how)

        def names(schema: Schema) -> tuple[list[str], list[str]]:
            all_names = list(schema)
            others = [name for name in all_names if name.endswith(OTHER)]
            return all_names[: len(all_names) - len(others)], others

        return both, names

    def _arithmetic(self, other: Any, op: Callable[[Any, Any], Any]) -> LazyFrame:
        if isinstance(other, (pl.DataFrame, pl.LazyFrame)):
            return self._on_pairs(other, op)
        from pereg.dataframe.frame import _prepare_other_arg

        value = _prepare_other_arg(other)

        def apply(lf: LazyFrame, schema: Schema) -> LazyFrame:
            if not schema:
                return lf
            # All columns get the same data type.
            dtype = _supertype([*schema.values(), value.dtype])
            operand = _value(value.cast(dtype, strict=False))
            return lf.select(
                _on_same_dtype(
                    op, _column(name).cast(dtype, strict=False), operand, dtype
                )
                for name in schema
            )

        return cast("LazyFrame", self).pipe_with_schema(apply)

    def _divide(self, other: Any, op: Callable[[Any, Any], Any]) -> LazyFrame:
        if isinstance(other, (pl.DataFrame, pl.LazyFrame)):
            return self._on_pairs(other, op)
        lf = cast("LazyFrame", self)
        if isinstance(other, pl.Series):
            return lf._height_preserving_select(lambda column: op(column, F.lit(other)))
        from pereg.dataframe.frame import _prepare_other_arg

        value = _prepare_other_arg(other)

        def apply(lf: LazyFrame, schema: Schema) -> LazyFrame:
            if not schema:
                return lf
            return lf.select(
                _on_pair(op, _column(name), dtype, _value(value), value.dtype)
                for name, dtype in schema.items()
            )

        return lf.pipe_with_schema(apply)

    def _on_pairs(
        self, other: LazyFrame | DataFrame, op: Callable[[Any, Any], Any]
    ) -> LazyFrame:
        """Combine the columns at the same positions. Missing rows are null."""
        both, split = self._with_other(other, strict=False)

        def apply(lf: LazyFrame, schema: Schema) -> LazyFrame:
            names, others = split(schema)
            if len(names) != len(others):
                msg = (
                    "cannot do arithmetic on LazyFrames with"
                    f" {len(names)} and {len(others)} columns"
                )
                raise InvalidOperationError(msg)
            return lf.select(
                _on_pair(op, _column(a), schema[a], _column(b), schema[b])
                for a, b in zip(names, others, strict=True)
            )

        return both.pipe_with_schema(apply)

    def __add__(
        self, other: LazyFrame | DataFrame | Series | int | float | bool | str
    ) -> LazyFrame:
        return self._arithmetic(other, operator.add)

    def __radd__(
        self, other: LazyFrame | DataFrame | Series | int | float | bool | str
    ) -> LazyFrame:
        if isinstance(other, str):
            return cast("LazyFrame", self).select((F.lit(other) + F.all()).name.keep())
        return self + other

    def __sub__(self, other: LazyFrame | DataFrame | Series | int | float) -> LazyFrame:
        return self._arithmetic(other, operator.sub)

    def __mul__(self, other: LazyFrame | DataFrame | Series | int | float) -> LazyFrame:
        return self._arithmetic(other, operator.mul)

    def __rmul__(self, other: int | float) -> LazyFrame:
        return self * other

    def __mod__(self, other: LazyFrame | DataFrame | Series | int | float) -> LazyFrame:
        return self._arithmetic(other, operator.mod)

    def __truediv__(
        self, other: LazyFrame | DataFrame | Series | int | float
    ) -> LazyFrame:
        return self._divide(other, operator.truediv)

    def __floordiv__(
        self, other: LazyFrame | DataFrame | Series | int | float
    ) -> LazyFrame:
        return self._divide(other, operator.floordiv)

    def _compare(self, other: Any, op: Callable[[Any, Any], Any]) -> LazyFrame:
        if not isinstance(other, (pl.DataFrame, pl.LazyFrame)):
            warn_null_comparison(other)
            return cast("LazyFrame", self)._height_preserving_select(
                lambda column: op(column, other)
            )
        both, split = self._with_other(other, strict=True)

        def apply(lf: LazyFrame, schema: Schema) -> LazyFrame:
            names, others = split(schema)
            if others != [f"{name}{OTHER}" for name in names]:
                msg = "LazyFrame columns do not match"
                raise ValueError(msg)
            return lf.select(
                op(_column(a), _column(b)) for a, b in zip(names, others, strict=True)
            )

        return both.pipe_with_schema(apply)

    def __eq__(self, other: object) -> LazyFrame:  # type: ignore[override]
        return self._compare(other, operator.eq)

    def __ne__(self, other: object) -> LazyFrame:  # type: ignore[override]
        return self._compare(other, operator.ne)

    def __gt__(self, other: Any) -> LazyFrame:
        return self._compare(other, operator.gt)

    def __lt__(self, other: Any) -> LazyFrame:
        return self._compare(other, operator.lt)

    def __ge__(self, other: Any) -> LazyFrame:
        return self._compare(other, operator.ge)

    def __le__(self, other: Any) -> LazyFrame:
        return self._compare(other, operator.le)

    # ---------------------------------------
    # Parts of the rows and columns
    # ---------------------------------------

    def _item(self, key: Any) -> LazyFrame | Series | Any:
        """Return what `LazyFrame.__getitem__` has to return."""
        lf = cast("LazyFrame", self)
        if isinstance(key, tuple) and len(key) == 2:
            rows, columns = key
            # `lf[True, False]` and `lf["a", "b"]` select columns.
            if isinstance(rows, (bool, str)):
                return self._select_columns(key)
            if isinstance(columns, (int, str)):
                return self._select_from_column(rows, self._name_of(columns))
            return self._select_columns(columns)._select_rows(rows)
        if isinstance(key, str):
            return lf.get_column(key)
        if _selects_rows(key):
            return self._select_rows(key)
        return self._select_columns(key)

    def _name_of(self, column: int | str) -> str:
        if isinstance(column, str):
            return column
        schema = cast("LazyFrame", self).collect_schema()
        # Raises the usual error.
        return pl.DataFrame(schema=schema).to_series(column).name

    def _select_columns(self, key: Any) -> LazyFrame:
        lf = cast("LazyFrame", self)
        if isinstance(key, slice) and key == slice(None):
            return lf
        if (
            isinstance(key, Sequence)
            and key
            and all(isinstance(name, str) for name in key)
        ):
            return lf.select(map(_column, key))

        def select(lf: LazyFrame, schema: Schema) -> LazyFrame:
            names = _select_columns(pl.DataFrame(schema=schema), key).columns
            # Without columns, there are no rows either.
            return lf.select(by_name(names)) if names else pl.LazyFrame()

        return lf.pipe_with_schema(select)

    def _select_rows(self, key: Any) -> LazyFrame:
        lf = cast("LazyFrame", self)
        if isinstance(key, int):
            # Rows from the end are counted there, as the number of rows is not known.
            n_rows = -key if key < 0 else 1
            rows = lf.tail(n_rows) if key < 0 else lf.slice(key, 1)

            def first(df: DataFrame) -> DataFrame:
                if df.height < n_rows:
                    msg = f"index {key} is out of bounds for this LazyFrame"
                    raise IndexError(msg)
                return df.head(1)

            return rows.map_batches(first)
        if isinstance(key, range):
            key = range_to_slice(key)
        if isinstance(key, slice):
            if key.step == 0:
                msg = "slice step cannot be zero"
                raise ValueError(msg)
            try:
                return LazyPolarsSlice(lf).apply(key)
            except ValueError:
                # The number of rows has to be known.
                return on_whole_frame(
                    lf, "SLICE", lambda df: df[key], keeps_schema=True, needs=[]
                )
        if len(key) == 0:
            return lf.clear()
        return on_whole_frame(
            lf, "GATHER", lambda df: df[key], keeps_schema=True, needs=[]
        )

    def _read_row(self, index: int) -> DataFrame:
        """Run the query for one row. Returns no row if there is no such row."""
        lf = cast("LazyFrame", self)
        if index >= 0:
            return lf.slice(index, 1).collect()
        rows = lf.tail(-index).collect()
        return rows.head(1 if rows.height == -index else 0)

    def _select_from_column(self, rows: Any, name: str) -> Series | Any:
        """Return a value, or some values, of a column."""
        lf = cast("LazyFrame", self).select(by_name([name]))
        if isinstance(rows, int):
            row = lf._read_row(rows)
            if row.is_empty() and (height := lf._count_rows()) > 0:
                msg = f"index {rows} is out of bounds for sequence of length {height}"
                raise IndexError(msg)
            # As for a DataFrame, any part of an empty column is empty.
            return row.to_series() if row.is_empty() else row.item()
        if isinstance(rows, (range, slice)):
            return lf._select_rows(rows).collect().to_series()
        return self._series(name)[rows]

    def __setitem__(self, key: Any, value: Any) -> None:
        lf = cast("LazyFrame", self)
        if isinstance(key, str):
            msg = (
                "LazyFrame object does not support `Series` assignment by index"
                "\n\nUse `LazyFrame.with_columns`."
            )
            raise TypeError(msg)
        needs = None
        if isinstance(key, tuple) and len(key) == 2:
            if (
                isinstance(key[0], pl.Series) and key[0].dtype == Boolean
            ) or is_bool_sequence(key[0]):
                msg = (
                    "not allowed to set LazyFrame by boolean mask in the row position"
                    "\n\nConsider using `LazyFrame.with_columns`."
                )
                raise TypeError(msg)
            if isinstance(key[1], str):
                needs = [key[1]]

        def assign(df: DataFrame) -> DataFrame:
            df = df.clone()
            df[key] = value
            return df

        self._replace_plan(
            on_whole_frame(
                lf, "ASSIGN", assign, keeps_schema=needs is not None, needs=needs
            )
        )

    def __iter__(self) -> Iterator[Series]:
        df = read(cast("LazyFrame", self))
        # `list(lf)` asks for the length right after this.
        self._known_height = (self._ldf, df.height)
        return df.iter_columns()

    def __reversed__(self) -> Iterator[Series]:
        return reversed(read(cast("LazyFrame", self)).get_columns())

    def item(self, row: int | None = None, column: int | str | None = None) -> Any:
        """
        Return the result as a scalar, or the element at the given row/column.

        This runs the query for what it returns only.

        Parameters
        ----------
        row
            Optional row index.
        column
            Optional column index or name.

        See Also
        --------
        DataFrame.item

        Examples
        --------
        >>> lf = pl.LazyFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        >>> lf.select((pl.col("a") * pl.col("b")).sum()).item()
        32
        >>> lf.item(1, "b")
        5
        """
        lf = cast("LazyFrame", self)
        if row is None and column is None:
            df = lf.head(2).collect()
            if df.shape != (1, 1):
                height = lf._count_rows() if df.height == 2 else df.height
                msg = (
                    'can only call `.item()` without "row" or "column" values if the '
                    f"LazyFrame has a single element; shape={(height, df.width)!r}"
                )
                raise ValueError(msg)
            return df.item()
        if row is None or column is None:
            msg = "cannot call `.item()` with only one of `row` or `column`"
            raise ValueError(msg)
        lf = lf.select(by_name([self._name_of(column)]))
        df = lf._read_row(row)
        if df.is_empty():
            height = lf._count_rows()
            msg = f"index {row} is out of bounds for sequence of length {height}"
            raise IndexError(msg)
        return df.item()

    @overload
    def row(
        self,
        index: int | None = ...,
        *,
        by_predicate: Expr | None = ...,
        named: Literal[False] = ...,
    ) -> tuple[Any, ...]: ...

    @overload
    def row(
        self,
        index: int | None = ...,
        *,
        by_predicate: Expr | None = ...,
        named: Literal[True],
    ) -> dict[str, Any]: ...

    def row(
        self,
        index: int | None = None,
        *,
        by_predicate: Expr | None = None,
        named: bool = False,
    ) -> tuple[Any, ...] | dict[str, Any]:
        """
        Get the values of a single row, either by index or by predicate.

        This runs the query for that row only.

        Parameters
        ----------
        index
            Row index.
        by_predicate
            Select the row according to a given expression/predicate.
        named
            Return a dictionary instead of a tuple.

        See Also
        --------
        DataFrame.row

        Examples
        --------
        >>> lf = pl.LazyFrame({"foo": [1, 2, 3], "ham": ["a", "b", "c"]})
        >>> lf.row(2)
        (3, 'c')
        >>> lf.row(by_predicate=(pl.col("ham") == "b"), named=True)
        {'foo': 2, 'ham': 'b'}
        """
        lf = cast("LazyFrame", self)
        if index is None and isinstance(by_predicate, pl.Expr):
            df = lf.filter(by_predicate).collect()
            if df.height > 1:
                msg = f"predicate <{by_predicate!s}> returned {df.height} rows"
                raise TooManyRowsReturnedError(msg)
            if df.is_empty():
                msg = f"predicate <{by_predicate!s}> returned no rows"
                raise NoRowsReturnedError(msg)
            return df.row(0, named=named)  # type: ignore[call-overload, no-any-return]
        if not hasattr(index, "__index__") or by_predicate is not None:
            # Raises the usual errors.
            no_rows = lf.clear().collect()
            return no_rows.row(index, by_predicate=by_predicate, named=named)  # type: ignore[call-overload, no-any-return]
        index = operator.index(cast("int", index))
        df = self._read_row(index)
        if df.is_empty():
            height = lf._count_rows()
            msg = f"index {index} is out of bounds for sequence of length {height}"
            raise OutOfBoundsError(msg)
        return df.row(0, named=named)  # type: ignore[call-overload, no-any-return]

    def get_column(
        self, name: str, *, default: Any | NoDefault = NO_DEFAULT
    ) -> Series | Any:
        """
        Run the query for a single column, and return it as a Series.

        Parameters
        ----------
        name
            Name of the column to retrieve.
        default
            Value to return if the column does not exist; if not explicitly set and
            the column is not present a `ColumnNotFoundError` exception is raised.

        See Also
        --------
        DataFrame.get_column

        Examples
        --------
        >>> lf = pl.LazyFrame({"foo": [1, 2, 3], "bar": [4, 5, 6]})
        >>> lf.get_column("foo")
        shape: (3,)
        Series: 'foo' [i64]
        [
                1
                2
                3
        ]
        """
        if (
            default is not NO_DEFAULT
            and name not in cast("LazyFrame", self).collect_schema()
        ):
            return default
        return self._series(name)

    def get_columns(self) -> list[Series]:
        """
        Run the query, and return its columns as a list of Series.

        See Also
        --------
        DataFrame.get_columns
        """
        return read(cast("LazyFrame", self)).get_columns()

    def iter_columns(self) -> Iterator[Series]:
        """
        Run the query, and return an iterator over its columns.

        See Also
        --------
        DataFrame.iter_columns
        """
        return read(cast("LazyFrame", self)).iter_columns()

    @overload
    def iter_rows(
        self, *, named: Literal[False] = ..., buffer_size: int = ...
    ) -> Iterator[tuple[Any, ...]]: ...

    @overload
    def iter_rows(
        self, *, named: Literal[True], buffer_size: int = ...
    ) -> Iterator[dict[str, Any]]: ...

    def iter_rows(
        self, *, named: bool = False, buffer_size: int = 512
    ) -> Iterator[tuple[Any, ...]] | Iterator[dict[str, Any]]:
        """
        Run the query, and return an iterator over its rows of Python-native values.

        Parameters
        ----------
        named
            Return dictionaries instead of tuples.
        buffer_size
            Number of rows that are buffered while iterating over the data.

        See Also
        --------
        DataFrame.iter_rows
        """
        return read(cast("LazyFrame", self)).iter_rows(  # type: ignore[call-overload, no-any-return]
            named=named, buffer_size=buffer_size
        )

    def iter_slices(self, n_rows: int = 10_000) -> Iterator[DataFrame]:
        """
        Run the query, and return an iterator over slices of its result.

        Parameters
        ----------
        n_rows
            Determines the number of rows contained in each DataFrame slice.

        See Also
        --------
        DataFrame.iter_slices
        collect_batches
        """
        return read(cast("LazyFrame", self)).iter_slices(n_rows)

    @overload
    def partition_by(
        self,
        by: ColumnNameOrSelector | Sequence[ColumnNameOrSelector],
        *more_by: ColumnNameOrSelector,
        maintain_order: bool = ...,
        include_key: bool = ...,
        as_dict: Literal[False] = ...,
    ) -> list[DataFrame]: ...

    @overload
    def partition_by(
        self,
        by: ColumnNameOrSelector | Sequence[ColumnNameOrSelector],
        *more_by: ColumnNameOrSelector,
        maintain_order: bool = ...,
        include_key: bool = ...,
        as_dict: Literal[True],
    ) -> dict[tuple[Any, ...], DataFrame]: ...

    def partition_by(
        self,
        by: ColumnNameOrSelector | Sequence[ColumnNameOrSelector],
        *more_by: ColumnNameOrSelector,
        maintain_order: bool = True,
        include_key: bool = True,
        as_dict: bool = False,
    ) -> list[DataFrame] | dict[tuple[Any, ...], DataFrame]:
        """
        Run the query, and return its groups as separate DataFrames.

        Parameters
        ----------
        by
            Column name(s) or selector(s) to group by.
        *more_by
            Additional names of columns to group by, specified as positional arguments.
        maintain_order
            Ensure that the order of the groups is consistent with the input data.
        include_key
            Include the columns used to partition the DataFrame in the output.
        as_dict
            Return a dictionary instead of a list. The dictionary keys are tuples of
            the distinct group values that identify each group.

        See Also
        --------
        DataFrame.partition_by
        """
        return read(cast("LazyFrame", self)).partition_by(  # type: ignore[call-overload]
            by,
            *more_by,
            maintain_order=maintain_order,
            include_key=include_key,
            as_dict=as_dict,
        )

    @overload
    def rows(self, *, named: Literal[False] = ...) -> list[tuple[Any, ...]]: ...

    @overload
    def rows(self, *, named: Literal[True]) -> list[dict[str, Any]]: ...

    def rows(
        self, *, named: bool = False
    ) -> list[tuple[Any, ...]] | list[dict[str, Any]]:
        """
        Run the query, and return its rows as a list of Python-native values.

        Parameters
        ----------
        named
            Return dictionaries instead of tuples.

        See Also
        --------
        DataFrame.rows
        """
        return read(cast("LazyFrame", self)).rows(named=named)  # type: ignore[call-overload]

    def rows_by_key(
        self,
        key: ColumnNameOrSelector | Sequence[ColumnNameOrSelector],
        *,
        named: bool = False,
        include_key: bool = False,
        unique: bool = False,
    ) -> dict[Any, Any]:
        """
        Run the query, and return its rows as a dictionary of Python-native values.

        Parameters
        ----------
        key
            The column(s) to use as the key for the returned dictionary.
        named
            Return dictionaries instead of tuples.
        include_key
            Include key values inline with the associated data.
        unique
            Indicate that the key is unique, so that there is one row per key.

        See Also
        --------
        DataFrame.rows_by_key
        """
        return read(cast("LazyFrame", self)).rows_by_key(  # type: ignore[call-overload, no-any-return]
            key, named=named, include_key=include_key, unique=unique
        )

    # ---------------------------------------
    # New columns and rows
    # ---------------------------------------

    def hstack(
        self, columns: list[Series] | DataFrame | LazyFrame, *, in_place: bool = False
    ) -> LazyFrame:
        """
        Add columns to the right of this LazyFrame, which must have as many rows.

        Parameters
        ----------
        columns
            Series, or a DataFrame or LazyFrame, to stack.
        in_place
            Modify in place.

        See Also
        --------
        DataFrame.hstack
        polars.concat

        Examples
        --------
        >>> lf = pl.LazyFrame({"foo": [1, 2, 3], "bar": [6, 7, 8]})
        >>> lf.hstack([pl.Series("apple", [10, 20, 30])]).collect()
        shape: (3, 3)
        ┌─────┬─────┬───────┐
        │ foo ┆ bar ┆ apple │
        │ --- ┆ --- ┆ ---   │
        │ i64 ┆ i64 ┆ i64   │
        ╞═════╪═════╪═══════╡
        │ 1   ┆ 6   ┆ 10    │
        │ 2   ┆ 7   ┆ 20    │
        │ 3   ┆ 8   ┆ 30    │
        └─────┴─────┴───────┘
        """
        lf = cast("LazyFrame", self)
        if isinstance(columns, list):
            columns = pl.DataFrame(columns)
            if not columns.width:
                return lf if in_place else lf.clone()
        stacked = F.concat([lf, columns.lazy()], how="horizontal")
        return self._replace_plan(stacked) if in_place else stacked

    def vstack(
        self, other: LazyFrame | DataFrame, *, in_place: bool = False
    ) -> LazyFrame:
        """
        Grow this LazyFrame vertically by the rows of another one.

        Parameters
        ----------
        other
            LazyFrame or DataFrame to stack.
        in_place
            Modify in place.

        See Also
        --------
        DataFrame.vstack
        polars.concat

        Examples
        --------
        >>> lf = pl.LazyFrame({"foo": [1, 2], "ham": ["a", "b"]})
        >>> lf.vstack(pl.LazyFrame({"foo": [3], "ham": ["c"]})).collect()
        shape: (3, 2)
        ┌─────┬─────┐
        │ foo ┆ ham │
        │ --- ┆ --- │
        │ i64 ┆ str │
        ╞═════╪═════╡
        │ 1   ┆ a   │
        │ 2   ┆ b   │
        │ 3   ┆ c   │
        └─────┴─────┘
        """
        if not isinstance(other, (pl.DataFrame, pl.LazyFrame)):
            msg = (
                "expected `other` to be a 'LazyFrame' or 'DataFrame', not"
                f" {qualified_type_name(other)!r}"
            )
            raise TypeError(msg)
        # It may be this one, which changes here.
        below = snapshot(other.lazy())

        def stack(lf: LazyFrame, schema: Schema) -> LazyFrame:
            if not schema:
                # Programs start with an empty one and add to it in a loop.
                return below
            names, others = list(schema), list(other_schema := below.collect_schema())
            if names != others:
                msg = f"unable to vstack, columns don't match: {names} and {others}"
                raise ShapeError(msg)
            for name, dtype in schema.items():
                if other_schema[name] != dtype:
                    msg = (
                        f"unable to vstack, column {name!r} has the data types"
                        f" {dtype} and {other_schema[name]}"
                    )
                    raise SchemaError(msg)
            return F.concat([lf, below])

        stacked = cast("LazyFrame", self).pipe_with_schema(stack)
        return self._replace_plan(stacked) if in_place else stacked

    def extend(self, other: LazyFrame | DataFrame) -> LazyFrame:
        """
        Extend this LazyFrame in place by the rows of another one.

        Parameters
        ----------
        other
            LazyFrame or DataFrame to add.

        See Also
        --------
        DataFrame.extend
        vstack
        """
        return self.vstack(other, in_place=True)

    def insert_column(self, index: int, column: IntoExprColumn) -> LazyFrame:
        """
        Insert a Series (or expression) at a certain column index.

        This operation is in place.

        Parameters
        ----------
        index
            Index at which to insert the new column.
        column
            `Series` or expression to insert.

        See Also
        --------
        DataFrame.insert_column

        Examples
        --------
        >>> lf = pl.LazyFrame({"foo": [1, 2, 3], "bar": [4, 5, 6]})
        >>> lf.insert_column(1, pl.Series("baz", [97, 98, 99])).collect()
        shape: (3, 3)
        ┌─────┬─────┬─────┐
        │ foo ┆ baz ┆ bar │
        │ --- ┆ --- ┆ --- │
        │ i64 ┆ i64 ┆ i64 │
        ╞═════╪═════╪═════╡
        │ 1   ┆ 97  ┆ 4   │
        │ 2   ┆ 98  ┆ 5   │
        │ 3   ┆ 99  ┆ 6   │
        └─────┴─────┴─────┘
        """
        if isinstance(column, str):
            column = F.col(column)
        if not isinstance(column, (pl.Expr, pl.Series)):
            msg = (
                f"column must be a Series or Expr, got {column!r}"
                f" (type={qualified_type_name(column)})"
            )
            raise TypeError(msg)
        new = column

        def insert(lf: LazyFrame, schema: Schema) -> LazyFrame:
            if not -len(schema) <= index <= len(schema):
                msg = (
                    f"column index {index} is out of range"
                    f" (frame has {len(schema)} columns)"
                )
                raise IndexError(msg)
            position = index if index >= 0 else len(schema) + index
            columns = [_column(name) for name in schema]
            if isinstance(new, pl.Expr):
                columns.insert(position, new)
                return lf.select(columns)
            columns.insert(position, _column(new.name))
            return lf.hstack([new]).select(columns)

        return self._replace_plan(cast("LazyFrame", self).pipe_with_schema(insert))

    def replace_column(self, index: int, column: Series) -> LazyFrame:
        """
        Replace a column at an index location.

        This operation is in place.

        Parameters
        ----------
        index
            Column index.
        column
            Series that will replace the column.

        See Also
        --------
        DataFrame.replace_column

        Examples
        --------
        >>> lf = pl.LazyFrame({"foo": [1, 2, 3], "bar": [6, 7, 8]})
        >>> lf.replace_column(0, pl.Series("apple", [10, 20, 30])).collect()
        shape: (3, 2)
        ┌───────┬─────┐
        │ apple ┆ bar │
        │ ---   ┆ --- │
        │ i64   ┆ i64 │
        ╞═══════╪═════╡
        │ 10    ┆ 6   │
        │ 20    ┆ 7   │
        │ 30    ┆ 8   │
        └───────┴─────┘
        """
        if not isinstance(column, pl.Series):
            msg = f"column must be a Series, got {qualified_type_name(column)!r}"
            raise TypeError(msg)

        def replace(lf: LazyFrame, schema: Schema) -> LazyFrame:
            names = list(schema)
            try:
                old = names[index]
            except IndexError:
                msg = (
                    f"unable to replace at index {index}, the LazyFrame has only"
                    f" {len(names)} columns"
                )
                raise ShapeError(msg) from None
            names[index] = column.name
            # The old column stays until the lengths have been compared.
            replaced = lf.rename({old: REPLACED}).hstack([column])
            return replaced.select(map(_column, names))

        return self._replace_plan(cast("LazyFrame", self).pipe_with_schema(replace))

    def drop_in_place(self, name: str) -> Series:
        """
        Drop a single column in place, and run the query to return it.

        Parameters
        ----------
        name
            Name of the column to drop.

        See Also
        --------
        DataFrame.drop_in_place
        """
        column = self._series(name)
        self._replace_plan(cast("LazyFrame", self).drop(by_name(name)))
        return column

    def map_columns(
        self,
        column_names: str | Sequence[str] | pl.Selector,
        function: Callable[Concatenate[Series, P], Series],
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> LazyFrame:
        """
        Apply eager functions to columns.

        The query has to run to find out the data types of the result.

        Parameters
        ----------
        column_names
            The columns to apply the function to.
        function
            Callable; will receive a column series as the first parameter,
            followed by any given args/kwargs.
        *args
            Arguments to pass to the function.
        **kwargs
            Keyword arguments to pass to the function.

        See Also
        --------
        DataFrame.map_columns
        """
        return on_whole_frame(
            cast("LazyFrame", self),
            "MAP COLUMNS",
            lambda df: df.map_columns(column_names, function, *args, **kwargs),
        )

    def map_rows(
        self,
        function: Callable[[tuple[Any, ...]], Any],
        return_dtype: PolarsDataType | None = None,
        *,
        inference_size: int = 256,
    ) -> LazyFrame:
        """
        Apply a custom/user-defined function (UDF) over the rows.

        The query has to run to find out the columns of the result.

        Parameters
        ----------
        function
            Custom function or lambda. Gets each row as a tuple.
        return_dtype
            Output type of the operation. If none given, Polars tries to infer the type.
        inference_size
            Only used in the case when the custom function returns rows.

        See Also
        --------
        DataFrame.map_rows
        """
        return on_whole_frame(
            cast("LazyFrame", self),
            "MAP ROWS",
            lambda df: df.map_rows(
                function, return_dtype, inference_size=inference_size
            ),
        )

    def sample(
        self,
        n: int | Series | None = None,
        *,
        fraction: float | Series | None = None,
        with_replacement: bool = False,
        shuffle: bool | None = None,
        seed: int | None = None,
    ) -> LazyFrame:
        """
        Sample from this LazyFrame.

        Without a `seed`, this takes other rows each time that the query runs.

        Parameters
        ----------
        n
            Number of items to return. Cannot be used with `fraction`. Defaults to 1 if
            `fraction` is None.
        fraction
            Fraction of items to return. Cannot be used with `n`.
        with_replacement
            Allow values to be sampled more than once.
        shuffle
            If set to True, the order of the sampled rows will be shuffled. If
            set to False, the order of the returned rows will be stable. If set to
            None (default), the order is neither stable nor fully random.
        seed
            Seed for the random number generator.

        See Also
        --------
        DataFrame.sample

        Examples
        --------
        >>> lf = pl.LazyFrame({"foo": [1, 2, 3], "ham": ["a", "b", "c"]})
        >>> lf.sample(n=2, seed=0).collect()  # doctest: +IGNORE_RESULT
        shape: (2, 2)
        ┌─────┬─────┐
        │ foo ┆ ham │
        │ --- ┆ --- │
        │ i64 ┆ str │
        ╞═════╪═════╡
        │ 3   ┆ c   │
        │ 2   ┆ b   │
        └─────┴─────┘
        """
        if n is not None and fraction is not None:
            msg = "cannot specify both `n` and `fraction`"
            raise ValueError(msg)
        return on_whole_frame(
            cast("LazyFrame", self),
            "SAMPLE",
            lambda df: df.sample(
                n,
                fraction=fraction,
                with_replacement=with_replacement,
                shuffle=shuffle,
                seed=seed,
            ),
            keeps_schema=True,
            needs=[],
        )

    def upsample(
        self,
        time_column: str,
        *,
        every: str | timedelta,
        group_by: str | Sequence[str] | None = None,
        maintain_order: bool = False,
    ) -> LazyFrame:
        """
        Upsample at a regular frequency.

        Parameters
        ----------
        time_column
            Time column will be used to determine a date_range.
            Note that this column has to be sorted for the output to make sense.
        every
            Interval will start 'every' duration.
        group_by
            First group by these columns and then upsample for every group.
        maintain_order
            Keep the ordering predictable. This is slower.

        See Also
        --------
        DataFrame.upsample
        """
        groups = [group_by] if isinstance(group_by, str) else list(group_by or [])
        return on_whole_frame(
            cast("LazyFrame", self),
            "UPSAMPLE",
            lambda df: df.upsample(
                time_column, every=every, group_by=groups, maintain_order=maintain_order
            ),
            keeps_schema=True,
            needs=[time_column, *groups],
        )

    def rechunk(self) -> LazyFrame:
        """
        Return this LazyFrame.

        This is there for programs that are written for a DataFrame. A LazyFrame holds
        no chunks that could be put together.

        See Also
        --------
        DataFrame.rechunk
        """
        return cast("LazyFrame", self).clone()

    def shrink_to_fit(self, *, in_place: bool = False) -> LazyFrame:
        """
        Return this LazyFrame.

        This is there for programs that are written for a DataFrame. A LazyFrame holds
        no memory that could become smaller.

        Parameters
        ----------
        in_place
            Return this object instead of a copy.

        See Also
        --------
        DataFrame.shrink_to_fit
        """
        lf = cast("LazyFrame", self)
        return lf if in_place else lf.clone()

    # ---------------------------------------
    # Other shapes
    # ---------------------------------------

    def transpose(
        self,
        *,
        include_header: bool = False,
        header_name: str = "column",
        column_names: str | Iterable[str] | None = None,
    ) -> LazyFrame:
        """
        Transpose over the diagonal.

        The query has to run to find out the columns of the result.

        Parameters
        ----------
        include_header
            If set, the column names will be added as first column.
        header_name
            If `include_header` is set, this determines the name of the column that will
            be inserted.
        column_names
            Optional iterable yielding strings or a string naming an existing column.
            These will name the value (non-header) columns in the transposed data.

        See Also
        --------
        DataFrame.transpose

        Examples
        --------
        >>> lf = pl.LazyFrame({"a": [1, 2], "b": [3, 4]})
        >>> lf.transpose(include_header=True).collect()
        shape: (2, 3)
        ┌────────┬──────────┬──────────┐
        │ column ┆ column_0 ┆ column_1 │
        │ ---    ┆ ---      ┆ ---      │
        │ str    ┆ i64      ┆ i64      │
        ╞════════╪══════════╪══════════╡
        │ a      ┆ 1        ┆ 2        │
        │ b      ┆ 3        ┆ 4        │
        └────────┴──────────┴──────────┘
        """
        names: list[str] = []

        def transpose(df: DataFrame) -> DataFrame:
            given = column_names
            if isinstance(given, Generator):
                # It can only be read once, but the query can run again.
                names.extend(islice(given, max(df.height - len(names), 0)))
                given = names[: df.height]
            return df.transpose(
                include_header=include_header,
                header_name=header_name,
                column_names=given,
            )

        return on_whole_frame(cast("LazyFrame", self), "TRANSPOSE", transpose)

    def unstack(
        self,
        *,
        step: int,
        how: UnstackDirection = "vertical",
        columns: ColumnNameOrSelector | Sequence[ColumnNameOrSelector] | None = None,
        fill_values: list[Any] | None = None,
    ) -> LazyFrame:
        """
        Unstack a long table to a wide form without doing an aggregation.

        The query has to run to find out the columns of the result.

        Parameters
        ----------
        step
            Number of rows in the unstacked frame.
        how : { 'vertical', 'horizontal' }
            Direction of the unstack.
        columns
            Column name(s) or selector(s) to include in the operation.
            If set to `None` (default), use all columns.
        fill_values
            Fill values that don't fit the new size with this value.

        See Also
        --------
        DataFrame.unstack
        """
        lf = cast("LazyFrame", self)
        return on_whole_frame(
            lf if columns is None else lf.select(columns),
            "UNSTACK",
            lambda df: df.unstack(step=step, how=how, fill_values=fill_values),
        )

    def to_dummies(
        self,
        columns: ColumnNameOrSelector | Sequence[ColumnNameOrSelector] | None = None,
        *,
        separator: str = "_",
        drop_first: bool = False,
        drop_nulls: bool = False,
    ) -> LazyFrame:
        """
        Convert categorical variables into dummy/indicator variables.

        The query has to run to find out the columns of the result.

        Parameters
        ----------
        columns
            Column name(s) or selector(s) that should be converted to dummy
            variables. If set to `None` (default), convert all columns.
        separator
            Separator/delimiter used when generating column names.
        drop_first
            Remove the first category from the variables being encoded.
        drop_nulls
            If there are `None` values in the series, a `null` column is not generated.

        See Also
        --------
        DataFrame.to_dummies

        Examples
        --------
        >>> lf = pl.LazyFrame({"foo": [1, 2], "bar": [3, 4]})
        >>> lf.to_dummies("foo").collect()
        shape: (2, 3)
        ┌───────┬───────┬─────┐
        │ foo_1 ┆ foo_2 ┆ bar │
        │ ---   ┆ ---   ┆ --- │
        │ u8    ┆ u8    ┆ i64 │
        ╞═══════╪═══════╪═════╡
        │ 1     ┆ 0     ┆ 3   │
        │ 0     ┆ 1     ┆ 4   │
        └───────┴───────┴─────┘
        """
        return on_whole_frame(
            cast("LazyFrame", self),
            "TO DUMMIES",
            lambda df: df.to_dummies(
                columns,
                separator=separator,
                drop_first=drop_first,
                drop_nulls=drop_nulls,
            ),
        )

    # ---------------------------------------
    # Statistics, and properties of the rows
    # ---------------------------------------

    def corr(self, *, label: str | None = None, **kwargs: Any) -> LazyFrame:
        """
        Return pairwise Pearson product-moment correlation coefficients between columns.

        Parameters
        ----------
        label
            Name for the optional label column.
        **kwargs
            Keyword arguments are passed to numpy `corrcoef`.

        See Also
        --------
        DataFrame.corr
        """
        lf = snapshot(cast("LazyFrame", self))

        def schema() -> SchemaDict:
            names: SchemaDict = {} if label is None else {label: String}
            return {**names, **dict.fromkeys(lf.collect_schema(), Float64)}

        return on_whole_frame(
            lf, "CORR", lambda df: df.corr(label=label, **kwargs), schema=schema
        )

    def product(self) -> LazyFrame:
        """
        Aggregate the columns to their product values.

        See Also
        --------
        DataFrame.product

        Examples
        --------
        >>> lf = pl.LazyFrame({"a": [1, 2, 3], "b": [0.5, 4, 10]})
        >>> lf.product().collect()
        shape: (1, 2)
        ┌─────┬──────┐
        │ a   ┆ b    │
        │ --- ┆ ---  │
        │ i64 ┆ f64  │
        ╞═════╪══════╡
        │ 6   ┆ 20.0 │
        └─────┴──────┘
        """
        return cast("LazyFrame", self).pipe_with_schema(
            lambda lf, schema: lf._aggregate_select(
                [
                    _column(name).product()
                    if dtype.is_numeric() or dtype == Boolean
                    else F.lit(None).alias(name)
                    for name, dtype in schema.items()
                ]
            )
        )

    def max_horizontal(self) -> Series:
        """
        Run the query, and get the maximum value horizontally across columns.

        See Also
        --------
        DataFrame.max_horizontal
        """
        lf = cast("LazyFrame", self)
        return lf.select(max=F.max_horizontal(F.all())).collect().to_series()

    def min_horizontal(self) -> Series:
        """
        Run the query, and get the minimum value horizontally across columns.

        See Also
        --------
        DataFrame.min_horizontal
        """
        lf = cast("LazyFrame", self)
        return lf.select(min=F.min_horizontal(F.all())).collect().to_series()

    def sum_horizontal(self, *, ignore_nulls: bool = True) -> Series:
        """
        Run the query, and sum all values horizontally across columns.

        Parameters
        ----------
        ignore_nulls
            Ignore null values (default).
            If set to `False`, any null value in the input will lead to a null output.

        See Also
        --------
        DataFrame.sum_horizontal
        """
        total = F.sum_horizontal(F.all(), ignore_nulls=ignore_nulls)
        return cast("LazyFrame", self).select(sum=total).collect().to_series()

    def mean_horizontal(self, *, ignore_nulls: bool = True) -> Series:
        """
        Run the query, and take the mean of all values horizontally across columns.

        Parameters
        ----------
        ignore_nulls
            Ignore null values (default).
            If set to `False`, any null value in the input will lead to a null output.

        See Also
        --------
        DataFrame.mean_horizontal
        """
        mean = F.mean_horizontal(F.all(), ignore_nulls=ignore_nulls)
        return cast("LazyFrame", self).select(mean=mean).collect().to_series()

    def fold(self, operation: Callable[[Series, Series], Series]) -> Series:
        """
        Run the query, and apply a horizontal reduction on its columns.

        Parameters
        ----------
        operation
            Function that takes two `Series` and returns a `Series`.

        See Also
        --------
        DataFrame.fold
        """
        return read(cast("LazyFrame", self)).fold(operation)

    def is_duplicated(self) -> Series:
        """
        Run the query, and get a mask of all duplicated rows.

        See Also
        --------
        DataFrame.is_duplicated
        """
        return read(cast("LazyFrame", self)).is_duplicated()

    def is_unique(self) -> Series:
        """
        Run the query, and get a mask of all unique rows.

        See Also
        --------
        DataFrame.is_unique
        """
        return read(cast("LazyFrame", self)).is_unique()

    def n_unique(self, subset: IntoExpr | Collection[IntoExpr] | None = None) -> int:
        """
        Run the query, and return the number of unique rows or values.

        Parameters
        ----------
        subset
            One or more columns/expressions that define what to count;
            omit to return the count of unique rows.

        See Also
        --------
        DataFrame.n_unique
        """
        names = None
        if isinstance(subset, str):
            names = [subset]
        elif isinstance(subset, Sequence) and all(isinstance(n, str) for n in subset):
            names = list(dict.fromkeys(cast("Sequence[str]", subset))) or None
        return read(cast("LazyFrame", self), names).n_unique(subset)

    def hash_rows(self, seed: int = 0) -> Series:
        """
        Run the query, and hash its rows.

        Parameters
        ----------
        seed
            Random seed parameter. Defaults to 0.

        See Also
        --------
        DataFrame.hash_rows
        """
        return read(cast("LazyFrame", self)).hash_rows(seed)

    def is_sorted(
        self,
        by: str | Iterable[str],
        *more_by: str,
        descending: bool | Sequence[bool] = False,
        nulls_last: bool | Sequence[bool] = False,
    ) -> bool:
        """
        Run the query for these columns, and check if they are sorted.

        Parameters
        ----------
        by
            Column(s) to check. Accepts a single column name or an iterable of column
            names.
        *more_by
            Additional columns to check, specified as positional arguments.
        descending
            Check if the data is sorted in descending order.
        nulls_last
            Check if nulls are last in the sort order.

        See Also
        --------
        DataFrame.is_sorted
        """
        names = [by] if isinstance(by, str) else list(by)
        names.extend(more_by)
        df = read(cast("LazyFrame", self), list(dict.fromkeys(names)))
        return df.is_sorted(names, descending=descending, nulls_last=nulls_last)

    def equals(self, other: LazyFrame | DataFrame, *, null_equal: bool = True) -> bool:
        """
        Run the query, and check whether the result is equal to another one.

        Parameters
        ----------
        other
            LazyFrame, which runs too, or DataFrame to compare with.
        null_equal
            Consider null values as equal.

        See Also
        --------
        DataFrame.equals
        """
        if isinstance(other, pl.LazyFrame):
            other = read(other)
        return read(cast("LazyFrame", self)).equals(other, null_equal=null_equal)

    def n_chunks(self, strategy: Literal["first", "all"] = "first") -> int | list[int]:
        """
        Run the query, and get the number of chunks of its result.

        Parameters
        ----------
        strategy : {'first', 'all'}
            Return the number of chunks of the 'first' column,
            or 'all' columns in this DataFrame.

        See Also
        --------
        DataFrame.n_chunks
        """
        return read(cast("LazyFrame", self)).n_chunks(strategy)

    def estimated_size(self, unit: SizeUnit = "b") -> int | float:
        """
        Run the query, and estimate the allocated (heap) size of its result.

        Parameters
        ----------
        unit : {'b', 'kb', 'mb', 'gb', 'tb'}
            Scale the returned size to the given unit.

        See Also
        --------
        DataFrame.estimated_size
        """
        return read(cast("LazyFrame", self)).estimated_size(unit)

    def glimpse(
        self,
        *,
        max_items_per_column: int = 10,
        max_colname_length: int = 50,
        return_type: Literal["frame", "self", "string"] | None = None,
    ) -> str | DataFrame | LazyFrame | None:
        """
        Print a dense preview of the result.

        This runs the query for its first rows and for the number of rows.

        Parameters
        ----------
        max_items_per_column
            Maximum number of items to show per column.
        max_colname_length
            Maximum length of the displayed column names; values that exceed this value
            are truncated with a trailing ellipsis.
        return_type
            Modify the return format: `None` (default) prints the preview, "self" also
            returns this LazyFrame, "frame" returns the preview as a DataFrame, and
            "string" returns it as a string.

        See Also
        --------
        DataFrame.glimpse
        """
        lf = cast("LazyFrame", self)
        # It shows no more rows than there are.
        n_rows = max(max_items_per_column, 0)
        head, height = F.collect_all([lf.head(n_rows), lf.select(F.len())])

        def preview(return_type: Literal["frame", "self", "string"]) -> Any:
            return head.glimpse(
                max_items_per_column=max_items_per_column,
                max_colname_length=max_colname_length,
                return_type=return_type,
            )

        if return_type not in (None, "self", "string"):
            return preview(return_type)
        text = preview("string")
        text = f"Rows: {height.item()}\n" + text.split("\n", 1)[1]
        if return_type == "string":
            return text
        print(text, end=None)
        return lf if return_type == "self" else None

    # ---------------------------------------
    # Other formats
    # ---------------------------------------

    def to_series(self, index: int = 0) -> Series:
        """
        Run the query for a single column, and return it as a Series.

        Parameters
        ----------
        index
            Location of selection.

        See Also
        --------
        DataFrame.to_series
        """
        return self._series(self._name_of(index))

    def to_struct(self, name: str = "") -> Series:
        """
        Run the query, and convert its result to a Series of type `Struct`.

        Parameters
        ----------
        name
            Name for the struct Series.

        See Also
        --------
        DataFrame.to_struct
        """
        return read(cast("LazyFrame", self)).to_struct(name)

    @overload
    def to_dict(self, *, as_series: Literal[True] = ...) -> dict[str, Series]: ...

    @overload
    def to_dict(self, *, as_series: Literal[False]) -> dict[str, list[Any]]: ...

    def to_dict(
        self, *, as_series: bool = True
    ) -> dict[str, Series] | dict[str, list[Any]]:
        """
        Run the query, and convert its result to a dictionary from names to values.

        Parameters
        ----------
        as_series
            True -> Values are Series
            False -> Values are List[Any]

        See Also
        --------
        DataFrame.to_dict
        """
        return read(cast("LazyFrame", self)).to_dict(as_series=as_series)  # type: ignore[call-overload]

    def to_dicts(self) -> list[dict[str, Any]]:
        """
        Run the query, and convert each row of its result to a dictionary.

        See Also
        --------
        DataFrame.to_dicts
        """
        return read(cast("LazyFrame", self)).to_dicts()

    def to_init_repr(self, n: int = 1000) -> str:
        """
        Run the query for its first rows, and return them as Python code.

        Parameters
        ----------
        n
            Only use first n rows.

        See Also
        --------
        DataFrame.to_init_repr
        """
        return cast("LazyFrame", self).head(n).collect().to_init_repr(n)

    def to_numpy(
        self,
        *,
        order: IndexOrder = "fortran",
        writable: bool = False,
        allow_copy: bool = True,
        structured: bool = False,
        masked: bool = False,
    ) -> np.ndarray[tuple[Any, ...], np.dtype[Any]]:
        """
        Run the query, and convert its result to a NumPy ndarray.

        Parameters
        ----------
        order
            The index order of the returned NumPy array, either C-like or Fortran-like.
        writable
            Ensure the resulting array is writable.
        allow_copy
            Allow memory to be copied to perform the conversion.
        structured
            Return a structured array with a data type that corresponds to the schema.
        masked
            Return a masked array, in which null values are masked.

        See Also
        --------
        DataFrame.to_numpy
        """
        return read(cast("LazyFrame", self)).to_numpy(
            order=order,
            writable=writable,
            allow_copy=allow_copy,
            structured=structured,
            masked=masked,
        )

    def __array__(
        self,
        dtype: np.dtype[Any] | None = None,
        copy: bool | None = None,  # noqa: FBT001
    ) -> np.ndarray[tuple[int, int], np.dtype[Any]]:
        return read(cast("LazyFrame", self)).__array__(dtype, copy)

    def to_arrow(self, *, compat_level: CompatLevel | None = None) -> pa.Table:
        """
        Run the query, and collect its result in an Arrow table.

        Parameters
        ----------
        compat_level
            Use a specific compatibility level when exporting internal data structures.

        See Also
        --------
        DataFrame.to_arrow
        """
        return read(cast("LazyFrame", self)).to_arrow(compat_level=compat_level)

    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object:
        return read(cast("LazyFrame", self)).__arrow_c_stream__(requested_schema)

    def to_pandas(
        self, *, use_pyarrow_extension_array: bool = False, **kwargs: Any
    ) -> pd.DataFrame:
        """
        Run the query, and convert its result to a pandas DataFrame.

        Parameters
        ----------
        use_pyarrow_extension_array
            Use PyArrow-backed extension arrays instead of NumPy arrays for the columns.
        **kwargs
            Additional keyword arguments to be passed to
            :meth:`pyarrow.Table.to_pandas`.

        See Also
        --------
        DataFrame.to_pandas
        """
        return read(cast("LazyFrame", self)).to_pandas(
            use_pyarrow_extension_array=use_pyarrow_extension_array, **kwargs
        )

    @unstable()
    def to_jax(
        self,
        return_type: JaxExportType = "array",
        *,
        device: jax.Device | str | None = None,
        label: str | Expr | Sequence[str | Expr] | None = None,
        features: str | Expr | Sequence[str | Expr] | None = None,
        dtype: PolarsDataType | None = None,
        order: IndexOrder = "fortran",
    ) -> jax.Array | dict[str, jax.Array]:
        """
        Run the query, and convert its result to a Jax Array, or dict of Jax Arrays.

        .. warning::
            This functionality is currently considered **unstable**. It may be
            changed at any point without it being considered a breaking change.

        Parameters
        ----------
        return_type : {"array", "dict"}
            Set return type; a Jax Array, or dict of Jax Arrays.
        device
            Specify the jax `Device` on which the array will be created.
        label
            One or more column names, expressions, or selectors that label the feature
            data.
        features
            One or more column names, expressions, or selectors that contain the feature
            data.
        dtype
            Unify the dtype of all returned arrays.
        order
            The index order of the returned Jax array.

        See Also
        --------
        DataFrame.to_jax
        """
        return read(cast("LazyFrame", self)).to_jax(  # type: ignore[call-overload, misc]
            return_type,  # type: ignore[arg-type]
            device=device,
            label=label,
            features=features,
            dtype=dtype,
            order=order,
        )

    @unstable()
    def to_torch(
        self,
        return_type: TorchExportType = "tensor",
        *,
        label: str | Expr | Sequence[str | Expr] | None = None,
        features: str | Expr | Sequence[str | Expr] | None = None,
        dtype: PolarsDataType | None = None,
    ) -> torch.Tensor | dict[str, torch.Tensor] | PolarsDataset:
        """
        Run the query, and convert its result to a PyTorch object.

        .. warning::
            This functionality is currently considered **unstable**. It may be
            changed at any point without it being considered a breaking change.

        Parameters
        ----------
        return_type : {"tensor", "dataset", "dict"}
            Set return type; a PyTorch Tensor, PolarsDataset, or dict of Tensors.
        label
            One or more column names, expressions, or selectors that label the feature
            data.
        features
            One or more column names, expressions, or selectors that contain the feature
            data.
        dtype
            Unify the dtype of all returned tensors.

        See Also
        --------
        DataFrame.to_torch
        """
        return read(cast("LazyFrame", self)).to_torch(  # type: ignore[call-overload, misc]
            return_type,  # type: ignore[arg-type]
            label=label,
            features=features,
            dtype=dtype,
        )

    # ---------------------------------------
    # Files and databases
    # ---------------------------------------

    def write_json(self, file: IOBase | str | Path | None = None) -> str | None:
        """
        Run the query, and write its result as JSON.

        Parameters
        ----------
        file
            File path or writable file-like object to which the result will be written.
            If set to `None` (default), the output is returned as a string instead.

        See Also
        --------
        DataFrame.write_json
        sink_ndjson

        Examples
        --------
        >>> lf = pl.LazyFrame({"foo": [1, 2, 3], "bar": [6, 7, 8]})
        >>> lf.write_json()
        '[{"foo":1,"bar":6},{"foo":2,"bar":7},{"foo":3,"bar":8}]'
        """
        return read(cast("LazyFrame", self)).write_json(file)  # type: ignore[arg-type]

    def write_ndjson(
        self,
        file: str | Path | IO[bytes] | IO[str] | None = None,
        *,
        compression: Literal["uncompressed", "gzip", "zstd"] = "uncompressed",
        compression_level: int | None = None,
        check_extension: bool = True,
    ) -> str | None:
        r"""
        Run the query, and write its result as newline delimited JSON.

        This is `sink_ndjson` with the arguments of a DataFrame.

        Parameters
        ----------
        file
            File path or writable file-like object to which the result will be written.
            If set to `None` (default), the output is returned as a string instead.
        compression
            What compression format to use.
        compression_level
            The compression level to use, typically 0-9 or `None` to let the
            engine choose.
        check_extension
            Whether to check if the filename matches the compression settings.

        See Also
        --------
        DataFrame.write_ndjson
        sink_ndjson

        Examples
        --------
        >>> lf = pl.LazyFrame({"foo": [1, 2, 3], "bar": [6, 7, 8]})
        >>> lf.write_ndjson()
        '{"foo":1,"bar":6}\n{"foo":2,"bar":7}\n{"foo":3,"bar":8}\n'
        """
        target = BytesIO() if file is None else file
        cast("LazyFrame", self).sink_ndjson(
            target,
            compression=compression,
            compression_level=compression_level,
            check_extension=check_extension,
        )
        return str(target.getvalue(), "utf-8") if file is None else None  # type: ignore[union-attr]

    def write_csv(
        self,
        file: str | Path | IO[str] | IO[bytes] | None = None,
        *,
        include_bom: bool = False,
        compression: Literal["uncompressed", "gzip", "zstd"] = "uncompressed",
        compression_level: int | None = None,
        check_extension: bool = True,
        include_header: bool = True,
        separator: str = ",",
        line_terminator: str = "\n",
        quote_char: str = '"',
        batch_size: int = 1024,
        datetime_format: str | None = None,
        date_format: str | None = None,
        time_format: str | None = None,
        float_scientific: bool | None = None,
        float_precision: int | None = None,
        decimal_comma: bool = False,
        null_value: str | None = None,
        quote_style: CsvQuoteStyle | None = None,
        storage_options: StorageOptionsDict | None = None,
        credential_provider: (
            CredentialProviderFunction | Literal["auto"] | None
        ) = "auto",
    ) -> str | None:
        r"""
        Run the query, and write its result as comma-separated values (CSV).

        This is `sink_csv` with the arguments of a DataFrame.

        Parameters
        ----------
        file
            File path or writable file-like object to which the result will be written.
            If set to `None` (default), the output is returned as a string instead.
        include_bom
            Whether to include UTF-8 BOM in the CSV output.
        compression
            What compression format to use.
        compression_level
            The compression level to use, typically 0-9 or `None` to let the
            engine choose.
        check_extension
            Whether to check if the filename matches the compression settings.
        include_header
            Whether to include header in the CSV output.
        separator
            Separate CSV fields with this symbol.
        line_terminator
            String used to end each row.
        quote_char
            Byte to use as quoting character.
        batch_size
            Number of rows that will be processed per thread.
        datetime_format
            A format string, with the specifiers of the chrono Rust crate.
        date_format
            A format string, with the specifiers of the chrono Rust crate.
        time_format
            A format string, with the specifiers of the chrono Rust crate.
        float_scientific
            Whether to use scientific form always (true), never (false), or
            automatically (None) for floating-point datatypes.
        float_precision
            Number of decimal places to write, applied to both floating-point
            data types.
        decimal_comma
            Use a comma as the decimal separator instead of a point.
        null_value
            A string representing null values (defaulting to the empty string).
        quote_style : {'necessary', 'always', 'non_numeric', 'never'}
            Determines the quoting strategy used.
        storage_options
            Options that indicate how to connect to a cloud provider.
        credential_provider
            Provide a function that can be called to provide cloud storage credentials.

        See Also
        --------
        DataFrame.write_csv
        sink_csv

        Examples
        --------
        >>> lf = pl.LazyFrame({"foo": [1, 2], "ham": ["a", "b"]})
        >>> lf.write_csv()
        'foo,ham\n1,a\n2,b\n'
        """
        target = BytesIO() if file is None else file
        cast("LazyFrame", self).sink_csv(
            target,
            include_bom=include_bom,
            compression=compression,
            compression_level=compression_level,
            check_extension=check_extension,
            include_header=include_header,
            separator=separator,
            line_terminator=line_terminator,
            quote_char=quote_char,
            batch_size=batch_size,
            datetime_format=datetime_format,
            date_format=date_format,
            time_format=time_format,
            float_scientific=float_scientific,
            float_precision=float_precision,
            decimal_comma=decimal_comma,
            null_value=null_value or None,
            quote_style=quote_style,
            storage_options=storage_options,
            credential_provider=credential_provider,
        )
        return str(target.getvalue(), "utf-8") if file is None else None  # type: ignore[union-attr]

    def write_clipboard(self, *, separator: str = "\t", **kwargs: Any) -> None:
        """
        Run the query, and copy its result in csv format to the system clipboard.

        Parameters
        ----------
        separator
            Separate CSV fields with this symbol.
        kwargs
            Additional arguments to pass to `write_csv`.

        See Also
        --------
        DataFrame.write_clipboard
        """
        read(cast("LazyFrame", self)).write_clipboard(separator=separator, **kwargs)

    def write_avro(
        self,
        file: str | Path | IO[bytes],
        compression: AvroCompression = "uncompressed",
        name: str = "",
    ) -> None:
        """
        Run the query, and write its result to an Apache Avro file.

        Parameters
        ----------
        file
            File path or writable file-like object to which the data will be written.
        compression : {'uncompressed', 'snappy', 'deflate'}
            Compression method. Defaults to "uncompressed".
        name
            Schema name. Defaults to empty string.

        See Also
        --------
        DataFrame.write_avro
        """
        read(cast("LazyFrame", self)).write_avro(file, compression, name)

    def write_excel(
        self,
        workbook: str | Workbook | IO[bytes] | Path | None = None,
        worksheet: str | Worksheet | None = None,
        *,
        position: tuple[int, int] | str = "A1",
        table_style: str | dict[str, Any] | None = None,
        table_name: str | None = None,
        column_formats: ColumnFormatDict | None = None,
        dtype_formats: dict[OneOrMoreDataTypes, str] | None = None,
        conditional_formats: ConditionalFormatDict | None = None,
        header_format: dict[str, Any] | None = None,
        column_totals: ColumnTotalsDefinition | None = None,
        column_widths: ColumnWidthsDefinition | None = None,
        row_totals: RowTotalsDefinition | None = None,
        row_heights: dict[int | tuple[int, ...], int] | int | None = None,
        sparklines: dict[str, Sequence[str] | dict[str, Any]] | None = None,
        formulas: dict[str, str | dict[str, str]] | None = None,
        float_precision: int = 3,
        include_header: bool = True,
        autofilter: bool = True,
        autofit: bool = False,
        hidden_columns: Sequence[str] | SelectorType | None = None,
        hide_gridlines: bool = False,
        sheet_zoom: int | None = None,
        freeze_panes: (
            str
            | tuple[int, int]
            | tuple[str, int, int]
            | tuple[int, int, int, int]
            | None
        ) = None,
        use_zip64: bool = False,
    ) -> Workbook:
        """
        Run the query, and write its result to a table in an Excel workbook.

        The arguments are those of :meth:`DataFrame.write_excel`, where they are
        described with examples.

        See Also
        --------
        DataFrame.write_excel
        """
        return read(cast("LazyFrame", self)).write_excel(
            workbook,
            worksheet,
            position=position,
            table_style=table_style,
            table_name=table_name,
            column_formats=column_formats,
            dtype_formats=dtype_formats,
            conditional_formats=conditional_formats,
            header_format=header_format,
            column_totals=column_totals,
            column_widths=column_widths,
            row_totals=row_totals,
            row_heights=row_heights,
            sparklines=sparklines,
            formulas=formulas,
            float_precision=float_precision,
            include_header=include_header,
            autofilter=autofilter,
            autofit=autofit,
            hidden_columns=hidden_columns,
            hide_gridlines=hide_gridlines,
            sheet_zoom=sheet_zoom,
            freeze_panes=freeze_panes,
            use_zip64=use_zip64,
        )

    def write_ipc(
        self,
        file: str | Path | IO[bytes] | None,
        *,
        compression: IpcCompression = "uncompressed",
        compat_level: CompatLevel | None = None,
        record_batch_size: int | None = None,
        storage_options: StorageOptionsDict | None = None,
        credential_provider: (
            CredentialProviderFunction | Literal["auto"] | None
        ) = "auto",
    ) -> BytesIO | None:
        """
        Run the query, and write its result to an Arrow IPC file (Feather v2).

        This is `sink_ipc` with the arguments of a DataFrame.

        Parameters
        ----------
        file
            Path or writable file-like object to which the IPC data will be
            written. If set to `None`, the output is returned as a BytesIO object.
        compression : {'uncompressed', 'lz4', 'zstd'}
            Compression method. Defaults to "uncompressed".
        compat_level
            Use a specific compatibility level when exporting internal data structures.
        record_batch_size
            Size of the record batches in number of rows.
        storage_options
            Options that indicate how to connect to a cloud provider.
        credential_provider
            Provide a function that can be called to provide cloud storage credentials.

        See Also
        --------
        DataFrame.write_ipc
        sink_ipc
        """
        target = BytesIO() if file is None else file
        with contextlib.suppress(UnstableWarning):
            cast("LazyFrame", self).sink_ipc(
                target,
                compression=compression,
                compat_level=compat_level,
                record_batch_size=record_batch_size,
                storage_options=storage_options,
                credential_provider=credential_provider,
            )
        return target if file is None else None  # type: ignore[return-value]

    def write_ipc_stream(
        self,
        file: str | Path | IO[bytes] | None,
        *,
        compression: IpcCompression = "uncompressed",
        compat_level: CompatLevel | None = None,
    ) -> BytesIO | None:
        """
        Run the query, and write its result to an Arrow IPC record batch stream.

        Parameters
        ----------
        file
            Path or writable file-like object to which the IPC record batch data will
            be written. If set to `None`, the output is returned as a BytesIO object.
        compression : {'uncompressed', 'lz4', 'zstd'}
            Compression method. Defaults to "uncompressed".
        compat_level
            Use a specific compatibility level when exporting internal data structures.

        See Also
        --------
        DataFrame.write_ipc_stream
        """
        return read(cast("LazyFrame", self)).write_ipc_stream(
            file, compression=compression, compat_level=compat_level
        )

    def write_parquet(
        self,
        file: str | Path | IO[bytes],
        *,
        compression: ParquetCompression = "zstd",
        compression_level: int | None = None,
        statistics: bool | str | dict[str, bool] = True,
        row_group_size: int | None = None,
        data_page_size: int | None = None,
        use_pyarrow: bool = False,
        pyarrow_options: dict[str, Any] | None = None,
        partition_by: str | Sequence[str] | None = None,
        partition_chunk_size_bytes: int = 4_294_967_296,
        storage_options: StorageOptionsDict | None = None,
        credential_provider: (
            CredentialProviderFunction | Literal["auto"] | None
        ) = "auto",
        metadata: ParquetMetadata | None = None,
        arrow_schema: ArrowSchemaExportable | None = None,
        encryption: ParquetEncryption | None = None,
        mkdir: bool = False,
    ) -> None:
        """
        Run the query, and write its result to an Apache Parquet file.

        This is `sink_parquet` with the arguments of a DataFrame.

        Parameters
        ----------
        file
            File path or writable file-like object to which the result will be written.
            This should be a path to a directory if writing a partitioned dataset.
        compression : {'lz4', 'uncompressed', 'snappy', 'gzip', 'brotli', 'zstd'}
            Choose "zstd" for good compression performance.
            Choose "lz4" for fast compression/decompression.
        compression_level
            The level of compression to use. Higher compression means smaller files on
            disk.
        statistics
            Write statistics to the parquet headers.
        row_group_size
            Size of the row groups in number of rows.
        data_page_size
            Size of the data page in bytes.
        use_pyarrow
            Use C++ parquet implementation vs Rust parquet implementation.
        pyarrow_options
            Arguments passed to `pyarrow.parquet.write_table`.
        partition_by
            Column(s) to partition by. A partitioned dataset will be written if this is
            specified.
        partition_chunk_size_bytes
            Approximate size to split DataFrames within a single partition when
            writing.
        storage_options
            Options that indicate how to connect to a cloud provider.
        credential_provider
            Provide a function that can be called to provide cloud storage credentials.
        metadata
            A dictionary or callback to add key-values to the file-level Parquet
            metadata.
        arrow_schema
            Provide an Arrow schema to control the parquet schema.
        encryption
            Settings to encrypt the file with.
        mkdir
            Recursively create all the directories in the path.

        See Also
        --------
        DataFrame.write_parquet
        sink_parquet
        """
        if use_pyarrow:
            read(cast("LazyFrame", self)).write_parquet(
                file,
                compression=compression,
                compression_level=compression_level,
                statistics=statistics,
                row_group_size=row_group_size,
                data_page_size=data_page_size,
                use_pyarrow=True,
                pyarrow_options=pyarrow_options,
                metadata=metadata,
                encryption=encryption,
                mkdir=mkdir,
            )
            return
        target: str | Path | IO[bytes] | PartitionBy = file
        if partition_by is not None:
            if not isinstance(file, (str, Path)):
                msg = "expected file to be a `str` since partition-by is set"
                raise TypeError(msg)
            from pereg.io.partition import PartitionBy

            target = PartitionBy(
                normalize_filepath(file, check_not_directory=False),
                key=partition_by,
                approximate_bytes_per_file=partition_chunk_size_bytes,
            )
        cast("LazyFrame", self).sink_parquet(
            target,
            compression=compression or "uncompressed",
            compression_level=compression_level,
            statistics=statistics,
            row_group_size=row_group_size,
            data_page_size=data_page_size,
            storage_options=storage_options,
            credential_provider=credential_provider,
            metadata=metadata,
            arrow_schema=arrow_schema,
            encryption=encryption,
            mkdir=mkdir,
        )

    def write_database(
        self,
        table_name: str,
        connection: ConnectionOrCursor | str,
        *,
        if_table_exists: DbWriteMode = "fail",
        engine: DbWriteEngine | None = None,
        engine_options: dict[str, Any] | None = None,
    ) -> int:
        """
        Run the query, and write its result to a database.

        Parameters
        ----------
        table_name
            Schema-qualified name of the table to create or append to in the target
            SQL database.
        connection
            An existing SQLAlchemy or ADBC connection against the target database, or
            a URI string that will be used to instantiate such a connection.
        if_table_exists : {'append', 'replace', 'fail'}
            The insert mode.
        engine : {'sqlalchemy', 'adbc'}
            Select the engine to use for writing frame data.
        engine_options
            Additional options to pass to the insert method associated with the engine.

        See Also
        --------
        DataFrame.write_database
        """
        return read(cast("LazyFrame", self)).write_database(
            table_name,
            connection,
            if_table_exists=if_table_exists,
            engine=engine,
            engine_options=engine_options,
        )

    @unstable()
    def write_iceberg(
        self,
        target: str | pyiceberg.table.Table,
        mode: Literal["append", "overwrite"],
    ) -> None:
        """
        Run the query, and write its result to an Iceberg table.

        .. warning::
            This functionality is currently considered **unstable**. It may be
            changed at any point without it being considered a breaking change.

        Parameters
        ----------
        target
            Name of the table or the Table object representing an Iceberg table.
        mode : {'append', 'overwrite'}
            How to handle existing data.

        See Also
        --------
        DataFrame.write_iceberg
        sink_iceberg
        """
        read(cast("LazyFrame", self)).write_iceberg(target, mode)

    def write_delta(
        self,
        target: str | Path | deltalake.DeltaTable,
        *,
        mode: Literal["error", "append", "overwrite", "ignore", "merge"] = "error",
        storage_options: StorageOptionsDict | None = None,
        credential_provider: CredentialProviderFunction
        | Literal["auto"]
        | None = "auto",
        delta_write_options: dict[str, Any] | None = None,
        delta_merge_options: dict[str, Any] | None = None,
    ) -> deltalake.table.TableMerger | None:
        """
        Run the query, and write its result as delta table.

        Parameters
        ----------
        target
            URI of a table or a DeltaTable object.
        mode : {'error', 'append', 'overwrite', 'ignore', 'merge'}
            How to handle existing data.
        storage_options
            Extra options for the storage backends supported by `deltalake`.
        credential_provider
            Provide a function that can be called to provide cloud storage credentials.
        delta_write_options
            Additional keyword arguments while writing a Delta lake Table.
        delta_merge_options
            Keyword arguments which are required to `MERGE` a Delta lake Table.

        See Also
        --------
        DataFrame.write_delta
        sink_delta
        """
        return read(cast("LazyFrame", self)).write_delta(  # type: ignore[call-overload, misc]
            target,
            mode=mode,
            storage_options=storage_options,
            credential_provider=credential_provider,
            delta_write_options=delta_write_options,
            delta_merge_options=delta_merge_options,
        )
