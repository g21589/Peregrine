"""
Series whose values are not in memory yet.

A column of a deferred DataFrame, `df["x"]`, only remembers where it is from. An
operation that gives one value per row and cannot fail, such as `df["x"] * 2 > df["y"]`,
becomes an expression on the columns of the same DataFrame:

* `df.filter(df["x"] > 5)` runs like `df.filter(pl.col("x") > 5)`, so it reads `x` in
  parts and does not hold all of it.
* Results of other operations that work row by row are computed at once, and are kept
  compressed if they are large.
* Text can take much memory, so `n_unique`, `value_counts` and a few others go through
  it without holding all of it.
* Everything else reads the values into memory, and gives them to the method that Polars
  has for them. This includes all operations whose result could differ in any way, as in
  the last digits of a mean.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING, Any

import pereg._reexport as pl
from pereg import _deferred
from pereg import functions as F
from pereg._utils.environment import get_option
from pereg.datatypes import (
    Binary,
    Boolean,
    Categorical,
    Date,
    Datetime,
    Duration,
    Enum,
    Float64,
    Int128,
    Object,
    String,
    UInt128,
)
from pereg.exceptions import PolarsError

if TYPE_CHECKING:
    from collections.abc import Callable

    from pereg import DataFrame, DataType, Expr, LazyFrame, Series
    from pereg._deferred import Deferred
    from pereg._plr import PySeries
    from pereg._typing import PolarsDataType

# The longest expression, in operations. Loops could make it arbitrarily long.
MAX_OPERATIONS = 32

# How often a few of the values, or all, are read before they are kept in memory.
MAX_SLICES = 4
MAX_READS = 4

_COMPARISONS = {
    "eq": "__eq__",
    "neq": "__ne__",
    "gt": "__gt__",
    "lt": "__lt__",
    "gt_eq": "__ge__",
    "lt_eq": "__le__",
}
_ARITHMETIC = {
    "add": "__add__",
    "sub": "__sub__",
    "mul": "__mul__",
    "div": "__truediv__",
    "rem": "__mod__",
}


class DeferredSeries:
    """The values of a Series as an expression on columns of a deferred DataFrame."""

    def __init__(
        self,
        source: Deferred,
        expr: Expr,
        name: str,
        dtype: DataType,
        *,
        column: str | None = None,
        n_operations: int = 0,
    ) -> None:
        self.source = source
        # Has the name of the Series.
        self.expr = expr
        self.name = name
        self.dtype = dtype
        # The name in the source, if this is one of its columns.
        self.column = column
        self.n_operations = n_operations
        self._n_uses = 0
        self._n_slices = 0
        self._n_reads = 0
        self._is_cheap: bool | None = None

    def __len__(self) -> int:
        return self.source.height

    def rename(self, name: str) -> DeferredSeries:
        renamed = DeferredSeries(
            self.source,
            self.expr.alias(name),
            name,
            self.dtype,
            column=self.column,
            n_operations=self.n_operations,
        )
        renamed._n_uses = self._n_uses
        return renamed

    def contents(self) -> PySeries:
        """Read or compute the values."""
        if self.column is not None:
            s = self.source.column(self.column)
            return (s if s.name == self.name else s.alias(self.name))._s
        return self._run(self._plan().select(self.expr))._s

    def read_again(self) -> bool:
        """Return whether to read the values again for each use, not to keep them."""
        self._n_reads += 1
        return self._n_reads <= MAX_READS

    def _run(self, plan: LazyFrame) -> Series:
        return _deferred.match_chunks(_deferred.run(plan), plan)

    def _plan(self) -> LazyFrame:
        return self.source.plan_for(self.expr.meta.root_names())

    def inline(self) -> Expr | None:
        """
        Return the expression, to be computed as a part of another operation.

        Returns `None` if the values are better kept, as the program uses them again.
        """
        if self.column is None and not self._compute_again():
            return None
        return self.expr

    def _compute_again(self) -> bool:
        self._n_uses += 1
        if self._n_uses == 1:
            return True
        if self._is_cheap is None:
            plan = self.source._plan.select(self.expr)
            self._is_cheap = plan._ldf.height_if_cheap() is not None
        return self._is_cheap

    def compute(self, expr: Expr, *, n_operations: int = 1) -> Series | None:
        """
        Return the values of an expression on the source.

        Returns `None` if they have to be computed from values in memory.
        """
        n_operations += self.n_operations
        if n_operations > MAX_OPERATIONS:
            return None
        try:
            name = expr.meta.output_name()
            plan = self.source._plan.select(expr)
            deferral = plan._ldf.deferral()
            if deferral is None:
                return None
            _, can_defer, _ = deferral
            schema = plan.collect_schema()
            if can_defer:
                return series(
                    DeferredSeries(
                        self.source,
                        expr,
                        name,
                        schema[name],
                        n_operations=n_operations,
                    )
                )
            meta, source_schema = expr.meta, self.source.schema
            if not (
                meta.is_row_separable(schema=source_schema)
                and meta.is_length_preserving(schema=source_schema)
            ):
                return None
            return _deferred.run_and_keep(self._plan().select(expr)).to_series()
        except PolarsError:
            # The operation on the values gives the usual error.
            return None

    def dispatch(self, function: Callable[[Expr], Expr]) -> Series | None:
        """Apply a function that takes the values as an expression."""
        if (expr := self.inline()) is None:
            return None
        return self.compute(function(expr))

    def reduce(self, function: Callable[[Expr], Expr]) -> Any:
        """Return a single value that is computed from the values."""
        return _deferred.run(self._plan().select(function(self.expr))).item()

    def is_text(self) -> bool:
        """Return whether the values can take much more memory than numbers."""
        return self.dtype in (String, Binary)

    def cast(self, dtype: PolarsDataType, *, strict: bool) -> Series | None:
        if self.dtype.is_nested():
            # A plan leaves out casts to the same type, but these also drop the values
            # behind nulls.
            return None
        # These casts cannot fail.
        strict = strict and not (self.dtype.is_integer() and dtype == Float64)
        return self.dispatch(lambda expr: expr.cast(dtype, strict=strict))

    def slice(self, offset: int, length: int | None) -> Series | None:
        """Return a few of the values, or `None` if the program needs more of them."""
        if length is None or length < 0 or length > _deferred.MAX_SLICE_ROWS:
            return None
        self._n_slices += 1
        if self._n_slices > MAX_SLICES:
            return None
        return self._run(self._plan().select(self.expr).slice(offset, length))

    def filter(self, predicate: Series) -> Series | None:
        """Return the values where another Series is true."""
        other = predicate._deferred
        if other is None or other.source is not self.source or other.dtype != Boolean:
            return None
        if (expr := self.inline()) is None or (mask := other.inline()) is None:
            return None
        plan = self.source.plan_for([*expr.meta.root_names(), *mask.meta.root_names()])
        return _deferred.run_and_keep(plan.filter(mask).select(expr)).to_series()

    def to_frame(self) -> DataFrame:
        plan = self._plan().select(self.expr)
        df = _deferred.collect(plan)
        return _deferred.run_and_keep(plan) if df is None else df

    def value_counts(
        self, *, sort: bool, parallel: bool, name: str, normalize: bool
    ) -> DataFrame | None:
        """Count the values without holding all of them, or return `None`."""
        if (
            not self.is_text()
            or parallel
            or name in (self.name, _deferred.ROW_INDEX, _deferred.POSITION)
            or (expr := self.inline()) is None
        ):
            return None
        df = self._groups(expr, F.len().alias(name))
        if normalize:
            # Dividing by a single number would round in another way.
            length = pl.Series([float(len(self))]).new_from_index(0, df.height)
            df = df.with_columns((df.to_series(1).cast(Float64) / length).alias(name))
        return df.sort(name, descending=True, multithreaded=False) if sort else df

    def unique(self) -> Series | None:
        """Return the unique values without holding all, or `None`."""
        if not self.is_text() or (expr := self.inline()) is None:
            return None
        return self._groups(expr).to_series()

    def _groups(self, expr: Expr, *aggregations: Expr) -> DataFrame:
        """Aggregate groups of equal values, in the order in which these first occur."""
        first, value = _deferred.ROW_INDEX, _deferred.POSITION
        rows = self._plan().select(expr.alias(value)).with_row_index(first)
        groups = rows.group_by(value).agg(*aggregations, F.col(first).min())
        df = _deferred.run(groups.sort(first).drop(first))
        df.columns = [self.name, *df.columns[1:]]
        return df

    def zip_with(self, mask: Series, other: Series) -> Series | None:
        """Return these values where the mask is true, and `other` elsewhere."""
        if (condition := mask._deferred) is None or (that := other._deferred) is None:
            return None
        if (
            condition.source is not self.source
            or that.source is not self.source
            or condition.dtype != Boolean
            or that.dtype != self.dtype
        ):
            return None
        exprs = [d.inline() for d in (condition, self, that)]
        if any(expr is None for expr in exprs):
            return None
        predicate, *values = exprs
        expr = F.when(predicate).then(values[0]).otherwise(values[1])  # type: ignore[arg-type]
        n_operations = 1 + condition.n_operations + that.n_operations
        return self.compute(expr.alias(self.name), n_operations=n_operations)

    def as_str(self) -> str | None:
        """Return the text that displays the Series, reading only what it shows."""
        n = int(get_option("POLARS_FMT_MAX_ROWS") or 10)
        n = n // 2 + 1
        if n < 1 or len(self) <= 2 * n:
            return None
        plan = self._plan().select(self.expr)
        first, last = plan.slice(0, n), plan.slice(-n, n)
        rows = [_deferred.run(part).to_series() for part in (first, last)]
        text: str = rows[0].append(rows[1])._s.as_str()
        shown = f"shape: ({2 * n:_},)"
        if not text.startswith(shown):
            return None
        return f"shape: ({len(self):_},)" + text.removeprefix(shown)


def series(deferred: DeferredSeries) -> Series:
    """Return a Series with the given values."""
    s = pl.Series.__new__(pl.Series)
    s._deferred = deferred
    return s


def column(source: Deferred, name: str) -> Series:
    """Return a column of a deferred DataFrame."""
    dtype = source.schema.get(name)
    if (
        dtype is None
        or dtype == Object
        or isinstance(source, _deferred.Part)
        or source._contents is not None
        or _deferred._is_pattern(name)
    ):
        return source.column(name)
    return series(DeferredSeries(source, F.col(name), name, dtype, column=name))


def bind_predicates(
    source: Deferred | None, predicates: tuple[Any, ...]
) -> tuple[Any, ...]:
    """Replace boolean Series that depend on the source by expressions."""
    return tuple(
        bind(source, (value,), {})[0][0]
        if isinstance(value, pl.Series) and value.dtype == Boolean
        else value
        for value in predicates
    )


def bind(
    source: Deferred | None, exprs: tuple[Any, ...], named: dict[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Replace Series that depend on the source by expressions on its columns."""
    if source is None:
        return exprs, named
    return (
        tuple(_bind_one(source, expr) for expr in exprs),
        {name: _bind_one(source, expr) for name, expr in named.items()},
    )


# Not a function inside of `bind`: that would refer to itself and to the source, and so
# keep the contents of the source in memory until the garbage collector finds the cycle.
def _bind_one(source: Deferred, value: Any) -> Any:
    if isinstance(value, pl.Series):
        deferred = value._deferred
        if deferred is not None and deferred.source is source:
            expr = deferred.inline()
            return value if expr is None else expr
    elif type(value) in (list, tuple):
        return type(value)(_bind_one(source, v) for v in value)
    return value


def _scalar(value: Any, dtype: DataType) -> Expr | None:
    """Return a literal of the given type, or `None` if the value does not fit."""
    kind = type(value)
    if kind is bool:
        fits = dtype == Boolean
    elif kind is int and dtype.is_integer():
        if dtype in (Int128, UInt128):
            return None
        bits = int(str(dtype).lstrip("UInt"))
        if dtype.is_signed_integer():
            fits = -(2 ** (bits - 1)) <= value < 2 ** (bits - 1)
        else:
            fits = 0 <= value < 2**bits
    elif kind in (int, float):
        fits = dtype.is_float()
        value = float(value) if fits else value
    elif kind is str:
        fits = dtype == String
    elif kind is date:
        fits = dtype == Date
    elif kind is datetime:
        fits = isinstance(dtype, Datetime) and value.tzinfo is dtype.time_zone is None
    elif kind is timedelta:
        fits = isinstance(dtype, Duration)
    else:
        fits = False
    return F.lit(value, dtype=dtype) if fits else None


def _is_number(dtype: DataType) -> bool:
    return dtype.is_integer() or dtype.is_float()


def _combine(s: Series, other: Any, op: str, *, swap: bool = False) -> Series | None:
    """Return the result of an operator, or `None` if this needs the values."""
    if (left := s._deferred) is None or op not in _ARITHMETIC | _COMPARISONS:
        return None
    dtype = left.dtype
    n_operations = 1
    if isinstance(other, pl.Series):
        right = other._deferred
        if right is None or right.source is not left.source:
            return None
        if not (
            (_is_number(dtype) and _is_number(right.dtype))
            or (
                op in _COMPARISONS
                and dtype == right.dtype
                and not dtype.is_nested()
                and dtype not in (Categorical, Enum)
            )
        ):
            return None
        n_operations += right.n_operations
        if (right_expr := right.inline()) is None:
            return None
    else:
        if op in _ARITHMETIC and not _is_number(dtype):
            return None
        if type(other) is float and dtype.is_integer():
            dtype = Float64()
        elif op == "div" and dtype.is_integer():
            dtype = Float64()
        if (scalar := _scalar(other, dtype)) is None:
            return None
        right_expr = scalar
    if (left_expr := left.inline()) is None:
        return None
    if left.dtype.is_integer() and (op == "div" or dtype == Float64):
        left_expr = left_expr.cast(Float64, strict=False)
    if swap:
        left_expr, right_expr = right_expr, left_expr
    method = (_ARITHMETIC | _COMPARISONS)[op]
    expr = getattr(left_expr, method)(right_expr).alias(s.name)
    return left.compute(expr, n_operations=n_operations)


def compare(s: Series, other: Any, op: str) -> Series | None:
    if other is None or (
        # These return the values themselves.
        s.dtype == Boolean and isinstance(other, bool)
    ):
        return None
    return _combine(s, other, op)


def arithmetic(s: Series, other: Any, op: str, *, swap: bool = False) -> Series | None:
    return _combine(s, other, op, swap=swap)


def logic(s: Series, other: Series, op: str) -> Series | None:
    left, right = s._deferred, other._deferred
    if (
        left is None
        or right is None
        or right.source is not left.source
        or left.dtype != Boolean
        or right.dtype != Boolean
        or (left_expr := left.inline()) is None
        or (right_expr := right.inline()) is None
    ):
        return None
    expr = getattr(left_expr, op)(right_expr).alias(s.name)
    return left.compute(expr, n_operations=1 + right.n_operations)
