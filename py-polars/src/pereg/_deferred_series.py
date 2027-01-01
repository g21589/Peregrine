"""
Series whose values are not in memory yet.

A column of a deferred DataFrame, `df["x"]`, only remembers where it is from. An
operation that gives one value per row and cannot fail, such as `df["x"] * 2 > df["y"]`,
becomes an expression on the columns of the same DataFrame:

* `df.filter(df["x"] > 5)` runs like `df.filter(pl.col("x") > 5)`, so it reads `x` in
  parts and does not hold all of it.
* Results of other operations that work row by row are computed at once, and are kept
  compressed if they are large.
* Aggregations such as `max` and `sum` go through the values without holding all of
  them. Sums of floats add up in the same order as in memory.
* Text can take much memory, so `value_counts` and a few others go through it without
  holding all of it.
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
    Decimal,
    Duration,
    Enum,
    Float16,
    Float32,
    Float64,
    Int8,
    Int16,
    Int32,
    Int64,
    Int128,
    Null,
    Object,
    String,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    UInt128,
)
from pereg.exceptions import PolarsError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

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
# What works the same for decimals. Others can fail, or round.
_EXACT = {"add", "sub", "mul", *_COMPARISONS}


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

    def has_dropped(self, function: str) -> bool | None:
        """
        Return whether `drop_nulls` or `drop_nans` leaves out floating point values.

        The chunks of its result decide the last digits of sums. If it leaves out
        nothing, they stay the same, otherwise those of a plan differ from Polars.
        """
        if not self.dtype.is_float() or function not in ("drop_nulls", "drop_nans"):
            return None
        is_null = function == "drop_nulls"
        dropped = self.expr.is_null() if is_null else self.expr.is_nan()
        any_dropped: bool = _deferred.run(self._plan().select(dropped.any())).item()
        return any_dropped

    def values(self) -> PySeries | None:
        """
        Read or compute the values in one piece, or return `None`.

        For operations that would put the chunks of the contents together, which takes
        up the memory of the values twice.
        """
        if self.source._contents is not None or self.dtype == Object:
            return None
        plan = self.to_plan()
        return plan._ldf.read_in_one_chunk(len(self))

    def to_numpy(self, *, writable: bool, for_pandas: bool = False) -> Any:
        """Convert numbers without holding them twice, or return `None`."""
        if (
            self.source._contents is not None
            or not (self.dtype.is_integer() or self.dtype.is_float())
            or self.dtype in (Int128, UInt128, Float16)
        ):
            return None
        values, has_nulls = self.to_plan()._ldf.read_with_nan(len(self), not for_pandas)
        # NumPy may write to values that have been copied.
        return values.to_numpy_owned(
            writable or has_nulls or not (for_pandas or self.is_single_chunk())
        )

    def is_single_chunk(self) -> bool:
        if self.column is not None and self.source._rechunk:
            return True
        return self.to_plan()._ldf.is_single_chunk()

    def _run(self, plan: LazyFrame) -> Series:
        s = _deferred.match_chunks(_deferred.run(plan), plan)
        if self.source._rechunk and self.expr.meta.is_row_separable(
            schema=self.source.schema
        ):
            return s.rechunk()
        return s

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
            meta, source_schema = expr.meta, self.source.schema
            if not meta.is_length_preserving(schema=source_schema):
                return None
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
            if not meta.is_row_separable(schema=source_schema):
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

    def reduce(self, function: str, *args: Any) -> Any:
        """
        Return the result of a method of `PySeries` that aggregates the values.

        Holds only a part of the values at a time, unless the result could differ.
        """
        expr, dtype = self.expr, self.dtype
        is_plain = dtype.is_numeric() or dtype.is_temporal() or dtype == Boolean
        aggregation: Expr | None = None
        if is_plain or self.is_text():
            if function in ("min", "max", "null_count", "n_unique"):
                aggregation = getattr(expr, function)()
            elif function == "has_nulls":
                aggregation = expr.null_count() > 0
        if dtype == Boolean and function in ("any", "all"):
            aggregation = getattr(expr, function)(ignore_nulls=args[0])
        if function == "sum" and (
            dtype.is_integer()
            or dtype.is_decimal()
            or dtype == Boolean
            or isinstance(dtype, Duration)
        ):
            aggregation = expr.sum()
        if (
            _is_number(dtype)
            and function in ("median", "arg_min", "arg_max", "approx_n_unique")
        ) or (
            dtype.is_integer()
            and function in ("bitwise_and", "bitwise_or", "bitwise_xor")
        ):
            aggregation = getattr(expr, function)()
        if aggregation is not None:
            return _deferred.run(self._plan().select(aggregation)).item()

        if not self.source._rechunk and (
            dtype == Float64
            or (
                dtype.is_integer()
                and dtype not in (Int128, UInt128)
                and function != "sum"
            )
        ):
            plan = self._plan().select(expr)
            is_known, value = plan._ldf.reduce_column(function, args)
            if is_known:
                return value
        return getattr(self.contents(), function)(*args)

    def quantile(self, quantile: Any, interpolation: Any) -> float | None:
        aggregation = self.expr.quantile(quantile, interpolation)
        result: float | None = _deferred.run(self._plan().select(aggregation)).item()
        return result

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

    def to_plan(self) -> LazyFrame:
        return self._plan().select(self.expr)

    def sort(self, *, descending: bool, nulls_last: bool) -> Series | None:
        if self.dtype.is_nested() or self.dtype in (Null, Float16):
            return None
        expr = self.expr.sort(descending=descending, nulls_last=nulls_last)
        result = _store(self._plan().select(expr)).to_series()
        # The engines flag columns of nulls in different ways.
        is_all_null = len(result) > 0 and result.item(0 if nulls_last else -1) is None
        return None if is_all_null else result

    def set(self, mask: Series, value: Series) -> Series | None:
        """Return these values with others where the mask is true."""
        if (
            (condition := mask._deferred) is None
            or condition.source is not self.source
            or condition.dtype != Boolean
            or (
                (new := value.item()) is not None
                and (literal := _scalar(new, self.dtype)) is None
            )
            or self.dtype.is_nested()
        ):
            return None
        if new is None:
            literal = F.lit(None, dtype=self.dtype)
        exprs = [d.inline() for d in (condition, self)]
        if any(expr is None for expr in exprs):
            return None
        predicate, values = exprs
        expr = F.when(predicate).then(literal).otherwise(values)  # type: ignore[arg-type]
        return self.compute(
            expr.alias(self.name), n_operations=1 + condition.n_operations
        )

    def to_frame(self) -> DataFrame:
        return _store(self.to_plan())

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


def _store(plan: LazyFrame) -> DataFrame:
    """Return the result of an eager operation, deferred if it is large."""
    df = _deferred.collect(plan)
    return _deferred.run_and_keep(plan) if df is None else df


def replace(s: Series, new: Series) -> None:
    """Give a Series the values of another one."""
    if new._deferred is None:
        s._s = new._s
        s._deferred = None
    else:
        s._deferred = new._deferred
        s.__dict__.pop("_s", None)


def append(s: Series, other: Series, *, rechunk: bool) -> bool:
    """Add the values of another Series, or return `False` if that needs the values."""
    if (
        (s._deferred is None and other._deferred is None)
        or (dtype := s.dtype) != other.dtype
        or dtype.is_nested()
        or dtype in (Object, Categorical, Enum, Null)
    ):
        return False
    if not rechunk and any(
        part._deferred is not None and part._deferred.source._rechunk
        for part in (s, other)
    ):
        # The plan does not know that these have one chunk.
        return False
    parts = [s.to_frame(), other.alias(s.name).to_frame()]
    df = _deferred.concat(parts, rechunk=rechunk)
    if df is None:
        return False
    replace(s, df.to_series())
    return True


def equals(s: Series, other: Series, *, null_equal: bool) -> bool | None:
    """Compare all values, or return `None` if that needs the values."""
    if (
        (s._deferred is None and other._deferred is None)
        or len(s) != len(other)
        or not (
            (_is_number(s.dtype) and _is_number(other.dtype))
            or (
                s.dtype == other.dtype
                and not s.dtype.is_nested()
                and s.dtype not in (Object, Categorical, Enum, Null)
            )
        )
        or (df := frame_from_columns({"a": s, "b": other})) is None
    ):
        return None
    left, right = F.col("a"), F.col("b")
    numbers = df.select(
        n_nulls=left.null_count() + right.null_count(),
        same=left.eq_missing(right).all(),
    )
    n_nulls, same = numbers.row(0)
    return bool(same) and (null_equal or n_nulls == 0)


def shrink_dtype(s: Series) -> Series | None:
    """Return the values as the smallest type that holds them, or `None`."""
    if (deferred := s._deferred) is None or not _is_number(dtype := s.dtype):
        return None
    if dtype.is_float():
        return s.cast(Float32, strict=False)
    if (expr := deferred.inline()) is None:
        return None
    plan = deferred._plan().select(low=expr.min(), high=expr.max())
    low, high = (value or 0 for value in _deferred.run(plan).row(0))
    if dtype.is_unsigned_integer():
        for bits, smaller in ((8, UInt8), (16, UInt16), (32, UInt32), (64, UInt64)):
            if high < 2**bits:
                return s.cast(smaller, strict=False)
    else:
        for bits, smaller in ((8, Int8), (16, Int16), (32, Int32), (64, Int64)):
            if -(2 ** (bits - 1)) <= low and high < 2 ** (bits - 1):
                return s.cast(smaller, strict=False)
    return s.clone()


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


def frame_from_columns(data: Mapping[str, Any]) -> DataFrame | None:
    """
    Return a DataFrame with these columns, deferred if possible.

    Returns `None` if the caller has to do this: none is deferred, or this fails.
    """
    columns = list(data.values())
    if (
        not all(isinstance(s, pl.Series) for s in columns)
        or not any(s._deferred is not None for s in columns)
        or len({len(s) for s in columns}) > 1
        or not all(isinstance(name, str) for name in data)
    ):
        return None
    groups: list[tuple[Deferred | None, dict[str, Series]]] = []
    for name, s in data.items():
        source = None if s._deferred is None else s._deferred.source
        if not groups or groups[-1][0] is not source:
            groups.append((source, {}))
        groups[-1][1][name] = s
    dfs = [
        pl.DataFrame(group)
        if source is None
        else _deferred.frame(source).select(
            [s.alias(name) for name, s in group.items()]
        )
        for source, group in groups
    ]
    return dfs[0] if len(dfs) == 1 else _deferred.concat_horizontal(dfs)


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


def only_number(s: Series) -> Expr | None:
    """Return a literal for a number that is the only value of a Series."""
    if len(s) != 1 or not _is_number(s.dtype) or s.dtype in (Int128, UInt128):
        return None
    value = s.item()
    return None if value is None else F.lit(value, dtype=s.dtype)


def _combine(s: Series, other: Any, op: str, *, swap: bool = False) -> Series | None:
    """Return the result of an operator, or `None` if this needs the values."""
    if op not in _ARITHMETIC | _COMPARISONS:
        return None
    if (left := s._deferred) is None:
        # The only value of a Series is combined with every value of the other.
        if (
            swap
            or not isinstance(other, pl.Series)
            or (right := other._deferred) is None
            or (left_expr := only_number(s)) is None
            or not _is_number(right.dtype)
            or (right_expr := right.inline()) is None
        ):
            return None
        if s.dtype.is_integer() and op == "div":
            left_expr = left_expr.cast(Float64, strict=False)
        method = (_ARITHMETIC | _COMPARISONS)[op]
        expr = getattr(left_expr, method)(right_expr).alias(s.name)
        return right.compute(expr)
    dtype = left.dtype
    n_operations = 1
    if isinstance(other, pl.Series):
        right = other._deferred
        if right is not None and right.source is not left.source:
            return None
        if not (
            (_is_number(dtype) and _is_number(other.dtype))
            or (op in _EXACT and dtype.is_decimal() and other.dtype.is_decimal())
            or (
                op in _COMPARISONS
                and dtype == other.dtype
                and not dtype.is_nested()
                and dtype not in (Categorical, Enum)
            )
        ):
            return None
        if right is not None:
            n_operations += right.n_operations
        value = only_number(other) if right is None else right.inline()
        if value is None:
            return None
        right_expr = value
    elif dtype.is_decimal():
        if op not in _EXACT or type(other) is not int or abs(other) >= 2**63:
            return None
        right_expr = F.lit(other, dtype=Int64).cast(Decimal(38, 0))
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
