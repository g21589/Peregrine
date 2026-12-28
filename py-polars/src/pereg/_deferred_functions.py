"""
Calls of functions of the user on whole columns that are not in memory.

The engine reads all arguments of `map_batches`, `fold` and similar functions into
memory before it calls the function of the user, and holds them until it has the result.
Here the function gets Series, or a DataFrame, that are deferred, so that it takes only
the memory that it needs for its own operations.

Whatever is unusual, such as an error or a result of another type or length, is left to
the engine: it runs the plan with functions that return again what the functions of the
user have returned, as these can have side effects.
"""

from __future__ import annotations

from itertools import cycle
from typing import TYPE_CHECKING, Any

import pereg._reexport as pl
from pereg import _deferred, _deferred_blocks, _deferred_series
from pereg._utils.wrap import wrap_expr, wrap_ldf
from pereg.datatypes import Struct

if TYPE_CHECKING:
    from collections.abc import Callable

    from pereg import DataFrame, Expr, LazyFrame, Series
    from pereg._plr import PyFunctionCall, PyLazyFrame
    from pereg._typing import EngineType

RESULT = "__PEREG_RESULT_"


class _UnusualResultError(Exception):
    """The engine has to deal with what a function has returned."""


class _Recorded:
    """A function of the user that remembers what it did."""

    def __init__(self, function: Callable[..., Any]) -> None:
        self.function = function
        self.outcomes: list[tuple[Any, Exception | None]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        try:
            result = self.function(*args, **kwargs)
        except Exception as error:
            self.outcomes.append((None, error))
            raise
        self.outcomes.append((result, None))
        return result

    def again(self) -> Callable[..., Any]:
        """Return a function that does the same without calling that of the user."""
        if not self.outcomes:
            return self.function
        outcomes = cycle(self.outcomes)

        def function(*args: Any, **kwargs: Any) -> Any:  # noqa: ARG001
            result, error = next(outcomes)
            if error is not None:
                raise error
            return result

        return function


def call(plan: LazyFrame) -> DataFrame | None:
    """
    Return the result of an eager operation whose expressions call Python functions.

    Returns `None` if there are no such calls, or if the engine has to make them.
    """
    if (calls := plan._ldf.function_calls()) is None:
        return None
    source = _deferred.collect(wrap_ldf(calls.input()))
    if source is None or (deferred := source._deferred) is None:
        return None
    if deferred._height is None and deferred._contents is None:
        # Counting the rows first would compute them twice.
        source = _deferred.run_and_keep(deferred.plan())
    if _deferred_blocks._contents(source) is None:
        return None

    calls_, functions = calls.calls(), []
    for c in calls_:
        if (wrapper := _wrapper(c)) is None:
            return None
        functions.append(_Recorded(wrapper.function))
    results = []
    try:
        for c, function in zip(calls_, functions, strict=True):
            arguments = [_argument(source, wrap_expr(e)) for e in c.arguments]
            result = _evaluate(c, function, arguments)
            is_alone = calls.is_select and len(calls_) == 1
            _check_length(c, len(result), source.height, is_alone=is_alone)
            results.append(result)
        if (df := _assemble(calls, calls_, source, results)) is not None:
            return df
    except Exception:
        # The engine raises the usual error.
        pass
    if not any(function.outcomes for function in functions):
        return None
    replacements = [
        _wrapper(c).with_function(function.again())  # type: ignore[union-attr]
        for c, function in zip(calls_, functions, strict=True)
    ]
    replaced = calls.with_functions(replacements)
    assert replaced is not None
    return _deferred.run_and_keep(wrap_ldf(replaced))


def _check_length(
    call: PyFunctionCall, length: int, height: int, *, is_alone: bool
) -> None:
    """Raise if the engine would not take a result of this length as it is."""
    if call.returns_scalar:
        is_usual = length == 1
    else:
        is_usual = length == height or (is_alone and not call.is_elementwise)
    if not is_usual:
        raise _UnusualResultError


def _wrapper(call: PyFunctionCall) -> Any:
    """Return the wrapper of the Python function, or `None` if it has another one."""
    from pereg.functions.lazy import _fold_wrapper, _map_batches_wrapper

    kind = _map_batches_wrapper if call.kind == "batches" else _fold_wrapper
    return call.function if type(call.function) is kind else None


def _argument(source: DataFrame, expr: Expr) -> Series:
    """Return an argument of a function, deferred if possible."""
    deferred = source._deferred
    names = expr.meta.root_names()
    if deferred is not None and names:
        if expr.meta.is_column():
            return _deferred_series.column(deferred, names[0])
        schema = deferred.schema
        if expr.meta.is_row_separable(schema=schema) and expr.meta.is_length_preserving(
            schema=schema
        ):
            values = _deferred_series.DeferredSeries(
                deferred, expr, expr.meta.output_name(), schema[names[0]]
            )
            if (s := values.compute(expr)) is not None:
                return s
    return source.select(expr).to_series()


def _evaluate(
    call: PyFunctionCall, function: _Recorded, arguments: list[Series]
) -> Series:
    if call.kind == "batches":
        wrapper = _wrapper(call).with_function(function)
        result: Series = wrapper.evaluate(arguments, return_dtype=call.dtype)
        if result.dtype != call.dtype:
            raise _UnusualResultError
        return result

    accumulator, *others = arguments
    if call.kind == "fold":
        for s in others:
            accumulator = _next(function, accumulator, s)
        if call.given_dtype is not None and accumulator.dtype != call.given_dtype:
            raise _UnusualResultError
        return _with_dtype(accumulator, call.dtype)

    assert isinstance(call.dtype, Struct)
    fields = iter(call.dtype.fields)
    results = {}
    if call.include_init:
        results[accumulator.name] = accumulator
        next(fields)
    for s, field in zip(others, fields, strict=True):
        accumulator = _next(function, accumulator, s)
        if (call.returns_scalar and len(accumulator) != 1) or (
            call.given_dtype is not None and accumulator.dtype != call.given_dtype
        ):
            raise _UnusualResultError
        accumulator = _with_dtype(accumulator, field.dtype).alias(s.name)
        results[s.name] = accumulator
    if (
        len(results) < len(call.dtype.fields)
        or len({len(s) for s in results.values()}) > 1
    ):
        raise _UnusualResultError
    df = _deferred_series.frame_from_columns(results)
    struct = (pl.DataFrame(results) if df is None else df).to_struct(accumulator.name)
    if struct.dtype != call.dtype:
        raise _UnusualResultError
    return struct


def _next(function: _Recorded, accumulator: Series, s: Series) -> Series:
    result = function(accumulator.clone(), s)
    if not isinstance(result, pl.Series):
        raise _UnusualResultError
    return result


def _with_dtype(s: Series, dtype: Any) -> Series:
    return s if s.dtype == dtype else s.cast(dtype, strict=False)


def _assemble(
    calls: Any, calls_: list[PyFunctionCall], source: DataFrame, results: list[Series]
) -> DataFrame:
    """Return the result of the operation, given those of its functions."""
    if calls.is_complete and not any(c.returns_scalar for c in calls_):
        columns = {}
        for c, s in zip(calls_, results, strict=True):
            assert c.output_name is not None
            columns[c.output_name] = s.alias(c.output_name)
        if not calls.is_select:
            return source.with_columns(*columns.values())
        df = _deferred_series.frame_from_columns(columns)
        return pl.DataFrame(columns) if df is None else df

    added, replacements = [], []
    for i, (c, s) in enumerate(zip(calls_, results, strict=True)):
        if c.returns_scalar:
            replacements.append(s._s)
        else:
            name = f"{RESULT}{i}"
            added.append(s.alias(name))
            replacements.append(name)
    df = source.with_columns(added) if added else source
    plan = wrap_ldf(calls.with_results(df._lazy()._ldf, replacements))
    result = _deferred.collect(plan)
    return _deferred.run_and_keep(plan) if result is None else result


def call_on_frame(ldf: PyLazyFrame, engine: EngineType) -> DataFrame | None:
    """
    Return the result of a query that ends with a function on a whole DataFrame.

    Returns `None` for other queries.
    """
    if (call := ldf.frame_function_call()) is None:
        return None
    input_, function, schema, validate_output, is_deferred = call
    df = _deferred.collect(wrap_ldf(input_)) if is_deferred else None
    if df is None:
        df = _deferred.collect_query(input_, engine)
    columns = list((df.schema if schema is None else schema).items())
    recorded = _Recorded(function)
    try:
        result = recorded(df)
    except Exception:
        pass
    else:
        if isinstance(result, pl.DataFrame) and (
            not validate_output or list(result.schema.items()) == columns
        ):
            return result
    # Raises the usual error.
    again = ldf.with_frame_function(df._lazy()._ldf, recorded.again())
    return _deferred.collect_query(again, engine, call_functions=False)
