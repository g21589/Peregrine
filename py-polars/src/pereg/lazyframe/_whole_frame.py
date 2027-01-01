"""
Steps of a query that need a whole DataFrame.

Some operations cannot be written as a plan: the columns of a pivot follow from the
data, and a sample is drawn from rows that have to be counted first. Here they are a
source of the query, which runs the operation of the DataFrame when it is read. Like
everything else in a query, nothing runs before its result, or its schema, is needed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pereg._reexport as pl
from pereg import _deferred
from pereg.schema import Schema
from pereg.selectors import by_name

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from pereg import DataFrame, LazyFrame
    from pereg._typing import SchemaDict


class WholeFrame:
    """
    A function that returns a DataFrame, as a source of a query.

    The function gets the names of the columns and the number of rows that the query
    needs, `None` for all. It may return more.
    """

    def __init__(
        self,
        function: Callable[[list[str] | None, int | None], DataFrame],
        schema: Callable[[], SchemaDict] | None,
    ) -> None:
        self._function = function
        self._schema = schema
        # The result, if it was computed to find out its schema.
        self._result: DataFrame | None = None

    def run(
        self, columns: list[str] | None = None, n_rows: int | None = None
    ) -> DataFrame:
        # The query runs again each time that it is collected, so do not keep this.
        df, self._result = self._result, None
        return self._function(columns, n_rows) if df is None else df

    def schema(self) -> Schema:
        """Return the schema of the result, which may need the result itself."""
        if self._schema is not None:
            return Schema(self._schema())
        if (df := self._result) is None:
            df = self._result = self._function(None, None)
        return df.schema

    def scan(
        self,
        with_columns: list[str] | None,
        predicate: bytes | None,  # noqa: ARG002
        n_rows: int | None,
        batch_size: int | None,
    ) -> tuple[Iterator[DataFrame], bool]:
        """Read the result for a query, which still has to apply the predicate."""
        return self._read(with_columns, n_rows, batch_size), False

    def _read(
        self, columns: list[str] | None, n_rows: int | None, batch_size: int | None
    ) -> Iterator[DataFrame]:
        df = self.run(columns, n_rows)
        if columns is not None:
            df = df.select(by_name(columns))
        if n_rows is not None:
            df = df.head(n_rows)
        if df._deferred is None:
            yield df
            return
        from pereg.lazyframe.opt_flags import QueryOptFlags

        # It stays compressed, or in its files. An empty result has no batches.
        yield from df._lazy().collect_batches(
            chunk_size=batch_size,
            engine="streaming",
            optimizations=QueryOptFlags._eager(),
        )

    def lazy(self, name: str) -> LazyFrame:
        """Return a query for the result, which `name` describes in its plan."""

        def scan(_lf: LazyFrame, _schema: Schema) -> LazyFrame:
            return pl.LazyFrame._scan_python_function(
                self.schema(), self.scan, explain_name=name
            )

        # This asks for the schema only when the query is planned. A function that
        # returns the schema could do the same, but would change the types of errors.
        lf = pl.LazyFrame().pipe_with_schema(scan)
        # A query that uses this twice has to get the same rows, such as of a sample.
        lf = lf.cache()
        lf._whole_frame = (lf._ldf, self)
        return lf


def whole_frame(lf: LazyFrame) -> WholeFrame | None:
    """Return the operation of which this is the result, without any further ones."""
    if (whole := lf._whole_frame) is None or whole[0] is not lf._ldf:
        return None
    return whole[1]


def snapshot(lf: LazyFrame) -> LazyFrame:
    """Return a LazyFrame that stays the same when this one is changed in place."""
    copy = pl.LazyFrame._from_pyldf(lf._ldf)
    copy._whole_frame = lf._whole_frame
    return copy


def read(lf: LazyFrame, columns: Sequence[str] | None = None) -> DataFrame:
    """
    Run a query once, and return its result or some columns of it.

    Files that are only scanned stay where they are, as for a DataFrame.
    """
    if (df := _deferred.read_files(lf, lambda scan: scan)) is not None:
        return df if columns is None else df.select(by_name(columns))
    return (lf if columns is None else lf.select(by_name(columns))).collect()


def on_whole_frame(
    lf: LazyFrame,
    name: str,
    function: Callable[[DataFrame], Any],
    *,
    keeps_schema: bool = False,
    schema: Callable[[], SchemaDict] | None = None,
    needs: Sequence[str] | None = None,
) -> LazyFrame:
    """
    Apply a function to the result of a query when it is needed.

    Parameters
    ----------
    lf
        The query.
    name
        Describes the function in the plan.
    function
        Gets the result as a DataFrame and returns another one.
    keeps_schema
        Whether the function returns the same columns with the same data types.
    schema
        Returns the schema of what the function returns, if this is not known from the
        query, but without running it.
    needs
        Columns that the function needs whichever the query reads later. The function
        then need not get the others. `None` if it needs all.
    """
    source = snapshot(lf)

    def run(columns: list[str] | None, n_rows: int | None) -> DataFrame:  # noqa: ARG001
        if columns is not None and needs is not None:
            columns = list(dict.fromkeys([*columns, *needs]))
        else:
            columns = None
        return function(read(source, columns))

    if keeps_schema:
        schema = source.collect_schema
    return WholeFrame(run, schema).lazy(name)
