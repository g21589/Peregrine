"""Re-export Polars functionality to avoid cyclical imports."""

from peregrine.dataframe import DataFrame
from peregrine.datatype_expr import DataTypeExpr
from peregrine.datatypes import DataType, DataTypeClass
from peregrine.expr import Expr, When
from peregrine.lazyframe import LazyFrame
from peregrine.schema import Schema
from peregrine.selectors import Selector
from peregrine.series import Series

__all__ = [
    "DataFrame",
    "DataTypeExpr",
    "DataType",
    "DataTypeClass",
    "Expr",
    "LazyFrame",
    "Schema",
    "Selector",
    "Series",
    "When",
]
