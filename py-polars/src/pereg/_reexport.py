"""Re-export Polars functionality to avoid cyclical imports."""

from pereg.dataframe import DataFrame
from pereg.datatype_expr import DataTypeExpr
from pereg.datatypes import DataType, DataTypeClass
from pereg.expr import Expr, When
from pereg.lazyframe import LazyFrame
from pereg.schema import Schema
from pereg.selectors import Selector
from pereg.series import Series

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
