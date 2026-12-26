"""For packages that support Polars, but do not know Peregrine."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

import peregrine as pl

if TYPE_CHECKING:
    from peregrine import DataFrame


class PolarsObject:
    """
    Base of the classes of which other packages recognize the instances.

    DuckDB and Lance look at the module names of all base classes. `as_polars` changes
    the one of this class, so that the names in pickled objects stay the same.
    """


def to_known_frame(df: DataFrame) -> Any:
    """Convert to an Arrow table, unless this program uses Peregrine as Polars."""
    if sys.modules.get("polars") is pl:
        return df
    return df.to_arrow(compat_level=pl.CompatLevel.oldest())
