import importlib
import importlib.metadata
import re

import pytest

import pereg as pl
from pereg._utils.polars_version import get_version
from pereg.exceptions import AttributeRemovedError


def test_init_nonexistent_attribute() -> None:
    with pytest.raises(
        AttributeError, match="module 'pereg' has no attribute 'stroopwafel'"
    ):
        pl.stroopwafel  # type: ignore[attr-defined]


def test_init_exceptions_not_found() -> None:
    msg = "accessing `ComputeError` from the top-level `pereg` module was deprecated in version 1.0.0"
    with pytest.raises(AttributeRemovedError, match=re.escape(msg)):
        pl.ComputeError  # type: ignore[attr-defined]


def test_dtype_groups_not_found() -> None:
    msg = "`INTEGER_DTYPES` was deprecated in version 1.0.0"
    with pytest.raises(AttributeRemovedError, match=re.escape(msg)):
        pl.INTEGER_DTYPES  # type: ignore[attr-defined]


def test_import_all() -> None:
    exec("from pereg import *")


def test_version() -> None:
    assert get_version() == importlib.metadata.version("pereg")


@pytest.mark.parametrize(
    ("name", "match"),
    [
        ("arctan2d", "use `arctan2` followed by `.degrees()` instead."),
        ("groups", "use `df.with_row_index().group_by(...).agg(pl.col('index'))`"),
        ("read_csv_batched", "use `scan_csv` instead"),
        ("threadpool_size", "it was renamed; use `thread_pool_size` instead."),
    ],
)
def test_removed_functions(name: str, match: str) -> None:
    with pytest.raises(AttributeRemovedError, match=re.escape(match)):
        getattr(pl, name)
