"""A pytest plugin for the tests of Polars when they run on Peregrine.

Some of them pass results to DuckDB, Lance or Altair and back, which only know Polars. This makes
Peregrine appear as Polars, as programs can do too. `test_peregrine.py` checks that Peregrine does
not need this itself.

Peregrine supports Python 3.10, but Polars does not, so the tests use names that came with 3.11.
This adds them, after importing all modules of Peregrine, which have to work without them.
"""

import datetime
import enum
import importlib
import pkgutil
import sys
import typing


def add_missing_names() -> None:
    import typing_extensions

    datetime.UTC = datetime.timezone.utc  # noqa: UP017
    for name in ("Self", "assert_type", "assert_never"):
        setattr(typing, name, getattr(typing_extensions, name))

    class StrEnum(str, enum.Enum):
        __str__ = str.__str__
        __format__ = str.__format__

        def _generate_next_value_(name, *_):  # noqa: N805
            return name.lower()

    enum.StrEnum = StrEnum


if sys.version_info < (3, 11):
    import peregrine

    for module in pkgutil.walk_packages(peregrine.__path__, "peregrine."):
        if module.name != "peregrine.as_polars":
            try:
                importlib.import_module(module.name)
            except ModuleNotFoundError as error:
                if error.name.partition(".")[0] == "peregrine":
                    raise
            except ImportError as error:
                if not str(error).startswith("Required package"):
                    raise
    add_missing_names()

importlib.import_module("peregrine.as_polars")
