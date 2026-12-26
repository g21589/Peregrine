"""A pytest plugin for the tests of Polars when they run on Peregrine.

Some of them pass results to DuckDB, Lance or Altair and back, which only know Polars. This makes
Peregrine appear as Polars, as programs can do too. `test_pereg.py` checks that Peregrine does
not need this itself.

Peregrine supports Python 3.10, but Polars does not, so the tests use names that came with 3.11.
This adds them, after importing all modules of Peregrine, which have to work without them.

Polars has one environment variable per option, so a test that sets it replaces what an earlier test
left behind with `Config`. Peregrine prefers its own variable, which this removes then.
"""

import datetime
import enum
import importlib
import pkgutil
import sys
import typing

import pytest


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
    import pereg

    for module in pkgutil.walk_packages(pereg.__path__, "pereg."):
        if module.name != "pereg.as_polars":
            try:
                importlib.import_module(module.name)
            except ImportError as error:  # Of an optional package that is not installed.
                if "require" not in str(error).lower():
                    raise
    add_missing_names()

importlib.import_module("pereg.as_polars")

_setenv = pytest.MonkeyPatch.setenv


def setenv(self: pytest.MonkeyPatch, name: str, value: str, prepend: str | None = None) -> None:
    if name.startswith("POLARS_"):
        self.delenv("PEREG_" + name.removeprefix("POLARS_"), raising=False)
    _setenv(self, name, value, prepend)


pytest.MonkeyPatch.setenv = setenv
