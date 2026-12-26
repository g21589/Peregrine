"""
Environment variables that hold the options of `Config`.

Polars keeps them in variables such as `POLARS_FMT_MAX_ROWS`. Peregrine reads those too,
but writes to `PEREGRINE_FMT_MAX_ROWS`, so that its options do not affect Polars if a
program uses both. `polars_error::env_var` does the same in Rust.
"""

from __future__ import annotations

import os
from typing import overload

_PREFIX = "POLARS_"
_OWN_PREFIX = "PEREGRINE_"


def _own_name(name: str) -> str:
    return _OWN_PREFIX + name.removeprefix(_PREFIX)


@overload
def get_option(name: str) -> str | None: ...


@overload
def get_option(name: str, default: str | int) -> str | int: ...


def get_option(name: str, default: str | int | None = None) -> str | int | None:
    """Get the value of a variable by its Polars name, preferring the own one."""
    own = os.environ.get(_own_name(name))
    if own is not None:
        # An empty string hides the variable of Polars, see `unset_option`.
        return own or default
    return os.environ.get(name, default)


def set_option(name: str, value: str) -> None:
    """Set the own variable for the option with this Polars name."""
    if os.environ.get(name) == value:
        # Leaving a `Config` context sets all options again. Keep following the variable
        # of Polars if it has the value already.
        os.environ.pop(_own_name(name), None)
    else:
        os.environ[_own_name(name)] = value


def unset_option(name: str) -> None:
    """Return an option to its default, even if the variable of Polars is set."""
    if name in os.environ:
        os.environ[_own_name(name)] = ""
    else:
        os.environ.pop(_own_name(name), None)
