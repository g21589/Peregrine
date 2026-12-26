from peregrine._dependencies import _HYPOTHESIS_AVAILABLE

if not _HYPOTHESIS_AVAILABLE:
    msg = (
        "peregrine.testing.parametric requires the 'hypothesis' module\n"
        "Please install it using the command: pip install hypothesis"
    )
    raise ModuleNotFoundError(msg)

from peregrine.testing.parametric.profiles import load_profile, set_profile
from peregrine.testing.parametric.strategies import (
    column,
    dataframes,
    dtypes,
    lists,
    series,
)

__all__ = [
    # strategies
    "dataframes",
    "series",
    "column",
    "dtypes",
    "lists",
    # profiles
    "load_profile",
    "set_profile",
]
