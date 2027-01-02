"""
Environment variables that hold the options of `Config`.

Polars keeps them in variables such as `POLARS_FMT_MAX_ROWS`. Peregrine reads those too,
but writes to `PEREG_FMT_MAX_ROWS`, so that its options do not affect Polars if a
program uses both. `polars_error::env_var` does the same in Rust.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, cast, overload

if TYPE_CHECKING:
    from pereg._typing import (
        MemoryCompression,
        MemoryCompressionAlgorithm,
        MemoryCompressionFormat,
    )

_PREFIX = "POLARS_"
_OWN_PREFIX = "PEREG_"
# Hides the variable of Polars. Windows does not keep variables with an empty value.
_DEFAULT = "default"

# The algorithms for `memory_compression_format="parquet"`, and their levels.
_MEMORY_COMPRESSION_LEVELS: dict[str, range | None] = {
    "uncompressed": None,
    "snappy": None,
    "lz4": None,
    "zstd": range(1, 23),
    "gzip": range(10),
    "brotli": range(12),
}


def _own_name(name: str) -> str:
    return _OWN_PREFIX + name.removeprefix(_PREFIX)


@overload
def get_option(name: str) -> str | None: ...


@overload
def get_option(name: str, default: str | int) -> str | int: ...


def get_option(name: str, default: str | int | None = None) -> str | int | None:
    """Get the value of a variable by its Polars name, preferring the own one."""
    own = os.environ.get(_own_name(name))
    if own is None:
        return os.environ.get(name, default)
    return default if own == _DEFAULT else own


def resolve_memory_compression(
    override: MemoryCompression | None = None,
) -> MemoryCompression:
    """Resolve a per-call override without mutating the process-wide configuration."""
    value = (
        get_option("POLARS_MEMORY_COMPRESSION", "auto")
        if override is None
        else override
    )
    if value not in ("auto", "always", "never"):
        msg = f"`memory_compression` must be 'auto', 'always' or 'never', got {value!r}"
        raise ValueError(msg)
    return cast("MemoryCompression", value)


def check_memory_compression_format(value: MemoryCompressionFormat) -> str:
    """Return the value of the environment variable for a format."""
    if value not in ("native", "parquet"):
        msg = (
            f"`memory_compression_format` must be 'native' or 'parquet', got {value!r}"
        )
        raise ValueError(msg)
    return value


def check_memory_compression_algorithm(
    value: MemoryCompressionAlgorithm, level: int | None = None
) -> str:
    """Return the value of the environment variable for an algorithm, like `zstd:3`."""
    if value not in _MEMORY_COMPRESSION_LEVELS:
        names = ", ".join(map(repr, _MEMORY_COMPRESSION_LEVELS))
        msg = f"`memory_compression_algorithm` must be one of {names}, got {value!r}"
        raise ValueError(msg)
    if level is None:
        return value
    levels = _MEMORY_COMPRESSION_LEVELS[value]
    if levels is None:
        msg = f"the algorithm {value!r} has no levels, got {level!r}"
        raise ValueError(msg)
    if level not in levels:
        msg = f"the level of {value!r} must be from {levels[0]} to {levels[-1]}, got {level!r}"
        raise ValueError(msg)
    return f"{value}:{level}"


def check_memory_compression_options(options: dict[str, str | None]) -> None:
    """Check the saved values of the options for the compression of data in memory."""
    if (value := options.get("POLARS_MEMORY_COMPRESSION")) is not None:
        resolve_memory_compression(cast("MemoryCompression", value))
    if (value := options.get("POLARS_MEMORY_COMPRESSION_FORMAT")) is not None:
        check_memory_compression_format(cast("MemoryCompressionFormat", value))
    if (value := options.get("POLARS_MEMORY_COMPRESSION_ALGORITHM")) is not None:
        name, separator, level = value.partition(":")
        check_memory_compression_algorithm(
            cast("MemoryCompressionAlgorithm", name),
            int(level) if separator else None,
        )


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
        os.environ[_own_name(name)] = _DEFAULT
    else:
        os.environ.pop(_own_name(name), None)
