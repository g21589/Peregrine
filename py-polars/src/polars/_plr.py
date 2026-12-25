# This module represents the Rust API functions exposed to Python through PyO3. We do a
# bit of trickery here to allow overwriting it with other function pointers.

import builtins
import sys

from polars._cpu_check import check_cpu_flags

# example: 1.35.0-beta.1
PKG_VERSION = "2.2.0"


if hasattr(builtins, "__POLARS_PLR"):
    sys.modules[__name__] = builtins.__POLARS_PLR
else:
    # Peregrine has a single runtime, under its own name. It must not pick up one of the
    # `polars-runtime-*` packages, which hold the engine of Polars itself.
    from _peregrine_runtime import BUILD_FEATURE_FLAGS

    check_cpu_flags(BUILD_FEATURE_FLAGS)

    import _peregrine_runtime._polars_runtime as plr

    if plr.__version__ != PKG_VERSION:
        msg = (
            f"the installed `peregrine-runtime` ({plr.__version__}) does not match"
            f" `peregrine-df` ({PKG_VERSION})"
        )
        raise ImportError(msg)

    sys.modules[__name__] = plr
