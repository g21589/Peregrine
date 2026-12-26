# This module represents the Rust API functions exposed to Python through PyO3. We do a
# bit of trickery here to allow overwriting it with other function pointers.

import sys

from peregrine._build_feature_flags import BUILD_FEATURE_FLAGS
from peregrine._cpu_check import check_cpu_flags

check_cpu_flags(BUILD_FEATURE_FLAGS)

import peregrine._polars_runtime as plr  # noqa: E402

sys.modules[__name__] = plr
