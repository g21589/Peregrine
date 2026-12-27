"""The names of functions without what differs from build to build."""

from __future__ import annotations

import hashlib
import re

# What differs from build to build in a mangled name: the hash of a crate, references to earlier
# parts of the name by their position, and the suffix that LLVM gives to functions that are used
# in several units.
_CRATE = re.compile(r"Cs[0-9A-Za-z]*_")
_REFERENCE = re.compile(r"B[0-9A-Za-z]*_")
_UNIT = re.compile(r"\.llvm\.[0-9]+")


def key(symbol: str) -> str:
    """Return what identifies the function in every build."""
    if symbol.startswith("_R"):
        symbol = _CRATE.sub("Cs_", symbol)
        symbol = _REFERENCE.sub("B_", symbol)
        symbol = _UNIT.sub("", symbol)
    return hashlib.blake2b(symbol.encode(), digest_size=6).hexdigest()
