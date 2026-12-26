"""
Run code that imports `polars` on Peregrine, without changing the code.

Importing this module makes `polars` another name for `peregrine`, in this process only:

   >>> import peregrine.as_polars  # doctest: +SKIP
   >>> import polars as pl  # doctest: +SKIP

This also covers other packages that work with Polars objects, if they are imported later.
An installed Polars is not changed, and all other programs keep using it.
"""  # noqa: W505

from __future__ import annotations

import importlib
import sys
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec
from typing import TYPE_CHECKING

import peregrine as pl
from peregrine._utils.foreign import PolarsObject

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import ModuleType


class _PolarsAlias(MetaPathFinder, Loader):
    """Imports `polars.x` as `peregrine.x`, instead of loading a second copy."""

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,  # noqa: ARG002
        target: ModuleType | None = None,  # noqa: ARG002
    ) -> ModuleSpec | None:
        if fullname.partition(".")[0] != "polars":
            return None
        return ModuleSpec(fullname, self)

    def create_module(self, spec: ModuleSpec) -> ModuleType:
        module = importlib.import_module("peregrine" + spec.name.removeprefix("polars"))
        spec.loader_state = module.__spec__
        return module

    def exec_module(self, module: ModuleType) -> None:
        # The import system has set `__spec__` to the spec of the alias.
        assert module.__spec__ is not None
        module.__spec__ = module.__spec__.loader_state


if sys.modules.get("polars", pl) is not pl:
    msg = (
        "Polars has already been imported."
        "\n\nImport `peregrine.as_polars` before everything that uses Polars."
    )
    raise ImportError(msg)

if not any(isinstance(finder, _PolarsAlias) for finder in sys.meta_path):
    sys.meta_path.insert(0, _PolarsAlias())
    # Some packages only look for Polars objects after an import of Polars.
    sys.modules["polars"] = pl
    PolarsObject.__module__ = "polars"
