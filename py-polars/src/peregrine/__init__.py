"""
Peregrine: Polars with lower memory use.

`peregrine` is another name for the `polars` package that Peregrine installs. Both names
give the same module, so these programs are equivalent:

   >>> import peregrine as pl
   >>> import polars as pl

Everything keeps its Polars name, such as `polars.DataFrame`. Error messages, pickles
and libraries that look for Polars objects therefore behave as they do with Polars.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import sys
from typing import TYPE_CHECKING

import polars  # noqa: ICN001
from polars import *  # noqa: F403  # For type checkers, this module replaces itself below.

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import ModuleType

if not hasattr(polars, "__peregrine__"):
    msg = (
        "the installed `polars` package is not the one from Peregrine."
        " Both use the same files, so an environment can only have one of them."
        "\n\nRun `pip uninstall polars` and then reinstall Peregrine."
    )
    raise ImportError(msg)


class _SubmoduleAlias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Import `peregrine.x` as `polars.x`, instead of loading a second copy."""

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,  # noqa: ARG002
        target: ModuleType | None = None,  # noqa: ARG002
    ) -> importlib.machinery.ModuleSpec | None:
        if not fullname.startswith("peregrine."):
            return None
        return importlib.machinery.ModuleSpec(fullname, self)

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType:
        module = importlib.import_module("polars" + spec.name.removeprefix("peregrine"))
        spec.loader_state = module.__spec__
        return module

    def exec_module(self, module: ModuleType) -> None:
        # The import system has set `__spec__` to the spec of the alias.
        assert module.__spec__ is not None
        module.__spec__ = module.__spec__.loader_state


sys.meta_path.insert(0, _SubmoduleAlias())
sys.modules[__name__] = polars
