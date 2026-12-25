"""Pytest plugin that makes `import polars` load the package under test.

Set `ACCEPTANCE_MODULE` to the name of the candidate package. The upstream tests can
then run unmodified against a package that has another name.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import os
import sys
from collections.abc import Sequence
from types import ModuleType

NAME = "polars"


class _Alias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Resolve `polars.x.y` to the same module object as `<target>.x.y`."""

    def __init__(self, target: str) -> None:
        self.target = target

    def find_spec(
        self, fullname: str, path: Sequence[str] | None, target: ModuleType | None = None
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname != NAME and not fullname.startswith(NAME + "."):
            return None
        return importlib.machinery.ModuleSpec(fullname, self)

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType:
        module = importlib.import_module(self.target + spec.name.removeprefix(NAME))
        self._spec = module.__spec__
        return module

    def exec_module(self, module: ModuleType) -> None:
        # The import system has just replaced the real spec with the alias.
        module.__spec__ = self._spec


def install(target: str) -> None:
    if target != NAME:
        sys.meta_path.insert(0, _Alias(target))


install(os.environ.get("ACCEPTANCE_MODULE", NAME))
