"""Rename the `polars` package to `peregrine` in sources and tests of Polars.

Peregrine is installed next to Polars, so it cannot use the same module name. Releases of
Polars go through this before they are merged, and so do its unit tests before they run
against Peregrine:

    python -m acceptance.rename py-polars crates

Only names that Python imports change. Text about Polars, file formats and the names that
plugins look for stay as they are.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# A module path such as `polars.exceptions`, but not `hvplot.polars.x`, a path or a URL.
MODULE = r"(?<![\w./@:-])polars(?=\.[A-Za-z_])"

# Names with a dot that are no module paths. Plugins look for the first one, and the others are
# written to Iceberg tables, Delta tables and settings of Hypothesis.
NO_MODULES = r"(?!\.(?:io_plugin|sink-uuid|custom)\b)"

PYTHON = [
    (re.compile(MODULE + NO_MODULES), "peregrine"),
    # `filterwarnings("ignore::polars.x")`.
    (re.compile(r"(?<=:)polars(?=\.exceptions\.)"), "peregrine"),
    (re.compile(r"\bimport polars\b"), "import peregrine"),
    (re.compile(r"\bfrom polars(?= import\b)"), "from peregrine"),
    (re.compile(r"\bpolars as pl\b"), "peregrine as pl"),
    # Names of the module in a string.
    (re.compile(r"""(sys\.modules\[|str\.strip_chars\(\) == )"polars\""""), r'\1"peregrine"'),
    (re.compile(r"""(\bmodule\.startswith\()"polars\.\""""), r'\1"peregrine."'),
    (re.compile(r"module 'polars'"), "module 'peregrine'"),
    (re.compile(r"`polars` module\b"), "`peregrine` module"),
    # Names of the distribution.
    (re.compile(r"""\b(metadata\.version|_package)\((["'])polars\2"""), r"\1(\2peregrine-df\2"),
    (re.compile(r"\bpolars(?===\{importlib)"), "peregrine-df"),
    (re.compile(r"(?<=pip install ')polars(?=\[)"), "peregrine-df"),
]

# These files of Peregrine import both.
OWN_FILES = {"as_polars.py", "test_peregrine.py"}

# The tests of the options in `Config`, which Peregrine writes to variables of its own.
CONFIG_TESTS = {"test_config.py", "test_engine.py", "test_query_monitoring.py"}
CONFIG = [
    (re.compile(r"""(\bos\.environ(?:\.get\(|\[)")POLARS_"""), r"\1PEREGRINE_"),
    (re.compile(r"""(?<=")POLARS_(?=\w+" (?:not )?in os\.environ)"""), "PEREGRINE_"),
    (
        re.compile(r"\bos\.environ\[(environment_variable|MONITORING_\w+)\]"),
        r'os.environ[\1.replace("POLARS", "PEREGRINE")]',
    ),
    (
        re.compile(r"\b(environment_variable|MONITORING_\w+)(?= not in os\.environ)"),
        r'\1.replace("POLARS", "PEREGRINE")',
    ),
]

RUST = [
    (re.compile(r"\bpolars(?=\.exceptions,)"), "peregrine"),
    # `py.import("polars.x")`, `PyModule::import(py, "polars")`, `.import(intern!(py, "polars.x"))`
    (
        re.compile(
            r"""(\bimport\((?:[\w.()]+,\s*)?(?:intern!\(\w+(?:\.py\(\))?,\s*)?")polars(?=[."])"""
        ),
        r"\1peregrine",
    ),
]


def rename(text: str, path: Path) -> str:
    """Rename the package in the text of this file."""
    patterns = RUST if path.suffix == ".rs" else PYTHON
    if path.name in CONFIG_TESTS:
        patterns = patterns + CONFIG
    for pattern, replacement in patterns:
        text = pattern.sub(replacement, text)
    return text


def rename_files(root: Path) -> list[Path]:
    """Rename the package in all files below a directory, and return those that changed."""
    changed = []
    for path in sorted(root.rglob("*")):
        if path.suffix not in {".py", ".pyi", ".rs"} or not path.is_file():
            continue
        if path.name in OWN_FILES:
            continue
        text = path.read_text(encoding="utf-8")
        renamed = rename(text, path)
        if renamed != text:
            with path.open("w", encoding="utf-8", newline="") as file:
                file.write(renamed)
            changed.append(path)
    return changed


if __name__ == "__main__":
    for directory in sys.argv[1:]:
        print(f"{directory}: {len(rename_files(Path(directory)))} files changed")
