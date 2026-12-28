#!/usr/bin/env python3
"""
A linker for Cargo that puts the functions that operations use next to each other.

Linux loads code in blocks of 64 KB, and an operation runs a few thousand of the 200,000
functions. Where these are spread over the whole library, the operation loads 30 to 40 MB of
code, and 5 to 10 MB where they are next to each other.

`functions.txt` has the functions in this order. `record.py` makes it. The names of functions
have hashes in them that differ from build to build, so it has hashes of the names without
those. Functions that are not in it come last, and unknown ones do no harm.

Rustc tells from the end of its name that it takes the arguments of a C compiler.

Usage: CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=$PWD/tools/function-order/link-cc.py
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from names import key

FUNCTIONS = Path(__file__).resolve().with_name("functions.txt")
LIBRARY = "polars_runtime"


def arguments(args: list[str]) -> list[str]:
    """Return the arguments with those from files."""
    result = []
    for arg in args:
        if arg.startswith("@"):
            lines = Path(arg[1:]).read_text().splitlines()
            result += [re.sub(r"\\(.)", r"\1", line) for line in lines]
        else:
            result.append(arg)
    return result


def functions(args: list[str]) -> list[str]:
    """Return the names of the functions in the inputs, in the order of `functions.txt`."""
    inputs = [arg for arg in args if arg.endswith((".o", ".rlib", ".a"))]
    inputs = [path for path in inputs if Path(path).is_file()]
    command = ["nm", "--defined-only", "--format=posix", *inputs]
    output = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False
    ).stdout
    order = {name: i for i, name in enumerate(FUNCTIONS.read_text().split())}
    found = {}
    for line in output.decode().splitlines():
        name, _, rest = line.partition(" ")
        if rest[:1] in "tTwW" and name not in found:
            position = order.get(key(name))
            if position is not None:
                found[name] = position
    return sorted(found, key=found.__getitem__)


def main() -> None:
    linker = os.environ.get("FUNCTION_ORDER_LINKER", "cc")
    command = [linker, *sys.argv[1:]]
    args = arguments(sys.argv[1:])
    is_library = any(LIBRARY in Path(arg).name and arg.endswith(".so") for arg in args)
    if not is_library:
        os.execvp(linker, command)
    names = functions(args)
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as file:
        file.write("\n".join(names) + "\n")
        file.flush()
        command += [
            f"-Wl,--symbol-ordering-file={file.name}",
            "-Wl,--no-warn-symbol-ordering",
        ]
        print(f"{len(names)} functions in order", file=sys.stderr)
        sys.exit(subprocess.run(command, check=False).returncode)


if __name__ == "__main__":
    main()
