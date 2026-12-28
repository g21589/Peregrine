#!/usr/bin/env python3
"""
Writes `functions.txt`: the functions that operations use, those of most operations first.

Runs all operations and queries of `acceptance` once, with breakpoints on all functions of the
installed Peregrine. This takes about as long as `python -m acceptance bench` takes for one
round, on Linux with x86-64. DATA is a directory that this command has made. A build with
`--profile dist-release` gives the best result, as others have other functions.

Usage: python tools/function-order/record.py DATA [NAME...]
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pereg as pl

from names import key

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from acceptance import worker  # noqa: E402
from acceptance.operations import OPERATIONS  # noqa: E402
from acceptance.queries import QUERIES  # noqa: E402

# Functions of Rust and of the compression libraries. Not those of jemalloc: it has threads that
# block all signals, also those of breakpoints.
RECORDED = re.compile(r"_R|ZSTD|HUF|FSE|LZ4|XXH|BIT|HIST")

# Functions that at least this part of the operations use come first, by how many use them. The
# others are next to those that the same operations use.
COMMON = 0.15


class Recorder:
    def __init__(self) -> None:
        lines = [line.split() for line in Path("/proc/self/maps").read_text().splitlines()]
        parts = [line for line in lines if "_polars_runtime" in line[-1]]
        self.library = parts[0][-1]
        base = int(parts[0][0].split("-")[0], 16)
        code = [line[0].split("-") for line in parts if "x" in line[1]]
        self.names, self.offsets = self._functions()

        source = HERE / "breakpoints.c"
        with tempfile.TemporaryDirectory() as directory:
            compiled = f"{directory}/breakpoints.so"
            subprocess.run(["cc", "-O2", "-shared", "-fPIC", "-o", compiled, source], check=True)
            self._breakpoints = ctypes.CDLL(compiled)
        prepare = self._breakpoints.prepare
        prepare.restype = ctypes.POINTER(ctypes.c_uint8)
        prepare.argtypes = [ctypes.c_uint64, ctypes.c_void_p, *[ctypes.c_uint64] * 3]
        was_hit = prepare(
            base,
            self.offsets.ctypes.data,
            len(self.offsets),
            int(code[0][0], 16) - base,
            int(code[-1][1], 16) - base,
        )
        self.was_hit = np.ctypeslib.as_array(was_hit, self.offsets.shape)

    def _functions(self) -> tuple[list[str], np.ndarray]:
        """Return the names and offsets of the functions in the library."""
        command = ["readelf", "--symbols", "--wide", self.library]
        output = subprocess.run(command, stdout=subprocess.PIPE, check=True).stdout.decode()
        by_offset = {}
        for line in output.splitlines():
            match line.split():
                case [_, offset, _, "FUNC", _, _, section, name, *_]:
                    if section != "UND" and int(offset, 16) and RECORDED.match(name):
                        by_offset.setdefault(int(offset, 16), name)
        offsets = np.array(sorted(by_offset), "u8")
        return [by_offset[offset] for offset in offsets.tolist()], offsets

    def run(self, name: str, data: Path) -> np.ndarray:
        """Return which functions run in this operation."""
        self._breakpoints.start()
        try:
            worker._use(pl, {**OPERATIONS, **QUERIES}[name].run(pl, data))
        except Exception as error:
            print(name, "failed:", error, flush=True)
        gc.collect()
        self._breakpoints.stop()
        return self.was_hit.copy()


def ordered(used: np.ndarray) -> np.ndarray:
    """Return the order of the functions, given which operations (rows) use them (columns)."""
    num_operations = used.sum(axis=0)
    functions = np.flatnonzero(num_operations)
    is_common = num_operations[functions] >= COMMON * len(used)
    common, others = functions[is_common], functions[~is_common]
    first_operation = used[:, others].argmax(axis=0)
    common = common[np.argsort(-num_operations[common], kind="stable")]
    return np.concatenate([common, others[np.lexsort((-num_operations[others], first_operation))]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("names", nargs="*", default=[*OPERATIONS, *QUERIES])
    args = parser.parse_args()
    data = args.data.resolve()
    recorder = Recorder()
    used = []
    with tempfile.TemporaryDirectory() as directory:
        os.chdir(directory)  # Some operations write files.
        for i, name in enumerate(args.names):
            used.append(recorder.run(name, data))
            print(f"{i + 1}/{len(args.names)} {name}: {used[-1].sum()} functions", flush=True)
            for file in Path().glob("out*"):
                file.unlink()
        os.chdir(HERE)
    keys = [key(recorder.names[i]) for i in ordered(np.stack(used).astype(bool)).tolist()]
    (HERE / "functions.txt").write_text("\n".join(dict.fromkeys(keys)) + "\n")


if __name__ == "__main__":
    main()
