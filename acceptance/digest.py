"""Hash a result so that two processes can prove their outputs are bit-identical."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc


def _feed(h: Any, arr: pa.Array) -> None:
    """Hash type, validity and values, ignoring chunking, offsets and masked garbage."""
    t = arr.type
    h.update(f"{t}|{len(arr)}|".encode())
    h.update(np.packbits(arr.is_valid().to_numpy(zero_copy_only=False)))
    if pa.types.is_null(t):
        return
    if pa.types.is_dictionary(t):
        _feed(h, arr.dictionary_decode())
    elif pa.types.is_struct(t):
        for child in arr.flatten():
            _feed(h, child)
    elif pa.types.is_map(t):
        _feed(h, arr.cast(pa.list_(pa.struct([t.key_field, t.item_field]))))
    elif pa.types.is_list(t) or pa.types.is_large_list(t) or pa.types.is_fixed_size_list(t):
        h.update(pc.list_value_length(arr).fill_null(0).to_numpy(zero_copy_only=False))
        _feed(h, arr.flatten())
    elif pa.types.is_boolean(t):
        h.update(np.packbits(arr.fill_null(False).to_numpy(zero_copy_only=False)))
    elif (
        pa.types.is_large_string(t)
        or pa.types.is_large_binary(t)
        or pa.types.is_string_view(t)
        or pa.types.is_binary_view(t)
    ):
        binary = arr.cast(pa.large_binary()).fill_null(b"")
        offsets = np.frombuffer(binary.buffers()[1], np.int64)[
            binary.offset : binary.offset + len(binary) + 1
        ]
        h.update(np.diff(offsets))
        if len(binary) and binary.buffers()[2] is not None:
            h.update(memoryview(binary.buffers()[2])[offsets[0] : offsets[-1]])
    elif pa.types.is_floating(t):
        values = arr.fill_null(0.0).to_numpy(zero_copy_only=False).copy()
        # Polars treats every NaN as equal, so the payload is not part of the result.
        values[np.isnan(values)] = np.nan
        h.update(values)
    else:
        width = t.bit_width // 8
        raw = np.frombuffer(arr.buffers()[1], np.uint8)
        values = raw[arr.offset * width : (arr.offset + len(arr)) * width]
        if arr.null_count:
            values = values.reshape(-1, width).copy()
            values[arr.is_null().to_numpy(zero_copy_only=False)] = 0
        h.update(values)


def digest(df: Any, *, ordered: bool) -> str:
    """Digest a DataFrame. Unordered results are sorted by every column first."""
    if not ordered:
        df = df.sort(df.columns)
    h = hashlib.blake2b(digest_size=16)
    h.update(repr([(name, str(dtype)) for name, dtype in df.schema.items()]).encode())
    for name in df.columns:
        column = df.get_column(name).to_arrow()
        if isinstance(column, pa.ChunkedArray):
            column = column.combine_chunks()
        _feed(h, column)
    return h.hexdigest()
