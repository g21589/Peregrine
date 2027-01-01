"""NDJSON lines whose keys differ from one line to the next."""

from __future__ import annotations

import json
import random
from typing import Any

import pytest

import pereg as pl
from pereg.exceptions import ComputeError
from pereg.testing import assert_frame_equal

SCHEMA = {
    "a": pl.Int64,
    "b": pl.Float64,
    "text": pl.String,
    "flag": pl.Boolean,
    "list": pl.List(pl.Int64),
    "point": pl.Struct({"x": pl.Int64, "y": pl.String}),
    "never": pl.Int32,
}


def random_line(rng: random.Random) -> list[tuple[str, Any]]:
    values = {
        "a": rng.randrange(-(10**12), 10**12),
        "b": rng.random(),
        "text": rng.choice(["", "x", 'a "quoted" text', "tab\tand é, 文字", "[1, 2]"]),
        "flag": rng.random() < 0.5,
        "list": [rng.randrange(5) for _ in range(rng.randrange(4))],
        "point": {"y": "text", "x": rng.randrange(5)},
        # Not in the schema.
        "other": {"a": [1, {"a": 2}], "b": []},
        "": None,
    }
    fields = [(key, rng.choice([value, value, None])) for key, value in values.items()]
    if rng.random() < 0.5:
        rng.shuffle(fields)
    if rng.random() < 0.5:
        fields = fields[: rng.randrange(len(fields) + 1)]
    if rng.random() < 0.2:
        # A key that is there twice.
        fields.append(("a", 7))
    return fields


@pytest.mark.parametrize("columns", [list(SCHEMA), ["point", "a"], ["never"]])
def test_keys_in_any_order(columns: list[str]) -> None:
    rng = random.Random(0)
    lines = [random_line(rng) for _ in range(3000)]
    text = "\n".join(
        "{" + ", ".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in line) + "}"
        for line in lines
    )
    rows = []
    for line in lines:
        row = dict.fromkeys(columns)
        for key, value in reversed(line):
            # The first value counts.
            if key in row:
                row[key] = value
        rows.append(row)
    schema = {name: SCHEMA[name] for name in columns}
    expected = pl.DataFrame(rows, schema=schema)

    assert_frame_equal(pl.read_ndjson(text.encode(), schema=schema), expected)
    result = pl.scan_ndjson(text.encode(), schema=SCHEMA).select(columns).collect()
    assert_frame_equal(result, expected)


def test_more_keys_than_a_small_map_has() -> None:
    names = [f"column_{i}" for i in range(100)]
    lines = [
        dict(zip(names[i:] + names[:i], range(100), strict=True)) for i in range(9)
    ]
    text = "\r\n".join(["", *map(json.dumps, lines), "  ", ""])
    actual = pl.read_ndjson(text.encode(), schema=dict.fromkeys(names, pl.Int64))
    assert actual.rows(named=True) == [{n: line[n] for n in names} for line in lines]


def test_lines_that_are_not_objects() -> None:
    schema = {"a": pl.Int64, "b": pl.Int64}
    for value in ("5", "null", '"text"', "[1, 2]", "[]"):
        text = f'{{"a": 1, "b": 2}}\n{value}\n{{"b": 3}}\n'.encode()
        with pytest.raises(ComputeError, match="expected to contain JSON object"):
            pl.read_ndjson(text, schema=schema)
        actual = pl.read_ndjson(text, schema=schema, ignore_errors=True)
        assert actual.rows() == [(1, 2), (None, None), (None, 3)]
    assert pl.read_ndjson(b"{}\n{}\n", schema=schema).rows() == [(None, None)] * 2


def test_the_error_is_that_of_the_first_column() -> None:
    schema = {"a": pl.Int64, "b": pl.Boolean}
    text = b'{"a": 1, "b": true}\n{"b": "no", "a": "text"}\n'
    with pytest.raises(ComputeError, match=r"cannot parse 'text' \(string\) as Int64"):
        pl.read_ndjson(text, schema=schema)
    with pytest.raises(ComputeError, match="error parsing line"):
        pl.read_ndjson(b'{"a": 1}\n{"a": 1\n', schema=schema)
    actual = pl.read_ndjson(text, schema=schema, ignore_errors=True)
    assert actual.rows() == [(1, True), (None, None)]
