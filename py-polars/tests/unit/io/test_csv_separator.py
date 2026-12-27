"""Tests of CSV files with a separator of several characters, which Polars rejects."""

from __future__ import annotations

import gzip
import io
import random
from typing import TYPE_CHECKING, Any

import pytest

import pereg as pl
from pereg.testing import assert_frame_equal

if TYPE_CHECKING:
    from pathlib import Path

# A single byte that no other test data uses.
UNIT = "\x1f"

SEPARATORS = [
    "||",
    "::",
    "|||",
    "~|~",
    "abab",
    ", ",
    "\t|",
    "¦",
    "§§",
    "<->",
    "=" * 9,
    "<" + "-" * 70 + ">",
    "xy" * 40,
]


def read_as_single(text: str, separator: str, **kwargs: Any) -> pl.DataFrame:
    """Read the file with a separator of one byte instead, which must give the same."""
    df = pl.read_csv(
        text.replace(separator, UNIT).encode(), separator=UNIT, **kwargs
    ).with_columns(pl.col(pl.String).str.replace_all(UNIT, separator, literal=True))
    return df.rename(lambda name: name.replace(UNIT, separator))


def outcome(read: Any) -> pl.DataFrame | type[Exception]:
    try:
        result: pl.DataFrame = read()
    except pl.exceptions.PolarsError as exc:
        return type(exc)
    return result


def assert_same_as_single(text: str, separator: str, **kwargs: Any) -> bool:
    """Compare the results, or the errors. Return whether the file could be read."""
    actual = outcome(lambda: pl.read_csv(text.encode(), separator=separator, **kwargs))
    expected = outcome(lambda: read_as_single(text, separator, **kwargs))
    if isinstance(expected, pl.DataFrame):
        assert isinstance(actual, pl.DataFrame), (text, kwargs)
        assert_frame_equal(actual, expected)
        return True
    assert actual is expected, (text, kwargs)
    return False


def test_read_csv_multi_char_separator() -> None:
    data = b'a||b||c\n1||x|y||2.5\n2||"p||q"||\n3||"say ""hi"""||-1.0\n'
    expected = pl.DataFrame(
        {
            "a": [1, 2, 3],
            "b": ["x|y", "p||q", 'say "hi"'],
            "c": [2.5, None, -1.0],
        }
    )
    assert_frame_equal(pl.read_csv(data, separator="||"), expected)
    assert_frame_equal(pl.scan_csv(data, separator="||").collect(), expected)
    # PyArrow has no such separators.
    assert_frame_equal(pl.read_csv(data, separator="||", use_pyarrow=True), expected)


def test_overlapping_separators() -> None:
    data = b"a||b|||c||||d\n|||||||\n"
    df = pl.read_csv(data, separator="||", has_header=False)
    assert df.rows() == [("a", "b", "|c", None, "d"), (None, None, None, "|", None)]


def test_part_of_a_separator_at_a_line_end() -> None:
    data = b"a||b|\n|1||2|\r\n|||\n||"
    df = pl.read_csv(data, separator="||", has_header=False)
    assert df.rows() == [("a", "b|"), ("|1", "2|"), (None, "|"), (None, None)]


@pytest.mark.parametrize("separator", SEPARATORS)
@pytest.mark.parametrize("quote_char", ['"', None])
def test_multi_char_separator_values(separator: str, quote_char: str | None) -> None:
    rng = random.Random(0)
    n = 3000
    # Fields of all lengths, so that separators are anywhere in a block of 64 bytes.
    strings = ["z" * rng.randrange(90) + str(i) for i in range(n)]
    if quote_char:
        strings = [
            s if rng.random() < 0.7 else f"{s}{separator}\n{separator}q"
            for s in strings
        ]
    df = pl.DataFrame(
        {
            "i": [rng.randrange(-(10**9), 10**9) for _ in range(n)],
            "s": strings,
            "f": [rng.random() for _ in range(n)],
            "t": [None if rng.random() < 0.3 else "t" for _ in range(n)],
            "l": range(n),
        }
    )
    lines = [separator.join(df.columns)]
    for i, s, f, t, last in df.rows():
        field = f'"{s}"' if "\n" in s else s
        lines.append(separator.join([str(i), field, repr(f), t or "", str(last)]))

    for end in ("\n", "\r\n"):
        data = (end.join(lines) + end).encode()
        read = {"separator": separator, "quote_char": quote_char}
        assert_frame_equal(pl.read_csv(data, **read), df)  # type: ignore[arg-type]
        for columns in (["s"], ["l"], ["i", "t"], ["f", "l"]):
            actual = pl.read_csv(data, columns=columns, **read)  # type: ignore[arg-type]
            assert_frame_equal(actual, df.select(columns))
        lf = pl.scan_csv(data, **read)  # type: ignore[arg-type]
        assert lf.select(pl.len()).collect().item() == n
        assert_frame_equal(lf.slice(1000, 5).collect(), df[1000:1005])


@pytest.mark.parametrize("separator", SEPARATORS)
def test_multi_char_separator_same_as_single(separator: str) -> None:
    rng = random.Random(separator)
    # Parts of separators, stray quotes and lines with missing or extra fields.
    parts = [separator] * 6 + [*separator[:4], "\n", "\n", '"', '""', "\r\n", "#", "7"]
    parts += ["w" * 30, "é", ",", f'{separator}"{separator}\n"{separator}']
    n_read = 0
    for i in range(400):
        text = "".join(rng.choices(parts, k=rng.choice([5, 40, 300])))
        n_read += assert_same_as_single(
            text,
            separator,
            has_header=False,
            schema={f"column_{i}": pl.String for i in range(rng.choice([1, 4, 30]))},
            truncate_ragged_lines=rng.random() < 0.8,
            quote_char=rng.choice(['"', '"', None]),
            comment_prefix=rng.choice([None, None, "#"]),
            empty_string_is_null=rng.random() < 0.5,
        )
        # Infers the schema, also from the first line. Without quotes, as the last
        # character of a name with an open quote is dropped, even within a separator.
        n_read += assert_same_as_single(
            text,
            separator,
            has_header=i % 2 == 0,
            truncate_ragged_lines=True,
            quote_char=None,
            infer_schema_length=rng.choice([0, 1, 100, None]),
        )
    assert n_read > 400


def test_multi_char_separator_with_comments_and_skipped_rows() -> None:
    data = b"skip||me\n# a || comment\na||b\n1||2\n# 9||9\n3||4\n"
    df = pl.read_csv(data, separator="||", comment_prefix="#", skip_rows=1)
    assert_frame_equal(df, pl.DataFrame({"a": [1, 3], "b": [2, 4]}))


def test_multi_char_separator_files(tmp_path: Path) -> None:
    df = pl.DataFrame({"a": range(50_000), "b": [f"{i}|" for i in range(50_000)]})
    # With another separator than one that starts as the `b` values end.
    lines = "".join(f"{a}<|>{b}\n" for a, b in df.rows())
    data = f"a<|>b\n{lines}".encode()
    (tmp_path / "plain.csv").write_bytes(data)
    (tmp_path / "packed.csv.gz").write_bytes(gzip.compress(data))
    for path in tmp_path.iterdir():
        assert_frame_equal(pl.read_csv(path, separator="<|>"), df)
        actual = pl.read_csv(path, separator="<|>", n_rows=77)
        assert_frame_equal(actual, df[:77])
        lf = pl.scan_csv(path, separator="<|>").filter(pl.col("a") % 1000 == 1)
        assert_frame_equal(lf.collect(), df.filter(pl.col("a") % 1000 == 1))


def test_multi_char_separator_too_many_fields() -> None:
    data = b"a||b\n1||2\n3||4||5\n"
    with pytest.raises(pl.exceptions.ComputeError, match="found more fields"):
        pl.read_csv(data, separator="||")
    df = pl.read_csv(data, separator="||", truncate_ragged_lines=True)
    assert_frame_equal(df, pl.DataFrame({"a": [1, 3], "b": [2, 4]}))


@pytest.mark.parametrize("separator", ["||", "|"])
def test_separator_in_a_serialized_plan(separator: str) -> None:
    lf = pl.scan_csv(f"a{separator}b\n1{separator}2\n".encode(), separator=separator)
    expected = pl.DataFrame({"a": [1], "b": [2]})
    assert_frame_equal(
        pl.LazyFrame.deserialize(io.BytesIO(lf.serialize())).collect(), expected
    )


@pytest.mark.parametrize("read", [pl.read_csv, pl.scan_csv])
def test_invalid_separators(read: Any) -> None:
    with pytest.raises(ValueError, match="`separator` cannot be empty"):
        read(b"a,b\n", separator="")
    with pytest.raises(ValueError, match="cannot contain the `quote_char`"):
        read(b"a,b\n", separator='","')
    with pytest.raises(ValueError, match="cannot contain the `eol_char`"):
        read(b"a,b\n", separator="|\n")
    with pytest.raises(ValueError, match="cannot contain the `eol_char`"):
        read(b"a,b;", separator="|;", eol_char=";")
    # Without quoting, quotes can be part of it.
    df = read(b'"a","b"\n"1","2"\n', separator='","', quote_char=None)
    assert df.lazy().collect().rows() == [('"1', '2"')]
