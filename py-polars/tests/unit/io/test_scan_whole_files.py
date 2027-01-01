"""Scans of files that are always read by the functions for DataFrames."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING, Any

import pytest

import pereg as pl
from pereg.testing import assert_frame_equal

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

DF = pl.DataFrame(
    {"a": [1, 2, 3, 4], "b": ["x", None, "z", "x"], "c": [[1], [2, 3], None, []]}
)
FORMATS: dict[str, tuple[Callable[..., Any], ...]] = {
    "avro": (pl.DataFrame.write_avro, pl.read_avro, pl.scan_avro),
    "ipc_stream": (
        pl.DataFrame.write_ipc_stream,
        pl.read_ipc_stream,
        pl.scan_ipc_stream,
    ),
    "json": (pl.DataFrame.write_json, pl.read_json, pl.scan_json),
}


@pytest.fixture(params=FORMATS)
def file_format(request: pytest.FixtureRequest) -> tuple[Callable[..., Any], ...]:
    return FORMATS[request.param]


@pytest.mark.may_fail_lazy_schema  # It keeps what it reads to find the schema.
def test_scan_is_like_read(
    file_format: tuple[Callable[..., Any], ...], tmp_path: Path
) -> None:
    write, read, scan = file_format
    path = tmp_path / "file"
    write(DF, path)
    expected = read(path)
    assert_frame_equal(expected, DF)

    lf = scan(path)
    assert isinstance(lf, pl.LazyFrame)
    assert lf.collect_schema() == DF.schema
    assert_frame_equal(lf.collect(), expected)
    for engine in ("in-memory", "streaming"):
        assert_frame_equal(
            lf.filter(pl.col("a") > 1).select("c", "b").head(2).collect(engine=engine),
            expected.filter(pl.col("a") > 1).select("c", "b").head(2),
        )
    assert lf.select(pl.len()).collect().item() == 4
    assert_frame_equal(lf.join(lf, on="a").collect(), DF.join(DF, on="a"))

    # The query reads the file again each time.
    write(DF.head(1), path)
    assert_frame_equal(lf.collect(), DF.head(1))


def test_scan_file_like_objects(
    file_format: tuple[Callable[..., Any], ...],
) -> None:
    write, _, scan = file_format
    file = io.BytesIO()
    write(DF, file)
    content = file.getvalue()
    for source in (content, io.BytesIO(content)):
        lf = scan(source)
        for _ in range(2):
            assert_frame_equal(lf.select("b").collect(), DF.select("b"))
    # From the current position on.
    file = io.BytesIO(b"before" + content)
    file.seek(6)
    lf = scan(file)
    assert_frame_equal(lf.collect(), DF)
    assert_frame_equal(lf.tail(1).collect(), DF.tail(1))


def test_scan_missing_file(
    file_format: tuple[Callable[..., Any], ...], tmp_path: Path
) -> None:
    _, read, scan = file_format
    lf = scan(tmp_path / "missing")
    with pytest.raises(Exception) as expected:
        read(tmp_path / "missing")
    with pytest.raises(type(expected.value)):
        lf.collect()
    with pytest.raises(type(expected.value)):
        lf.select("a").collect()


def test_scan_ipc_stream_options() -> None:
    file = DF.write_ipc_stream(None).getvalue()
    lf = pl.scan_ipc_stream(file, n_rows=3, row_index_name="i", row_index_offset=5)
    expected = DF.head(3).with_row_index("i", 5)
    assert lf.collect_schema() == expected.schema
    assert_frame_equal(lf.collect(), expected)
    assert_frame_equal(lf.select("i").collect(), expected.select("i"))
    assert_frame_equal(lf.select("b", "i").collect(), expected.select("b", "i"))
    assert_frame_equal(lf.slice(1, 9).collect(), expected.slice(1, 9))
    assert lf.select(pl.len()).collect().item() == 3


def test_scan_avro_n_rows() -> None:
    file = io.BytesIO()
    DF.write_avro(file)
    file.seek(0)
    lf = pl.scan_avro(file, n_rows=3)
    assert_frame_equal(lf.collect(), DF.head(3))
    assert_frame_equal(lf.select("b").head(2).collect(), DF.select("b").head(2))
    assert lf.select(pl.len()).collect().item() == 3


def test_scan_json_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    text = io.StringIO('[{"a":1,"b":2.5},{"a":null,"b":4}]')
    schema = {"a": pl.Int8, "b": pl.Float32, "c": pl.String}
    read: list[Any] = []
    original = pl.io.json.read._deferred_blocks.read_json

    def read_json(source: Any, *args: Any) -> pl.DataFrame:
        read.append(source.getvalue())
        return original(source, *args)

    monkeypatch.setattr(pl.io.json.read._deferred_blocks, "read_json", read_json)
    lf = pl.scan_json(text, schema=schema, schema_overrides={"b": pl.Float64})
    expected = pl.read_json(text, schema=schema, schema_overrides={"b": pl.Float64})
    read.clear()
    # Given a schema, the file is not read to find it out.
    assert lf.collect_schema() == expected.schema
    assert read == [b"[]"]
    assert_frame_equal(lf.collect(), expected)
    assert_frame_equal(lf.select("b").collect(), expected.select("b"))
