from __future__ import annotations

from io import BytesIO, StringIO
from pathlib import Path
from typing import TYPE_CHECKING

from pereg import _deferred_blocks
from pereg._utils.various import normalize_filepath
from pereg.datatypes import N_INFER_DEFAULT
from pereg.io._utils import reread
from pereg.lazyframe._whole_frame import WholeFrame

if TYPE_CHECKING:
    from io import IOBase

    from pereg import DataFrame, LazyFrame
    from pereg._typing import SchemaDefinition, SchemaDict


def read_json(
    source: str | Path | IOBase | bytes,
    *,
    schema: SchemaDefinition | None = None,
    schema_overrides: SchemaDefinition | None = None,
    infer_schema_length: int | None = N_INFER_DEFAULT,
) -> DataFrame:
    """
    Read into a DataFrame from a JSON file.

    Parameters
    ----------
    source
        Path to a file or a file-like object (by "file-like object" we refer to objects
        that have a `read()` method, such as a file handler like the builtin `open`
        function, or a `BytesIO` instance). For file-like objects, the stream position
        may not be updated accordingly after reading.
    schema : Sequence of str, (str,DataType) pairs, or a {str:DataType,} dict
        The DataFrame schema may be declared in several ways:

        * As a dict of {name:type} pairs; if type is None, it will be auto-inferred.
        * As a list of column names; in this case types are automatically inferred.
        * As a list of (name,type) pairs; this is equivalent to the dictionary form.

        If you supply a list of column names that does not match the names in the
        underlying data, the names given here will overwrite them. The number
        of names given in the schema should match the underlying data dimensions.
    schema_overrides : dict, default None
        Support type specification or override of one or more columns; note that
        any dtypes inferred from the schema param will be overridden.
    infer_schema_length
        The maximum number of rows to scan for schema inference.
        If set to `None`, the full data may be scanned *(this is slow)*.

    See Also
    --------
    read_ndjson
    scan_json

    Notes
    -----
    JSON objects can be read as :class:`Map` with String, Categorical or Enum keys.
    Specify Map through `schema` or `schema_overrides`; it is never inferred.
    Duplicate keys retain their first position and last value.

    Examples
    --------
    >>> from io import StringIO
    >>> json_str = '[{"foo":1,"bar":6},{"foo":2,"bar":7},{"foo":3,"bar":8}]'
    >>> pl.read_json(StringIO(json_str))
    shape: (3, 2)
    ┌─────┬─────┐
    │ foo ┆ bar │
    │ --- ┆ --- │
    │ i64 ┆ i64 │
    ╞═════╪═════╡
    │ 1   ┆ 6   │
    │ 2   ┆ 7   │
    │ 3   ┆ 8   │
    └─────┴─────┘

    With the schema defined.

    >>> pl.read_json(StringIO(json_str), schema={"foo": pl.Int64, "bar": pl.Float64})
    shape: (3, 2)
    ┌─────┬─────┐
    │ foo ┆ bar │
    │ --- ┆ --- │
    │ i64 ┆ f64 │
    ╞═════╪═════╡
    │ 1   ┆ 6.0 │
    │ 2   ┆ 7.0 │
    │ 3   ┆ 8.0 │
    └─────┴─────┘
    """
    if isinstance(source, StringIO):
        source = BytesIO(source.getvalue().encode())
    elif isinstance(source, (str, Path)):
        source = normalize_filepath(source)

    return _deferred_blocks.read_json(
        source, infer_schema_length, schema, schema_overrides
    )


def scan_json(
    source: str | Path | IOBase | bytes,
    *,
    schema: SchemaDefinition | None = None,
    schema_overrides: SchemaDefinition | None = None,
    infer_schema_length: int | None = N_INFER_DEFAULT,
) -> LazyFrame:
    """
    Lazily read from a JSON file.

    The file is read when the query runs, and always as a whole. Files with one JSON
    object per line can be read in parts, see `scan_ndjson`.

    Parameters
    ----------
    source
        Path to a file or a file-like object (by "file-like object" we refer to objects
        that have a `read()` method, such as a file handler like the builtin `open`
        function, or a `BytesIO` instance).
    schema : {str:DataType,} dict
        The names and data types of the columns. Without them, the file has to be read
        to find them out, for example for `collect_schema`. What was read then is what
        the next query gets, without reading the file again.
    schema_overrides : dict, default None
        Support type specification or override of one or more columns; note that
        any dtypes inferred from the schema param will be overridden.
    infer_schema_length
        The maximum number of rows to scan for schema inference.
        If set to `None`, the full data may be scanned *(this is slow)*.

    Returns
    -------
    LazyFrame

    See Also
    --------
    read_json
    scan_ndjson

    Examples
    --------
    >>> from io import StringIO
    >>> json_str = '[{"foo":1,"bar":6},{"foo":2,"bar":7},{"foo":3,"bar":8}]'
    >>> pl.scan_json(StringIO(json_str)).filter(pl.col("foo") > 1).collect()
    shape: (2, 2)
    ┌─────┬─────┐
    │ foo ┆ bar │
    │ --- ┆ --- │
    │ i64 ┆ i64 │
    ╞═════╪═════╡
    │ 2   ┆ 7   │
    │ 3   ┆ 8   │
    └─────┴─────┘
    """
    get_source = reread(source)

    def read(_columns: list[str] | None, _limit: int | None) -> DataFrame:
        return _deferred_blocks.read_json(
            get_source(), infer_schema_length, schema, schema_overrides
        )

    def known_schema() -> SchemaDict:
        # As `read_json` would return it.
        return _deferred_blocks.read_json(
            BytesIO(b"[]"), infer_schema_length, schema, schema_overrides
        ).schema

    return WholeFrame(read, None if schema is None else known_schema).lazy("JSON")
