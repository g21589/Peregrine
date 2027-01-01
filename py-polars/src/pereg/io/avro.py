from __future__ import annotations

from pathlib import Path
from typing import IO, TYPE_CHECKING

from pereg import _deferred_blocks
from pereg._utils.unstable import unstable
from pereg._utils.various import normalize_filepath
from pereg.io._utils import min_rows, parse_columns_arg, reread
from pereg.lazyframe._whole_frame import WholeFrame

if TYPE_CHECKING:
    from pereg import DataFrame, LazyFrame
    from pereg._typing import SchemaDict


@unstable()
def read_avro(
    source: str | Path | IO[bytes] | bytes,
    *,
    columns: list[int] | list[str] | None = None,
    n_rows: int | None = None,
) -> DataFrame:
    """
    Read into a DataFrame from Apache Avro format.

    .. warning::
        This functionality is considered **unstable**. It may be changed
        at any point without it being considered a breaking change.

    Parameters
    ----------
    source
        Path to a file or a file-like object (by "file-like object" we refer to objects
        that have a `read()` method, such as a file handler like the builtin `open`
        function, or a `BytesIO` instance). For file-like objects, the stream position
        may not be updated accordingly after reading.
    columns
        Columns to select. Accepts a list of column indices (starting at zero) or a list
        of column names.
    n_rows
        Stop reading from Apache Avro file after reading `n_rows`.

    Returns
    -------
    DataFrame
    """
    if isinstance(source, (str, Path)):
        source = normalize_filepath(source)
    projection, column_names = parse_columns_arg(columns)

    return _deferred_blocks.read_avro(source, column_names, projection, n_rows)


@unstable()
def scan_avro(
    source: str | Path | IO[bytes] | bytes, *, n_rows: int | None = None
) -> LazyFrame:
    """
    Lazily read from Apache Avro format.

    The file is read when the query runs, and only the columns that the query needs.

    .. warning::
        This functionality is considered **unstable**. It may be changed
        at any point without it being considered a breaking change.

    Parameters
    ----------
    source
        Path to a file or a file-like object (by "file-like object" we refer to objects
        that have a `read()` method, such as a file handler like the builtin `open`
        function, or a `BytesIO` instance).
    n_rows
        Stop reading from Apache Avro file after reading `n_rows`.

    Returns
    -------
    LazyFrame

    See Also
    --------
    read_avro

    Examples
    --------
    >>> pl.scan_avro("values.avro").filter(pl.col("a") > 1).collect()  # doctest: +SKIP
    """
    get_source = reread(source)

    def read(columns: list[str] | None, limit: int | None) -> DataFrame:
        if columns == []:
            columns = list(schema())[:1]
        return _deferred_blocks.read_avro(
            get_source(), columns, None, min_rows(n_rows, limit)
        )

    def schema() -> SchemaDict:
        return read(None, 0).schema

    return WholeFrame(read, schema).lazy("AVRO")
