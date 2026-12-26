"""Functions for reading data."""

from peregrine.io.arrow_c_stream import scan_arrow_c_stream
from peregrine.io.avro import read_avro
from peregrine.io.clipboard import read_clipboard
from peregrine.io.csv import read_csv, scan_csv
from peregrine.io.database import read_database, read_database_uri, scan_database
from peregrine.io.delta import read_delta, scan_delta
from peregrine.io.external_reader.api import scan_external_reader
from peregrine.io.iceberg import delete_iceberg, scan_iceberg
from peregrine.io.ipc import read_ipc, read_ipc_schema, read_ipc_stream, scan_ipc
from peregrine.io.json import read_json
from peregrine.io.lance import scan_lance
from peregrine.io.lines import read_lines, scan_lines
from peregrine.io.ndjson import read_ndjson, scan_ndjson
from peregrine.io.parquet import (
    ParquetDecryptionProperties,
    ParquetEncryptionProperties,
    read_parquet,
    read_parquet_metadata,
    read_parquet_schema,
    scan_parquet,
)
from peregrine.io.partition import (
    FileProviderArgs,
    PartitionBy,
)
from peregrine.io.plugins import _defer as defer
from peregrine.io.pyarrow_dataset import scan_pyarrow_dataset
from peregrine.io.scan_options import ScanCastOptions
from peregrine.io.spreadsheet import read_excel, read_ods

__all__ = [
    "defer",
    "delete_iceberg",
    "FileProviderArgs",
    "ParquetDecryptionProperties",
    "ParquetEncryptionProperties",
    "PartitionBy",
    "read_avro",
    "read_clipboard",
    "read_csv",
    "read_database",
    "read_database_uri",
    "read_delta",
    "read_excel",
    "read_ipc",
    "read_ipc_schema",
    "read_ipc_stream",
    "read_json",
    "read_lines",
    "read_ndjson",
    "read_ods",
    "read_parquet",
    "read_parquet_metadata",
    "read_parquet_schema",
    "scan_arrow_c_stream",
    "scan_csv",
    "scan_delta",
    "scan_external_reader",
    "scan_database",
    "scan_iceberg",
    "scan_ipc",
    "scan_lance",
    "scan_lines",
    "scan_ndjson",
    "scan_parquet",
    "scan_pyarrow_dataset",
    "ScanCastOptions",
]
