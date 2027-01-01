"""Functions for reading data."""

from pereg.io.arrow_c_stream import scan_arrow_c_stream
from pereg.io.avro import read_avro, scan_avro
from pereg.io.clipboard import read_clipboard
from pereg.io.csv import read_csv, scan_csv
from pereg.io.database import read_database, read_database_uri, scan_database
from pereg.io.delta import read_delta, scan_delta
from pereg.io.external_reader.api import scan_external_reader
from pereg.io.iceberg import delete_iceberg, scan_iceberg
from pereg.io.ipc import (
    read_ipc,
    read_ipc_schema,
    read_ipc_stream,
    scan_ipc,
    scan_ipc_stream,
)
from pereg.io.json import read_json, scan_json
from pereg.io.lance import scan_lance
from pereg.io.lines import read_lines, scan_lines
from pereg.io.ndjson import read_ndjson, scan_ndjson
from pereg.io.parquet import (
    ParquetDecryptionProperties,
    ParquetEncryptionProperties,
    read_parquet,
    read_parquet_metadata,
    read_parquet_schema,
    scan_parquet,
)
from pereg.io.partition import (
    FileProviderArgs,
    PartitionBy,
)
from pereg.io.plugins import _defer as defer
from pereg.io.pyarrow_dataset import scan_pyarrow_dataset
from pereg.io.scan_options import ScanCastOptions
from pereg.io.spreadsheet import read_excel, read_ods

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
    "scan_avro",
    "scan_csv",
    "scan_delta",
    "scan_external_reader",
    "scan_database",
    "scan_iceberg",
    "scan_ipc",
    "scan_ipc_stream",
    "scan_json",
    "scan_lance",
    "scan_lines",
    "scan_ndjson",
    "scan_parquet",
    "scan_pyarrow_dataset",
    "ScanCastOptions",
]
