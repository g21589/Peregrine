"""
Peregrine: Polars with lower memory use
=======================================

Peregrine is a fork of Polars, a fast library for data manipulation with an expressive, typed API.
It has the same API and is independent of Polars, so both can be used side by side.

Basic usage:

   >>> import peregrine as pl
   >>> df = pl.DataFrame(
   ...     {
   ...         "name": ["Alice", "Bob", "Charlie"],
   ...         "age": [25, 30, 35],
   ...         "city": ["New York", "London", "Tokyo"],
   ...     }
   ... )
   >>> df.filter(pl.col("age") > 28)
   shape: (2, 3)
   ┌─────────┬─────┬────────┐
   │ name    ┆ age ┆ city   │
   │ ---     ┆ --- ┆ ---    │
   │ str     ┆ i64 ┆ str    │
   ╞═════════╪═════╪════════╡
   │ Bob     ┆ 30  ┆ London │
   │ Charlie ┆ 35  ┆ Tokyo  │
   └─────────┴─────┴────────┘

User Guide: https://docs.pola.rs/
Python API Documentation: https://docs.pola.rs/api/python/stable/
Source Code: https://github.com/g21589/Peregrine
"""  # noqa: D400, W505, D205

import contextlib

with contextlib.suppress(ImportError):  # Module not available when building docs
    # We also configure the allocator before importing the Polars Rust bindings.
    # See https://github.com/pola-rs/polars/issues/18088,
    # https://github.com/pola-rs/polars/pull/21829.
    import os

    jemalloc_conf = "dirty_decay_ms:500,muzzy_decay_ms:1000"
    if os.environ.get("POLARS_THP") == "1":
        jemalloc_conf += ",thp:always,metadata_thp:always"
    if override := os.environ.get("_RJEM_MALLOC_CONF"):
        jemalloc_conf += "," + override
    os.environ["_RJEM_MALLOC_CONF"] = jemalloc_conf

    # Initialize polars on the rust side. This function is highly
    # unsafe and should only be called once.
    from peregrine._plr import __register_startup_deps
    from peregrine._warnings import _polars_warn

    # The allocator has read this by now. That of Polars has the same variable.
    if override:
        os.environ["_RJEM_MALLOC_CONF"] = override
    else:
        del os.environ["_RJEM_MALLOC_CONF"]

    __register_startup_deps(_polars_warn)

from typing import TYPE_CHECKING, Any

from peregrine import api, exceptions, plugins, selectors
from peregrine._utils.polars_version import get_polars_version as _get_polars_version

# TODO: remove need for importing wrap utils at top level
from peregrine._utils.wrap import wrap_df, wrap_s  # noqa: F401
from peregrine.catalog.unity import Catalog
from peregrine.config import Config
from peregrine.convert import (
    from_arrow,
    from_dataframe,
    from_dict,
    from_dicts,
    from_numpy,
    from_pandas,
    from_records,
    from_repr,
    from_torch,
    json_normalize,
)
from peregrine.dataframe import DataFrame
from peregrine.datatype_expr import DataTypeExpr
from peregrine.datatypes import (
    Array,
    BaseExtension,
    Binary,
    Boolean,
    Categorical,
    Categories,
    DataType,
    Date,
    Datetime,
    Decimal,
    Duration,
    Enum,
    Extension,
    Field,
    Float16,
    Float32,
    Float64,
    Int8,
    Int16,
    Int32,
    Int64,
    Int128,
    List,
    Map,
    Null,
    Object,
    String,
    Struct,
    Time,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    UInt128,
    Unknown,
    Utf8,
)
from peregrine.datatypes.extension import (
    get_extension_type,
    register_extension_type,
    unregister_extension_type,
)
from peregrine.expr import Expr
from peregrine.functions import (
    align_frames,
    all,
    all_horizontal,
    any,
    any_horizontal,
    approx_n_unique,
    arange,
    arctan2,
    arg_sort_by,
    arg_where,
    business_day_count,
    coalesce,
    col,
    collect_all,
    collect_all_async,
    concat,
    concat_arr,
    concat_list,
    concat_str,
    corr,
    count,
    cov,
    cum_count,
    cum_fold,
    cum_reduce,
    cum_sum,
    cum_sum_horizontal,
    date,
    date_diff,
    date_range,
    date_ranges,
    datetime,
    datetime_range,
    datetime_ranges,
    dtype_of,
    duration,
    element,
    escape_regex,
    exclude,
    explain_all,
    field,
    first,
    fold,
    format,
    from_epoch,
    head,
    implode,
    int_range,
    int_ranges,
    last,
    len,
    linear_space,
    linear_spaces,
    list,
    lit,
    map_batches,
    map_groups,
    max,
    max_horizontal,
    mean,
    mean_horizontal,
    median,
    merge_sorted,
    min,
    min_horizontal,
    n_unique,
    nth,
    ones,
    pipe_with_dtype,
    quantile,
    reduce,
    repeat,
    rolling_corr,
    rolling_cov,
    row_index,
    select,
    self_dtype,
    set_random_seed,
    sql_expr,
    std,
    struct,
    struct_with_fields,
    sum,
    sum_horizontal,
    tail,
    time,
    time_range,
    time_ranges,
    union,
    var,
    when,
    zeros,
)
from peregrine.interchange import CompatLevel
from peregrine.io import (
    FileProviderArgs,
    ParquetDecryptionProperties,
    ParquetEncryptionProperties,
    PartitionBy,
    ScanCastOptions,
    defer,
    delete_iceberg,
    read_avro,
    read_clipboard,
    read_csv,
    read_database,
    read_database_uri,
    read_delta,
    read_excel,
    read_ipc,
    read_ipc_schema,
    read_ipc_stream,
    read_json,
    read_lines,
    read_ndjson,
    read_ods,
    read_parquet,
    read_parquet_metadata,
    read_parquet_schema,
    scan_arrow_c_stream,
    scan_csv,
    scan_database,
    scan_delta,
    scan_external_reader,
    scan_iceberg,
    scan_ipc,
    scan_lance,
    scan_lines,
    scan_ndjson,
    scan_parquet,
    scan_pyarrow_dataset,
)
from peregrine.io.cloud import (
    CredentialProvider,
    CredentialProviderAWS,
    CredentialProviderAzure,
    CredentialProviderFunction,
    CredentialProviderFunctionReturn,
    CredentialProviderGCP,
)
from peregrine.lazyframe import (
    Engine,
    GPUEngine,
    InMemoryEngine,
    LazyFrame,
    QueryOptFlags,
    RemoteEngine,
    StreamingEngine,
)
from peregrine.meta import (
    build_info,
    get_index_type,
    show_versions,
    thread_pool_size,
)
from peregrine.schema import Schema
from peregrine.series import Series
from peregrine.sql import SQLContext, sql
from peregrine.string_cache import (
    StringCache,
    disable_string_cache,
    enable_string_cache,
    using_string_cache,
)

__version__: str = _get_polars_version()
del _get_polars_version

__all__ = [
    # modules
    "api",
    "exceptions",
    "plugins",
    "selectors",
    # core classes
    "DataFrame",
    "Expr",
    "LazyFrame",
    "Series",
    # Engine configuration
    "Engine",
    "GPUEngine",
    "InMemoryEngine",
    "RemoteEngine",
    "StreamingEngine",
    # schema
    "Schema",
    # datatype_expr
    "DataTypeExpr",
    # datatypes
    "Array",
    "BaseExtension",
    "Binary",
    "Boolean",
    "Categorical",
    "Categories",
    "DataType",
    "Date",
    "Datetime",
    "Decimal",
    "Duration",
    "Enum",
    "Extension",
    "Field",
    "Float16",
    "Float32",
    "Float64",
    "Int8",
    "Int16",
    "Int32",
    "Int64",
    "Int128",
    "List",
    "Map",
    "Null",
    "Object",
    "String",
    "Struct",
    "Time",
    "UInt8",
    "UInt16",
    "UInt32",
    "UInt64",
    "UInt128",
    "Unknown",
    "Utf8",
    # datatypes.extension
    "register_extension_type",
    "unregister_extension_type",
    "get_extension_type",
    # peregrine.io
    "defer",
    "FileProviderArgs",
    "ParquetDecryptionProperties",
    "ParquetEncryptionProperties",
    "PartitionBy",
    "ScanCastOptions",
    "delete_iceberg",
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
    "Catalog",
    # peregrine.io.cloud
    "CredentialProvider",
    "CredentialProviderAWS",
    "CredentialProviderAzure",
    "CredentialProviderFunction",
    "CredentialProviderFunctionReturn",
    "CredentialProviderGCP",
    # peregrine.stringcache
    "StringCache",
    "disable_string_cache",
    "enable_string_cache",
    "using_string_cache",
    # peregrine.config
    "Config",
    # peregrine.functions.whenthen
    "when",
    # peregrine.functions
    "align_frames",
    "arg_where",
    "business_day_count",
    "concat",
    "union",
    "dtype_of",
    "struct_with_fields",
    "date_range",
    "date_ranges",
    "datetime_range",
    "datetime_ranges",
    "element",
    "merge_sorted",
    "ones",
    "repeat",
    "self_dtype",
    "time_range",
    "time_ranges",
    "zeros",
    "escape_regex",
    # peregrine.functions.aggregation
    "all",
    "all_horizontal",
    "any",
    "any_horizontal",
    "cum_sum",
    "cum_sum_horizontal",
    "max",
    "max_horizontal",
    "mean_horizontal",
    "min",
    "min_horizontal",
    "sum",
    "sum_horizontal",
    # peregrine.functions.lazy
    "approx_n_unique",
    "arange",
    "arctan2",
    "arg_sort_by",
    "coalesce",
    "col",
    "collect_all",
    "collect_all_async",
    "concat_arr",
    "concat_list",
    "concat_str",
    "corr",
    "count",
    "cov",
    "cum_count",
    "cum_fold",
    "cum_reduce",
    "date",
    "date_diff",
    "datetime",
    "duration",
    "exclude",
    "explain_all",
    "field",
    "first",
    "fold",
    "format",
    "from_epoch",
    "head",
    "implode",
    "int_range",
    "int_ranges",
    "last",
    "linear_space",
    "linear_spaces",
    "lit",
    "list",
    "map_batches",
    "map_groups",
    "mean",
    "median",
    "n_unique",
    "nth",
    "pipe_with_dtype",
    "quantile",
    "reduce",
    "rolling_corr",
    "rolling_cov",
    "row_index",
    "select",
    "std",
    "struct",
    "tail",
    "time",
    "var",
    # peregrine.functions.len
    "len",
    # peregrine.functions.random
    "set_random_seed",
    # peregrine.convert
    "from_arrow",
    "from_dataframe",
    "from_dict",
    "from_dicts",
    "from_numpy",
    "from_pandas",
    "from_records",
    "from_repr",
    "from_torch",
    "json_normalize",
    # peregrine.meta
    "build_info",
    "get_index_type",
    "show_versions",
    "thread_pool_size",
    # peregrine.sql
    "SQLContext",
    "sql",
    "sql_expr",
    "CompatLevel",
    # optimization
    "QueryOptFlags",
]


if not TYPE_CHECKING:
    with contextlib.suppress(ImportError):  # Module not available when building docs
        import peregrine._plr as plr

    # This causes typechecking to resolve any Polars module attribute
    # as Any regardless of existence so we check for TYPE_CHECKING, see #24334.
    def __getattr__(name: str) -> Any:
        # Backwards compatibility for plugins. This used to be called `peregrine.polars`,  # noqa: W505
        # but is now `peregrine._plr`.
        if name == "polars":
            return plr
        elif name == "_allocator":
            return plr._allocator

        # Deprecate re-export of exceptions at top-level
        if name in dir(exceptions):
            msg = (
                f"accessing `{name}` from the top-level `peregrine` module was deprecated "
                "in version 1.0.0. Import it directly from the `peregrine.exceptions` module "
                f"instead, e.g.: `from peregrine.exceptions import {name}`"
            )
            raise exceptions.AttributeRemovedError(msg)

        # Deprecate data type groups at top-level
        import peregrine.datatypes.group as dtgroup

        if name in dir(dtgroup):
            msg = (
                f"`{name}` was deprecated in version 1.0.0. Define your own data type groups or "
                "use the `peregrine.selectors` module for selecting columns of a certain data type."
            )
            raise exceptions.AttributeRemovedError(msg)

        # Functions removed in 2.0
        removed = {
            "arctan2d": "use `arctan2` followed by `.degrees()` instead.",
            "groups": "use `df.with_row_index().group_by(...).agg(pl.col('index'))` instead.",
            "read_csv_batched": "use `scan_csv` instead, in conjunction with `LazyFrame.collect(engine='streaming')`.",
            "threadpool_size": "it was renamed; use `thread_pool_size` instead.",
        }
        if name in removed:
            msg = f"`{name}` was removed in version 2.0; {removed[name]}"
            raise exceptions.AttributeRemovedError(msg)

        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)
