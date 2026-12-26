//! Define the Polars exception hierarchy.

use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyWarning};

// Errors
create_exception!(pereg.exceptions, PolarsError, PyException);
create_exception!(pereg.exceptions, ColumnNotFoundError, PolarsError);
create_exception!(pereg.exceptions, ComputeError, PolarsError);
create_exception!(pereg.exceptions, DuplicateError, PolarsError);
create_exception!(pereg.exceptions, InvalidOperationError, PolarsError);
create_exception!(pereg.exceptions, NoDataError, PolarsError);
create_exception!(pereg.exceptions, OutOfBoundsError, PolarsError);
create_exception!(pereg.exceptions, SQLInterfaceError, PolarsError);
create_exception!(pereg.exceptions, SQLSyntaxError, PolarsError);
create_exception!(pereg.exceptions, SchemaError, PolarsError);
create_exception!(pereg.exceptions, SchemaFieldNotFoundError, PolarsError);
create_exception!(pereg.exceptions, ShapeError, PolarsError);
create_exception!(pereg.exceptions, StringCacheMismatchError, PolarsError);
create_exception!(pereg.exceptions, StructFieldNotFoundError, PolarsError);

// Warnings
create_exception!(pereg.exceptions, PolarsWarning, PyWarning);
create_exception!(pereg.exceptions, PerformanceWarning, PolarsWarning);
create_exception!(
    pereg.exceptions,
    CategoricalRemappingWarning,
    PerformanceWarning
);
create_exception!(
    pereg.exceptions,
    MapWithoutReturnDtypeWarning,
    PolarsWarning
);
