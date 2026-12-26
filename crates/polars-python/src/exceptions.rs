//! Define the Polars exception hierarchy.

use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyWarning};

// Errors
create_exception!(peregrine.exceptions, PolarsError, PyException);
create_exception!(peregrine.exceptions, ColumnNotFoundError, PolarsError);
create_exception!(peregrine.exceptions, ComputeError, PolarsError);
create_exception!(peregrine.exceptions, DuplicateError, PolarsError);
create_exception!(peregrine.exceptions, InvalidOperationError, PolarsError);
create_exception!(peregrine.exceptions, NoDataError, PolarsError);
create_exception!(peregrine.exceptions, OutOfBoundsError, PolarsError);
create_exception!(peregrine.exceptions, SQLInterfaceError, PolarsError);
create_exception!(peregrine.exceptions, SQLSyntaxError, PolarsError);
create_exception!(peregrine.exceptions, SchemaError, PolarsError);
create_exception!(peregrine.exceptions, SchemaFieldNotFoundError, PolarsError);
create_exception!(peregrine.exceptions, ShapeError, PolarsError);
create_exception!(peregrine.exceptions, StringCacheMismatchError, PolarsError);
create_exception!(peregrine.exceptions, StructFieldNotFoundError, PolarsError);

// Warnings
create_exception!(peregrine.exceptions, PolarsWarning, PyWarning);
create_exception!(peregrine.exceptions, PerformanceWarning, PolarsWarning);
create_exception!(
    peregrine.exceptions,
    CategoricalRemappingWarning,
    PerformanceWarning
);
create_exception!(
    peregrine.exceptions,
    MapWithoutReturnDtypeWarning,
    PolarsWarning
);
