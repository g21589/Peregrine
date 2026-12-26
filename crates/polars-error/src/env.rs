use std::env::{self, VarError};

/// Fetches the environment variable of an option that `Config` can set in Python.
///
/// Polars keeps these options in variables such as `POLARS_FMT_MAX_ROWS`. A program can use both
/// Polars and Peregrine, so the `Config` of Peregrine writes to `PEREGRINE_FMT_MAX_ROWS` instead.
/// This variable is preferred. Its value `default` hides that of Polars.
pub fn env_var(name: &str) -> Result<String, VarError> {
    if let Some(option) = name.strip_prefix("POLARS_") {
        match env::var(format!("PEREGRINE_{option}")) {
            Ok(value) if value == "default" => return Err(VarError::NotPresent),
            Err(VarError::NotPresent) => {},
            result => return result,
        }
    }
    env::var(name)
}
