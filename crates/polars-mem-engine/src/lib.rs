#![cfg_attr(
    feature = "allow_unused",
    allow(unused, dead_code, irrefutable_let_patterns)
)] // May be caused by some feature
mod executors;
pub mod function_ir;
mod planner;
mod prelude;
pub mod scan_predicate;

pub use executors::{Executor, column_to_mask, group_by_helper};
#[cfg(feature = "dynamic_group_by")]
pub use executors::{group_by_dynamic_helper, group_by_rolling_helper};
#[cfg(feature = "python")]
pub use planner::python_scan_predicate;
pub use planner::{StreamingExecutorBuilder, create_multiple_physical_plans, create_physical_plan};

polars_utils::define_unique_column_name!(
    #[cfg_attr(not(feature = "dynamic_group_by"), allow(dead_code))]
    "MEM"
);
