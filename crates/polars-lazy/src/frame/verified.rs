//! Operations that are known to not fail as they have run once.

use super::deferred::{
    Operation, can_run_later, deferred_opt_flags, last_node, min_compressed_bytes,
    runs_on_each_row, to_valid_expr, width,
};
use super::infallible::works_on_few_rows;
use super::*;

impl LazyFrame {
    /// Runs the last operation without keeping its result, if that is large and if this takes less
    /// time than to store it and to read it back. An operation that does not fail can run later,
    /// as a part of the next one.
    ///
    /// Returns `None` if this is no such operation, and the error if it fails.
    pub fn with_verified_operation(&self) -> PolarsResult<Option<LazyFrame>> {
        let plan = LazyFrame::from(last_node(&self.logical_plan).clone());
        if !matches!(
            plan.logical_plan,
            DslPlan::Select { .. } | DslPlan::HStack { .. }
        ) {
            return Ok(None);
        }
        let Some(Operation {
            input,
            schema,
            exprs,
            arena,
            ..
        }) = plan.last_operation()?
        else {
            return Ok(None);
        };
        let mut row_bytes = 0.0;
        let mut to_verify = Vec::new();
        for e in &exprs {
            if can_run_later(e.node(), &schema, &arena, true) {
                if !works_on_few_rows(std::slice::from_ref(e), &schema, &arena) {
                    return Ok(None);
                }
                continue;
            }
            let is_cheap = |ae: &AExpr| is_cheap_to_verify(ae, &schema, &arena);
            if !runs_on_each_row(e.node(), &schema, &arena, is_cheap) {
                return Ok(None);
            }
            let Some(expr) = to_valid_expr(e.node(), &arena) else {
                return Ok(None);
            };
            row_bytes += width(e.dtype(&schema, &arena)?);
            let name = PlSmallStr::from_string(to_verify.len().to_string());
            to_verify.push(expr.null_count().alias(name));
        }
        if to_verify.is_empty() {
            return Ok(None);
        }
        let Some(height) = input.height_if_cheap()? else {
            return Ok(None);
        };
        if height as f64 * row_bytes < min_compressed_bytes() as f64 {
            return Ok(None);
        }
        input
            .select(to_verify)
            .with_optimizations(deferred_opt_flags(false))
            .collect()?;
        let mut plan = plan.logical_plan;
        if let DslPlan::Select { options, .. } | DslPlan::HStack { options, .. } = &mut plan {
            options.is_verified = true;
        }
        Ok(Some(plan.into()))
    }
}

/// Whether a function computes each value from one row, and takes less time than to compress its
/// result.
fn is_cheap_to_verify(ae: &AExpr, schema: &Schema, exprs: &Arena<AExpr>) -> bool {
    let ctx = ToFieldContext::new(exprs, schema);
    let dtype = |node: Node| exprs.get(node).to_dtype(&ctx).ok();
    match ae {
        AExpr::Cast {
            expr, dtype: to, ..
        } => dtype(*expr)
            .is_some_and(|from| from.is_primitive_numeric() && to.is_primitive_numeric()),
        AExpr::Function {
            input, function, ..
        } => {
            let Some(first) = dtype(input[0].node()) else {
                return false;
            };
            match function {
                #[cfg(feature = "strings")]
                IRFunctionExpr::StringExpr(f) => match f {
                    IRStringFunction::FromCodePoint => first.is_primitive_numeric(),
                    #[cfg(feature = "binary_encoding")]
                    IRStringFunction::HexDecode(_) | IRStringFunction::Base64Decode(_) => {
                        first.is_string()
                    },
                    _ => false,
                },
                #[cfg(feature = "binary_encoding")]
                IRFunctionExpr::BinaryExpr(
                    IRBinaryFunction::HexDecode(_) | IRBinaryFunction::Base64Decode(_),
                ) => first.is_binary(),
                #[cfg(feature = "dtype-array")]
                IRFunctionExpr::ListExpr(IRListFunction::ToArray(_)) => {
                    (first.inner_dtype()).is_some_and(|inner| inner.is_primitive_numeric())
                },
                _ => false,
            }
        },
        _ => false,
    }
}
