//! Expressions whose result has another number of rows than their input, as operations on rows.

use polars_plan::plans::expr_ir::ExprIR;

use super::deferred::{
    Operation, can_run_later, deferred_opt_flags, last_node, to_valid_expr, width,
};
use super::*;

/// The largest `k` for which `top_k_by` keeps only the first rows while it runs.
#[cfg(feature = "top_k")]
const MAX_TOP_K: usize = 10_000;

/// The most memory that the rows which `extend_constant` adds can take, in bytes.
const MAX_CONSTANT_BYTES: f64 = (1 << 20) as f64;

impl LazyFrame {
    /// If the last operation only selects the values with the largest or smallest keys, returns
    /// them if all their keys are different. Of equal ones, the in-memory engine picks some that
    /// depend on all other rows.
    #[cfg(feature = "top_k")]
    pub fn with_distinct_top_k(&self) -> PolarsResult<Option<LazyFrame>> {
        let plan = LazyFrame::from(last_node(&self.logical_plan).clone());
        if !matches!(&plan.logical_plan, DslPlan::Select { expr, .. } if expr.len() == 1) {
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
        let [e] = exprs.as_slice() else {
            return Ok(None);
        };
        let AExpr::Function {
            input: inputs,
            function: IRFunctionExpr::TopKBy { descending, .. },
            ..
        } = arena.get(e.node())
        else {
            return Ok(None);
        };
        let AExpr::Literal(k) = arena.get(inputs[1].node()) else {
            return Ok(None);
        };
        let Some(k) = k.extract_usize().ok().filter(|k| *k <= MAX_TOP_K) else {
            return Ok(None);
        };
        // The function returns no value for a single row that it gets for all others.
        let has_rows = |e: &ExprIR| aexpr_to_leaf_names_iter(e.node(), &arena).next().is_some();
        let keys = &inputs[2..];
        if !std::iter::once(&inputs[0])
            .chain(keys)
            .all(|e| has_rows(e) && can_run_later(e.node(), &schema, &arena, false))
            || keys.iter().any(|key| {
                (key.dtype(&schema, &arena))
                    .map_or(true, |dtype| dtype.is_nested() || dtype.is_object())
            })
        {
            return Ok(None);
        }
        let mut columns = Vec::with_capacity(inputs.len() - 1);
        for (i, e) in keys.iter().chain([&inputs[0]]).enumerate() {
            let Some(expr) = to_valid_expr(e.node(), &arena) else {
                return Ok(None);
            };
            columns.push(expr.alias(PlSmallStr::from_string(i.to_string())));
        }
        let names: Vec<_> = (0..columns.len())
            .map(|i| PlSmallStr::from_string(i.to_string()))
            .collect();
        let (value, keys) = names.split_last().unwrap();
        // As in the function.
        let options = SortMultipleOptions::default()
            .with_order_descending_multi(descending.iter().map(|x| !x))
            .with_nulls_last_multi(keys.iter().map(|_| true));
        let by: Vec<_> = keys.iter().cloned().map(Expr::Column).collect();
        let rows = input
            .select(columns)
            .sort_by_exprs(by, options.clone())
            // With the first row that is not returned.
            .slice(Slice::head(k + 1))
            .with_optimizations(deferred_opt_flags(false))
            .collect()?;
        let distinct =
            rows.unique_impl(true, Some(keys.to_vec()), UniqueKeepStrategy::Any, None)?;
        if distinct.height() < rows.height() {
            return Ok(None);
        }
        let rows = rows
            .sort(keys.iter().cloned(), options)?
            .slice(Slice::head(k));
        let mut values = rows.column(value)?.clone();
        values.rename(e.output_name().clone());
        Ok(Some(values.into_frame().lazy()))
    }

    /// If the last operation selects such an expression, replaces it by others, which can run
    /// later. Returns `None` if this is not so.
    pub fn with_simpler_rows(&self) -> PolarsResult<Option<LazyFrame>> {
        let plan = LazyFrame::from(last_node(&self.logical_plan).clone());
        let DslPlan::Select { expr, .. } = &plan.logical_plan else {
            return Ok(None);
        };
        if expr.len() != 1 {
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
        let [e] = exprs.as_slice() else {
            return Ok(None);
        };
        let name = e.output_name();
        // The values that the function gets.
        let values = |node: Node| -> Option<LazyFrame> {
            let has_rows = aexpr_to_leaf_names_iter(node, &arena).next().is_some();
            if !has_rows || !can_run_later(node, &schema, &arena, false) {
                return None;
            }
            let expr = to_valid_expr(node, &arena)?;
            Some(input.clone().select([expr.alias(name.clone())]))
        };
        let value = || Expr::Column(name.clone());
        let new = match arena.get(e.node()) {
            AExpr::Explode { expr, options } => {
                let dtype = ToFieldContext::new(&arena, &schema);
                let dtype = arena.get(*expr).to_dtype(&dtype)?;
                if !dtype.is_list() && !dtype.is_array() {
                    return Ok(None);
                }
                let names = Selector::ByName {
                    names: [name.clone()].into(),
                    strict: true,
                };
                values(*expr).map(|ldf| ldf.explode(names, *options))
            },
            AExpr::Function {
                input: inputs,
                function,
                ..
            } => match function {
                #[cfg(feature = "dtype-array")]
                IRFunctionExpr::ArrayExpr(IRArrayFunction::Explode(options))
                    if inputs[0]
                        .dtype(&schema, &arena)
                        .is_ok_and(|dtype| dtype.is_array()) =>
                {
                    let names = Selector::ByName {
                        names: [name.clone()].into(),
                        strict: true,
                    };
                    values(inputs[0].node()).map(|ldf| ldf.explode(names, *options))
                },
                IRFunctionExpr::DropNulls => {
                    values(inputs[0].node()).map(|ldf| ldf.filter(value().is_not_null()))
                },
                IRFunctionExpr::DropNans
                    if inputs[0]
                        .dtype(&schema, &arena)
                        .is_ok_and(|dtype| dtype.is_float()) =>
                {
                    let is_kept = value().is_not_nan().or(value().is_null());
                    values(inputs[0].node()).map(|ldf| ldf.filter(is_kept))
                },
                IRFunctionExpr::ConcatExpr { rechunk: false } => {
                    let dtype = e.dtype(&schema, &arena)?;
                    let has_dtype =
                        |e: &ExprIR| (e.dtype(&schema, &arena)).is_ok_and(|other| other == dtype);
                    if !inputs.iter().all(has_dtype) {
                        return Ok(None);
                    }
                    let inputs = inputs.iter().map(|e| values(e.node()));
                    let Some(inputs) = inputs.collect::<Option<Vec<_>>>() else {
                        return Ok(None);
                    };
                    let args = UnionArgs {
                        maintain_order: true,
                        ..Default::default()
                    };
                    Some(concat(inputs, args)?)
                },
                IRFunctionExpr::ExtendConstant => {
                    let AExpr::Literal(n) = arena.get(inputs[2].node()) else {
                        return Ok(None);
                    };
                    let AExpr::Literal(constant) = arena.get(inputs[1].node()) else {
                        return Ok(None);
                    };
                    let (Ok(n @ 1..), true) = (n.extract_i64(), constant.is_scalar()) else {
                        return Ok(None);
                    };
                    let dtype = e.dtype(&schema, &arena)?;
                    if n as f64 * width(dtype) > MAX_CONSTANT_BYTES || dtype.is_nested() {
                        return Ok(None);
                    }
                    let Some(first) = values(inputs[0].node()) else {
                        return Ok(None);
                    };
                    let constant = constant.to_any_value().unwrap_or(AnyValue::Null);
                    let none = Column::new_empty(name.clone(), dtype);
                    let added = none.extend_constant(constant, n as usize)?;
                    let args = UnionArgs {
                        maintain_order: true,
                        ..Default::default()
                    };
                    Some(concat([first, added.into_frame().lazy()], args)?)
                },
                _ => None,
            },
            _ => None,
        };
        Ok(new)
    }
}
