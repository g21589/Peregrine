//! Expressing functions that only the in-memory engine has, or that the streaming engine computes
//! in another way, by others with the same results that do not need whole columns in memory.

#[cfg(feature = "approx_unique")]
use polars_core::chunked_array::ops::ApproxNUniqueSketch;

use super::deferred::{Operation, may_be_computed_sorted, to_valid_expr, unordered_values};
use super::*;

/// A replacement for a function in an expression.
enum Replacement {
    /// The numbers and dates that `unique` returns are sorted.
    SortedUnique,
    #[cfg(feature = "approx_unique")]
    ApproxNUnique,
    #[cfg(all(feature = "cov", feature = "rank", feature = "propagate_nans"))]
    SpearmanCorrelation,
}

impl LazyFrame {
    /// Replaces such functions in the last operation of this plan. Returns `None` if it has none.
    pub fn with_streamable_functions(&self) -> PolarsResult<Option<LazyFrame>> {
        let Some(mut operation) = self.last_operation()? else {
            return Ok(None);
        };
        let mut replacements = Vec::new();
        for e in &operation.exprs {
            find_replacements(e.node(), &operation, &mut replacements);
        }
        if replacements.is_empty() {
            return Ok(None);
        }
        for (node, replacement) in replacements {
            let Some(new) = operation.replacement(node, replacement)? else {
                return Ok(None);
            };
            operation.arena.replace(node, new);
        }
        Ok(self.with_operation(operation))
    }
}

fn find_replacements(expr: Node, operation: &Operation, found: &mut Vec<(Node, Replacement)>) {
    let exprs = &operation.arena;
    let schema = &operation.schema;
    for node in unordered_values(expr, exprs) {
        if let AExpr::Function {
            input,
            function: IRFunctionExpr::Unique(false),
            ..
        } = exprs.get(node)
            && (input[0].dtype(schema, exprs))
                .is_ok_and(|dtype| dtype.is_integer() || dtype.is_temporal())
            && !has_groups(input[0].node(), exprs)
            && !may_be_computed_sorted(
                operation.input_node,
                input[0].node(),
                &operation.ir_arena,
                exprs,
            )
        {
            found.push((node, Replacement::SortedUnique));
        }
    }
    if has_groups(expr, exprs) {
        return;
    }
    for (node, ae) in exprs.iter(expr) {
        let AExpr::Function {
            input, function, ..
        } = ae
        else {
            continue;
        };
        match function {
            #[cfg(feature = "approx_unique")]
            IRFunctionExpr::ApproxNUnique
                if input[0]
                    .dtype(schema, exprs)
                    .is_ok_and(ApproxNUniqueSketch::has_dtype)
                    && aexpr_to_leaf_names_iter(node, exprs).next().is_some() =>
            {
                found.push((node, Replacement::ApproxNUnique))
            },
            #[cfg(all(feature = "cov", feature = "rank", feature = "propagate_nans"))]
            IRFunctionExpr::Correlation {
                method: IRCorrelationMethod::SpearmanRank(false),
            } if input.iter().all(|e| {
                e.is_length_preserving(exprs)
                    && e.dtype(schema, exprs)
                        .is_ok_and(|dtype| dtype.is_primitive_numeric())
            }) =>
            {
                found.push((node, Replacement::SpearmanCorrelation))
            },
            _ => {},
        }
    }
}

/// Whether some of an expression is evaluated for each group or list.
fn has_groups(expr: Node, exprs: &Arena<AExpr>) -> bool {
    exprs.iter(expr).any(|(_, ae)| {
        matches!(
            ae,
            AExpr::Over { .. }
                | AExpr::Rolling { .. }
                | AExpr::Eval { .. }
                | AExpr::StructEval { .. }
        )
    })
}

impl Operation {
    /// Returns `None` if this cannot be replaced after all.
    fn replacement(&mut self, node: Node, by: Replacement) -> PolarsResult<Option<AExpr>> {
        let ae = self.arena.get(node).clone();
        let AExpr::Function { input, .. } = &ae else {
            unreachable!()
        };
        match by {
            Replacement::SortedUnique => {
                let unique = self.arena.add(ae);
                Ok(Some(AExpr::Sort {
                    expr: unique,
                    options: SortOptions::default(),
                }))
            },
            #[cfg(feature = "approx_unique")]
            Replacement::ApproxNUnique => {
                let Some(values) = to_valid_expr(input[0].node(), &self.arena) else {
                    return Ok(None);
                };
                let values = self.input.clone().select([values.alias("")]);
                let mut sketch = ApproxNUniqueSketch::default();
                for df in values.into_blocks(BlockRows::AtMost(1 << 17), false)? {
                    sketch.add(df?.columns()[0].as_materialized_series())?;
                }
                let count = Scalar::from(sketch.count());
                Ok(Some(AExpr::Literal(LiteralValue::Scalar(count))))
            },
            #[cfg(all(feature = "cov", feature = "rank", feature = "propagate_nans"))]
            Replacement::SpearmanCorrelation => {
                use polars_defs::expr::{RankMethod, RankOptions};
                use polars_plan::plans::AExprBuilder;

                let input = input.clone();
                let mut ranks = Vec::with_capacity(2);
                for (values, other) in [(0, 1), (1, 0)] {
                    let dtype = input[values].dtype(&self.schema, &self.arena)?.clone();
                    let arena = &mut self.arena;
                    // Pairs with a null are left out.
                    let null = AExprBuilder::lit(LiteralValue::untyped_null(), arena);
                    let values = AExprBuilder::new_from_node(input[other].node())
                        .is_not_null(arena)
                        .ternary(input[values].node(), null, arena)
                        .cast(dtype.clone(), arena);
                    let options = RankOptions {
                        method: RankMethod::Average,
                        ..Default::default()
                    };
                    let rank = IRFunctionExpr::Rank {
                        options,
                        seed: None,
                    };
                    let mut rank = AExprBuilder::function(vec![values.expr_ir("")], rank, arena);
                    if dtype.is_float() {
                        rank = rank.cast(dtype, arena);
                    }
                    ranks.push(rank.expr_ir(""));
                }
                let method = IRFunctionExpr::Correlation {
                    method: IRCorrelationMethod::Pearson,
                };
                let correlation = AExprBuilder::function(ranks, method, &mut self.arena);
                Ok(Some(correlation.build(&self.arena)))
            },
        }
    }
}
