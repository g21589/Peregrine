//! Plans that read deferred DataFrames.
//!
//! A deferred DataFrame stands for the result of a plan over pinned files (see
//! [`SourceFile`](polars_utils::source_file::SourceFile)) that has not been collected. This
//! module decides which operations can stay deferred, and keeps the columns in memory that are
//! read time and again: those of a file in a [`ColumnCache`], those of a result in a
//! [`DerivedFrame`].

use std::any::Any;
use std::sync::{Arc, Mutex};

use polars_core::chunked_array::cast::CastOptions;
use polars_core::chunked_array::ops::sort::is_arg_sort_stable;
use polars_core::prelude::*;
use polars_core::series::IsSorted;
#[cfg(feature = "dynamic_group_by")]
use polars_defs::time::group_by::ClosedWindow;
use polars_plan::dsl::{FileScanIR, ScanSources};
use polars_plan::plans::expr_ir::ExprIR;
use polars_plan::prelude::*;
use polars_plan::utils::{aexpr_to_leaf_names_iter, has_aexpr};
use polars_utils::arena::{Arena, Node};
use polars_utils::source_file::Pin;
use polars_utils::unitvec;

use super::run_in_memory_query;
use crate::prelude::*;

/// The flags to run an operation on deferred DataFrames with. The operation has to raise the same
/// errors as on any other DataFrame (`EAGER`), but its plan is optimized as a lazy one.
///
/// Set `sees_input_order` if the order in which rows with equal keys are returned depends on the
/// order of the input, though the plan says that it does not matter.
fn deferred_opt_flags(sees_input_order: bool) -> OptFlags {
    // Reordered joins return their rows in another order.
    let flags = (OptFlags::default() | OptFlags::EAGER) - OptFlags::JOIN_ORDER;
    if sees_input_order {
        flags - OptFlags::SORT_COLLAPSE - OptFlags::CHECK_ORDER_OBSERVE - OptFlags::SLICE_PUSHDOWN
    } else {
        flags
    }
}

pub(super) fn is_deferred(flags: OptFlags) -> bool {
    flags.contains(deferred_opt_flags(true))
}

fn pin(sources: &ScanSources) -> Option<&Arc<Pin>> {
    match sources {
        ScanSources::Files(files) => match files.as_ref() {
            [file] => file.pin(),
            _ => None,
        },
        _ => None,
    }
}

/// Tells the optimizer that sorts keep rows with equal keys in their order.
pub(super) fn make_sorts_stable(top: Node, flags: OptFlags, ir: &mut Arena<IR>) {
    if !flags.contains(OptFlags::CHECK_ORDER_OBSERVE) {
        return;
    }
    let nodes: Vec<Node> = ir.iter(top).map(|(node, _)| node).collect();
    for node in nodes {
        if let IR::Sort { sort_options, .. } = ir.get_mut(node) {
            sort_options.maintain_order = true;
        }
    }
}

/// The engine and flags for an eager operation, or `None` if it reads no deferred DataFrame.
pub(super) fn engine_for(ldf: &LazyFrame) -> PolarsResult<Option<(Engine, OptFlags)>> {
    if !ldf.opt_state.eager()
        || !ldf.has_source(|plan| is_pinned_file(plan) || is_derived_frame(plan))
    {
        return Ok(None);
    }
    let plan = ldf.deferred_ir()?;
    let mut nodes = plan.lp_arena.iter(plan.lp_top);
    let can_stream = nodes.all(|(_, node)| can_stream(node, &plan));
    let sees_input_order = !can_stream
        || (plan.lp_arena.iter(plan.lp_top)).any(|(_, node)| !sorts_are_stable(node, &plan));
    let engine = if can_stream {
        Engine::Streaming
    } else {
        Engine::InMemory
    };
    Ok(Some((engine, deferred_opt_flags(sees_input_order))))
}

/// Whether a column can carry the flag that it is sorted, either way if `descending` is `None`.
/// The in-memory engine reverses such a column to sort it the other way, and with it the order of
/// rows with equal keys.
fn may_be_flagged_as_sorted(
    node: Node,
    name: &PlSmallStr,
    descending: Option<bool>,
    ir: &Arena<IR>,
    exprs: &Arena<AExpr>,
    seen: &mut PlHashSet<(Node, PlSmallStr, Option<bool>)>,
) -> bool {
    if !seen.insert((node, name.clone(), descending)) {
        // One flag is enough, so the first visit gave no other answer.
        return false;
    }
    let mut in_input =
        |input: Node, name| may_be_flagged_as_sorted(input, name, descending, ir, exprs, seen);
    let computed = match ir.get(node) {
        IR::Filter { input, .. } | IR::SimpleProjection { input, .. } | IR::Slice { input, .. } => {
            return in_input(*input, name);
        },
        IR::HConcat { inputs, .. } => {
            return inputs
                .iter()
                .any(|input| ir.get(*input).schema(ir).contains(name) && in_input(*input, name));
        },
        IR::Join {
            input_left,
            input_right,
            ..
        } => {
            let mut inputs = [*input_left, *input_right]
                .into_iter()
                .filter(|input| ir.get(*input).schema(ir).contains(name))
                .peekable();
            // Neither input has a column that is renamed.
            return inputs.peek().is_none() || inputs.any(|input| in_input(input, name));
        },
        IR::Sort {
            input,
            by_column,
            sort_options,
            ..
        } => {
            return if by_column[0].output_name() == name {
                descending.is_none_or(|descending| descending == sort_options.descending[0])
            } else {
                // A sort that has nothing to do keeps the flags.
                in_input(*input, name)
            };
        },
        IR::DataFrameScan { df, .. } => {
            return df.column(name).map_or(true, |c| match c.is_sorted_flag() {
                IsSorted::Ascending => descending != Some(true),
                IsSorted::Descending => descending != Some(false),
                IsSorted::Not => false,
            });
        },
        // Files are read without flags.
        #[cfg(feature = "parquet")]
        IR::Scan { scan_type, .. } if matches!(**scan_type, FileScanIR::Parquet { .. }) => {
            return false;
        },
        IR::Scan { scan_type, .. } => {
            let FileScanIR::Anonymous { options, function } = scan_type.as_ref() else {
                return true;
            };
            let Some(derived) = derived(options, function) else {
                return true;
            };
            let Ok(plan) = LazyFrame::from(derived.plan.clone()).deferred_ir() else {
                return true;
            };
            let (ir, exprs) = (&plan.lp_arena, &plan.expr_arena);
            let seen = &mut Default::default();
            return may_be_flagged_as_sorted(plan.lp_top, name, descending, ir, exprs, seen);
        },
        IR::Select { input, expr, .. } => expr
            .iter()
            .find(|e| e.output_name() == name)
            .map(|e| (*input, e)),
        IR::HStack {
            input, exprs: new, ..
        } => match new.iter().find(|e| e.output_name() == name) {
            Some(e) => Some((*input, e)),
            None => return in_input(*input, name),
        },
        _ => None,
    };
    let Some((input, expr)) = computed else {
        return true;
    };
    if let AExpr::Column(name) = exprs.get(expr.node()) {
        return in_input(input, name);
    }
    let mut leaves = aexpr_to_leaf_names_iter(expr.node(), exprs).peekable();
    // Literals are flagged.
    leaves.peek().is_none()
        || !is_simple(expr.node(), &ir.get(input).schema(ir), exprs)
        || leaves.any(|name| may_be_flagged_as_sorted(input, name, None, ir, exprs, seen))
}

/// Whether it is known that all sorts of this node keep rows with equal keys in their order.
fn sorts_are_stable(node: &IR, plan: &IRPlan) -> bool {
    match node {
        IR::Sort {
            input,
            by_column,
            sort_options,
            ..
        } => {
            let schema = plan.lp_arena.get(*input).schema(&plan.lp_arena);
            let dtypes: Option<Vec<_>> = by_column
                .iter()
                .map(|by| by.dtype(&schema, &plan.expr_arena).ok().cloned())
                .collect();
            let has_nulls = vec![true; by_column.len()];
            if let ([by], false) = (by_column.as_slice(), sort_options.maintain_order) {
                let (ir, exprs) = (&plan.lp_arena, &plan.expr_arena);
                let reverse = Some(!sort_options.descending[0]);
                let AExpr::Column(name) = exprs.get(by.node()) else {
                    return false;
                };
                if may_be_flagged_as_sorted(
                    *input,
                    name,
                    reverse,
                    ir,
                    exprs,
                    &mut Default::default(),
                ) {
                    return false;
                }
            }
            dtypes.is_some_and(|dtypes| is_arg_sort_stable(&dtypes, &has_nulls, sort_options))
        },
        _ => {
            let is_unstable_sort = |ae: &AExpr| matches!(ae, AExpr::SortBy { sort_options, .. } if !sort_options.maintain_order);
            !node
                .exprs()
                .any(|e| has_aexpr(e.node(), &plan.expr_arena, is_unstable_sort))
        },
    }
}

fn is_pinned_file(plan: &DslPlan) -> bool {
    matches!(plan, DslPlan::Scan { sources, .. } if pin(sources).is_some())
}

fn is_derived_frame(plan: &DslPlan) -> bool {
    let DslPlan::Scan { scan_type, .. } = plan else {
        return false;
    };
    matches!(
        scan_type.as_ref(),
        FileScanDsl::Anonymous { options, function, .. } if derived(options, function).is_some()
    )
}

/// Longer plans are run, so that they do not grow without bounds when a DataFrame is changed in a
/// loop.
const MAX_DEFERRED_NODES: usize = 32;

/// What is known about the result of a plan without collecting it.
pub struct Deferral {
    pub height: Option<usize>,
    /// Whether the plan can run later: it cannot fail, has no side effects and keeps the rows
    /// in order.
    pub can_defer: bool,
    /// Set if the result has the rows of the file. Lists the columns that are neither in the
    /// file nor in memory.
    pub computed_columns: Option<Vec<PlSmallStr>>,
    /// Whether the plan only reads files, so that it can become a part of any query.
    pub reads_only_files: bool,
}

impl LazyFrame {
    /// Returns `None` if this plan does not read a deferred DataFrame. Fails if an eager
    /// operation with this plan fails before it runs.
    pub fn deferral(&self) -> PolarsResult<Option<Deferral>> {
        let reads_only_files = !self.has_source(is_derived_frame);
        if reads_only_files && !self.has_source(is_pinned_file) {
            return Ok(None);
        }
        let plan = self.deferred_ir()?;
        let (ir, exprs) = (&plan.lp_arena, &plan.expr_arena);
        let n_nodes = ir.iter(plan.lp_top).count();
        if n_nodes > 2 * MAX_DEFERRED_NODES {
            // Also bounds the recursion below.
            return Ok(Some(Deferral {
                height: None,
                can_defer: false,
                computed_columns: None,
                reads_only_files,
            }));
        }
        let height = deferred_height(plan.lp_top, ir, exprs);
        let columns = stored_columns(plan.lp_top, ir, exprs);
        Ok(Some(Deferral {
            height: height.flatten(),
            can_defer: height.is_some() && n_nodes <= MAX_DEFERRED_NODES,
            computed_columns: columns.map(|columns| {
                let computed = columns.into_iter().filter(|c| c.1.is_none());
                computed.map(|c| c.0).collect()
            }),
            reads_only_files,
        }))
    }

    /// Replaces the computed columns of a plan, see [`Deferral`], by their contents.
    pub fn with_computed_columns(&self, computed: DataFrame) -> PolarsResult<LazyFrame> {
        let plan = self.deferred_ir()?;
        let columns = stored_columns(plan.lp_top, &plan.lp_arena, &plan.expr_arena)
            .ok_or_else(|| polars_err!(InvalidOperation: "the plan does not keep its rows"))?;

        let mut from_source = Vec::new();
        let mut in_memory = Vec::new();
        for (name, stored) in &columns {
            match stored {
                Some(Stored::InSource(source)) => {
                    from_source.push(col(source.clone()).alias(name.clone()))
                },
                Some(Stored::InMemory(column)) => {
                    in_memory.push(column.clone().with_name(name.clone()))
                },
                None => in_memory.push(computed.column(name)?.clone()),
            }
        }
        if from_source.is_empty() {
            return Ok(DataFrame::new_infer_height(in_memory)?.lazy());
        }
        let scan = self
            .logical_plan
            .into_iter()
            .find(|plan| is_pinned_file(plan) || is_derived_frame(plan))
            .unwrap();
        let file = LazyFrame::from(scan.clone()).select(from_source);
        if in_memory.is_empty() {
            return Ok(file);
        }
        let memory = DataFrame::new_infer_height(in_memory)?.lazy();
        let both = DslPlan::HConcat {
            inputs: vec![file.logical_plan, memory.logical_plan],
            options: HConcatOptions {
                strict: true,
                ..Default::default()
            },
        };
        let names = columns.into_iter().map(|(name, _)| col(name));
        Ok(LazyFrame::from(both).select(names.collect::<Vec<_>>()))
    }

    /// Returns a plan that reads the result of this one, see [`DerivedFrame`].
    pub fn into_derived(mut self, height: Option<usize>) -> PolarsResult<LazyFrame> {
        let schema = self.collect_schema()?;
        let derived = DerivedFrame {
            plan: self.logical_plan,
            schema: schema.clone(),
            contents: Mutex::new(DerivedColumns {
                height,
                columns: PlHashMap::default(),
            }),
        };
        let args = ScanArgsAnonymous {
            schema: Some(schema),
            name: DERIVED,
            ..Default::default()
        };
        LazyFrame::anonymous_scan(Arc::new(derived), args)
    }

    fn has_source(&self, f: impl Fn(&DslPlan) -> bool) -> bool {
        self.logical_plan.into_iter().any(f)
    }

    fn deferred_ir(&self) -> PolarsResult<IRPlan> {
        self.clone()
            .with_optimizations(deferred_opt_flags(false))
            .to_alp()
    }
}

/// Whether an aggregation gives the same result however it splits up its rows.
#[cfg(feature = "dynamic_group_by")]
fn never_rounds(agg: &ExprIR, schema: &Schema, exprs: &Arena<AExpr>) -> bool {
    let selects_a_value = match exprs.get(agg.node()) {
        AExpr::Len => true,
        AExpr::Agg(
            IRAggExpr::Min { input, .. }
            | IRAggExpr::Max { input, .. }
            | IRAggExpr::First(input)
            | IRAggExpr::Last(input),
        ) => matches!(exprs.get(*input), AExpr::Column(_)),
        _ => false,
    };
    selects_a_value
        || !has_aexpr(agg.node(), exprs, |ae| {
            ae.to_dtype(&ToFieldContext::new(exprs, schema))
                .map_or(true, |dtype| dtype.is_float())
        })
}

/// Whether the streaming engine gives the same result as the in-memory engine, which runs
/// operations on other DataFrames.
fn can_stream(node: &IR, plan: &IRPlan) -> bool {
    let exprs = &plan.expr_arena;
    // A user function has to get whole columns, and to be called as often as before.
    let is_user_function = |ae: &AExpr| {
        matches!(
            ae,
            AExpr::AnonymousFunction { .. } | AExpr::AnonymousAgg { .. }
        )
    };
    // The streaming engine returns rows with equal keys in the same order as the in-memory engine
    // if it knows the types of all keys and can use many threads.
    let is_unstable_sort = |ae: &AExpr| {
        matches!(
            ae,
            AExpr::SortBy { by, sort_options, .. } if by.len() > 1 && !sort_options.maintain_order
        )
    };
    if node.exprs().any(|e| {
        has_aexpr(e.node(), exprs, |ae| {
            is_user_function(ae) || is_unstable_sort(ae)
        })
    }) {
        return false;
    }
    match node {
        // The streaming engine broadcasts a column of one row to a column without rows, which
        // is an error in the in-memory engine.
        IR::Select { expr, .. } => expr.len() == 1 || expr.iter().all(|e| e.is_known_length(exprs)),
        IR::HStack { exprs: new, .. } => new.iter().all(|e| e.is_known_length(exprs)),
        IR::Sort {
            input,
            by_column,
            sort_options,
            ..
        } if !sorts_are_stable(node, plan) => {
            let schema = plan.lp_arena.get(*input).schema(&plan.lp_arena);
            sort_options.multithreaded
                && by_column.iter().all(|by| {
                    by.dtype(&schema, exprs)
                        .is_ok_and(|dtype| !dtype.to_storage().is_categorical() && !dtype.is_null())
                })
        },
        // Overlapping windows can share the rounding errors of float sums, which then depend on
        // how the rows are split.
        #[cfg(feature = "dynamic_group_by")]
        IR::GroupBy {
            input,
            keys,
            aggs,
            options,
            ..
        } if options.rolling.is_some() || options.dynamic.is_some() => {
            let schema = plan.lp_arena.get(*input).schema(&plan.lp_arena);
            let is_overlapping = options
                .dynamic
                .as_ref()
                .is_none_or(|o| match o.closed_window {
                    ClosedWindow::Both => o.period >= o.every,
                    _ => o.period > o.every,
                });
            keys.is_empty()
                && (!is_overlapping || aggs.iter().all(|agg| never_rounds(agg, &schema, exprs)))
        },
        // Other row order.
        #[cfg(feature = "pivot")]
        IR::MapFunction {
            function: FunctionIR::Unpivot { .. },
            ..
        } => false,
        _ => true,
    }
}

#[derive(Clone)]
enum Stored {
    /// The name in the file or derived DataFrame.
    InSource(PlSmallStr),
    InMemory(Column),
}

/// Where the columns of the result are stored, or `None` for computed columns. Returns `None` if
/// the rows of the result can be others than those of the file.
fn stored_columns(
    node: Node,
    ir: &Arena<IR>,
    exprs: &Arena<AExpr>,
) -> Option<PlIndexMap<PlSmallStr, Option<Stored>>> {
    match ir.get(node) {
        IR::Scan { file_info, .. } => {
            // Fails for scans that are not supported.
            deferred_height(node, ir, exprs)?;
            let names = file_info.schema.iter_names_cloned();
            Some(
                names
                    .map(|n| (n.clone(), Some(Stored::InSource(n))))
                    .collect(),
            )
        },
        IR::DataFrameScan { df, .. } => {
            let columns = df.columns().iter().cloned();
            Some(
                columns
                    .map(|c| (c.name().clone(), Some(Stored::InMemory(c))))
                    .collect(),
            )
        },
        IR::SimpleProjection { input, columns } => {
            let mut stored = stored_columns(*input, ir, exprs)?;
            let names = columns.iter_names_cloned();
            names
                .map(|n| stored.swap_remove(&n).map(|c| (n, c)))
                .collect()
        },
        IR::Select { input, expr, .. } => {
            deferred_height(node, ir, exprs)?;
            let stored = stored_columns(*input, ir, exprs)?;
            let output = expr.iter().map(|e| {
                let column = match exprs.get(e.node()) {
                    AExpr::Column(name) => stored[name].clone(),
                    _ => None,
                };
                (e.output_name().clone(), column)
            });
            Some(output.collect())
        },
        IR::HStack {
            input, exprs: new, ..
        } => {
            let mut stored = stored_columns(*input, ir, exprs)?;
            stored.extend(new.iter().map(|e| (e.output_name().clone(), None)));
            Some(stored)
        },
        IR::MapFunction {
            input,
            function: FunctionIR::RowIndex { name, .. },
        } => {
            let mut stored = PlIndexMap::from_iter([(name.clone(), None)]);
            stored.extend(stored_columns(*input, ir, exprs)?);
            Some(stored)
        },
        IR::HConcat { inputs, .. } => {
            // Other than our own plans, this can combine two files or extend columns by nulls.
            let [file, memory] = inputs.as_slice() else {
                return None;
            };
            let IR::DataFrameScan { df, .. } = ir.get(*memory) else {
                return None;
            };
            if deferred_height(*file, ir, exprs)?.is_some_and(|height| height != df.height()) {
                return None;
            }
            let mut stored = stored_columns(*file, ir, exprs)?;
            stored.extend(stored_columns(*memory, ir, exprs)?);
            Some(stored)
        },
        _ => None,
    }
}

/// Returns `None` if the plan cannot run later, and `Some(None)` if only its height is unknown.
fn deferred_height(node: Node, ir: &Arena<IR>, exprs: &Arena<AExpr>) -> Option<Option<usize>> {
    let all_simple = |e: &[ExprIR], input: Node| {
        let schema = ir.get(input).schema(ir);
        e.iter().all(|e| is_simple(e.node(), &schema, exprs))
    };
    match ir.get(node) {
        IR::Scan {
            sources,
            scan_type,
            unified_scan_args,
            predicate: None,
            ..
        } if !unified_scan_args.has_row_index_or_slice() => match scan_type.as_ref() {
            FileScanIR::Anonymous { options, function } => {
                Some(derived(options, function)?.contents.lock().unwrap().height)
            },
            #[cfg(feature = "parquet")]
            FileScanIR::Parquet {
                metadata_per_source,
                ..
            } if pin(sources).is_some() => metadata_per_source
                .first_metadata()
                .map(|metadata| Some(metadata.num_rows)),
            _ => None,
        },
        IR::DataFrameScan { df, .. } => Some(Some(df.height())),
        IR::SimpleProjection { input, .. } => deferred_height(*input, ir, exprs),
        IR::HConcat { inputs, .. } if stored_columns(node, ir, exprs).is_some() => {
            // The height of the file or derived DataFrame can be unknown.
            deferred_height(*inputs.last()?, ir, exprs)
        },
        IR::Select { input, expr, .. } => {
            // Without a column, the result has one row.
            let has_column = expr
                .iter()
                .any(|e| aexpr_to_leaf_names_iter(e.node(), exprs).next().is_some());
            (has_column && all_simple(expr, *input)).then(|| deferred_height(*input, ir, exprs))?
        },
        IR::HStack {
            input, exprs: e, ..
        } => all_simple(e, *input).then(|| deferred_height(*input, ir, exprs))?,
        IR::Sort {
            input,
            by_column,
            slice: None,
            ..
        } => all_simple(by_column, *input).then(|| deferred_height(*input, ir, exprs))?,
        IR::Filter { input, predicate } if all_simple(std::slice::from_ref(predicate), *input) => {
            deferred_height(*input, ir, exprs).map(|_| None)
        },
        IR::Join {
            input_left,
            input_right,
            options,
            ..
        } => {
            use polars_defs::join::{JoinType as J, JoinValidation, MaintainOrderJoin};

            let JoinTypeOptionsIR::Equi {
                on,
                fused_predicate: None,
            } = &options.options
            else {
                return None;
            };
            let args = &options.args;
            let mut is_supported = matches!(args.how, J::Inner | J::Left | J::Right);
            #[cfg(feature = "semi_anti_join")]
            {
                is_supported |= matches!(args.how, J::Semi | J::Anti);
            }
            (is_supported
                && args.validation == JoinValidation::ManyToMany
                && args.maintain_order != MaintainOrderJoin::None
                && on.iter().all(|(left, right)| {
                    all_simple(std::slice::from_ref(left), *input_left)
                        && all_simple(std::slice::from_ref(right), *input_right)
                }))
            .then_some(())?;
            deferred_height(*input_left, ir, exprs)?;
            deferred_height(*input_right, ir, exprs)?;
            Some(None)
        },
        _ => None,
    }
}

/// Whether an expression gives one value per row, cannot fail on any data and has no side
/// effects. This lists what is known to be safe, as Polars does not tell for every function.
fn is_simple(node: Node, schema: &Schema, exprs: &Arena<AExpr>) -> bool {
    let ctx = ToFieldContext::new(exprs, schema);
    let dtype = |node: Node| exprs.get(node).to_dtype(&ctx).ok();
    let mut stack = unitvec![node];
    while let Some(node) = stack.pop() {
        let ae = exprs.get(node);
        let is_simple = match ae {
            AExpr::Column(_) | AExpr::Ternary { .. } => true,
            AExpr::Literal(value) => value.is_scalar(),
            AExpr::BinaryExpr { left, op, right } => {
                let (Some(left), Some(right)) = (dtype(*left), dtype(*right)) else {
                    return false;
                };
                // Other combinations can turn out not to be supported.
                (left.is_primitive_numeric() && right.is_primitive_numeric())
                    || (!op.is_arithmetic() && left == right && !left.is_nested())
            },
            AExpr::Cast {
                expr,
                dtype: to,
                options: CastOptions::NonStrict,
            } => dtype(*expr).is_some_and(|from| {
                let is_plain = |dtype: &DataType| {
                    dtype.is_primitive_numeric() || dtype.is_bool() || dtype.is_string()
                };
                // Some casts are not supported, even if they are not strict.
                is_plain(&from) && is_plain(to) && !(from.is_string() && to.is_bool())
            }),
            AExpr::Function {
                input, function, ..
            } => {
                let inputs: Option<Vec<_>> = input.iter().map(|e| dtype(e.node())).collect();
                inputs.is_some_and(|inputs| is_simple_function(function, &inputs))
            },
            _ => false,
        };
        if !is_simple {
            return false;
        }
        ae.children_rev(&mut stack);
    }
    true
}

fn is_simple_function(function: &IRFunctionExpr, inputs: &[DataType]) -> bool {
    match function {
        IRFunctionExpr::Boolean(f) => {
            use IRBooleanFunction as F;
            match f {
                F::IsNull | F::IsNotNull => true,
                F::Not | F::AllHorizontal | F::AnyHorizontal => {
                    inputs.iter().all(|dtype| dtype.is_bool())
                },
                #[cfg(feature = "is_between")]
                F::IsBetween { .. } => {
                    inputs.iter().all(|dtype| dtype.is_primitive_numeric())
                        || (!inputs[0].is_nested()
                            && inputs.iter().all(|dtype| *dtype == inputs[0]))
                },
                _ => false,
            }
        },
        #[cfg(feature = "strings")]
        IRFunctionExpr::StringExpr(f) => {
            use IRStringFunction as F;
            let is_simple = matches!(
                f,
                F::Uppercase
                    | F::Lowercase
                    | F::LenBytes
                    | F::LenChars
                    | F::StartsWith
                    | F::EndsWith
            );
            is_simple && inputs.iter().all(|dtype| dtype.is_string())
        },
        #[cfg(all(
            feature = "temporal",
            feature = "dtype-datetime",
            feature = "dtype-date"
        ))]
        IRFunctionExpr::TemporalExpr(f) => {
            use IRTemporalFunction as F;
            match f {
                F::Year | F::Quarter | F::Month | F::Week | F::WeekDay | F::Day | F::OrdinalDay => {
                    matches!(inputs, [DataType::Date | DataType::Datetime(_, _)])
                },
                F::Hour | F::Minute | F::Second | F::Date => {
                    matches!(inputs, [DataType::Datetime(_, _)])
                },
                _ => false,
            }
        },
        _ => false,
    }
}

/// The result of a deferred plan that is used more than once.
///
/// Its columns are computed when an operation needs them, and kept from then on. Every run of
/// the plan gives the same rows in the same order, so that columns from several runs fit
/// together.
struct DerivedFrame {
    plan: DslPlan,
    schema: SchemaRef,
    contents: Mutex<DerivedColumns>,
}

struct DerivedColumns {
    height: Option<usize>,
    columns: PlHashMap<PlSmallStr, Column>,
}

const DERIVED: &str = "DERIVED DATAFRAME";

fn derived<'a>(
    options: &AnonymousScanOptions,
    function: &'a Arc<dyn AnonymousScan>,
) -> Option<&'a DerivedFrame> {
    // Not all implementations support `as_any`.
    (options.fmt_str == DERIVED).then(|| function.as_any().downcast_ref())?
}

impl DerivedFrame {
    fn select<'a>(&self, names: impl Iterator<Item = &'a PlSmallStr>) -> PolarsResult<DataFrame> {
        let run = |exprs: Vec<Expr>| {
            LazyFrame::from(self.plan.clone())
                .select(exprs)
                .with_optimizations(deferred_opt_flags(false))
                .collect()
        };
        let mut contents = self.contents.lock().unwrap();
        let names: Vec<&PlSmallStr> = names.collect();
        let missing = names
            .iter()
            .filter(|name| !contents.columns.contains_key(**name))
            .map(|name| col((*name).clone()))
            .collect::<Vec<_>>();
        if !missing.is_empty() {
            let df = run(missing)?;
            contents.height = Some(df.height());
            let columns = df.into_columns().into_iter();
            contents
                .columns
                .extend(columns.map(|c| (c.name().clone(), c)));
        }
        let height = match contents.height {
            Some(height) => height,
            None => {
                let height = run(vec![len().cast(DataType::UInt64)])?;
                let height = height.columns()[0].get(0)?.extract::<usize>().unwrap();
                *contents.height.insert(height)
            },
        };
        let columns = names.iter().map(|name| contents.columns[*name].clone());
        DataFrame::new(height, columns.collect())
    }
}

impl AnonymousScan for DerivedFrame {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn scan(&self, args: AnonymousScanArgs) -> PolarsResult<DataFrame> {
        let schema = args.output_schema.as_ref().unwrap_or(&self.schema);
        self.select(schema.iter_names())
    }

    fn allows_projection_pushdown(&self) -> bool {
        true
    }
}

/// The columns of a pinned file that are kept in memory.
///
/// Reading a column for every operation would be slow. Without deferral, every column is decoded
/// once. So columns are read from the file until that much was decoded, and kept from then on.
#[cfg(feature = "parquet")]
#[derive(Default)]
struct ColumnCache {
    bytes_read: u64,
    columns: PlHashMap<PlSmallStr, Column>,
}

/// Replaces the scans of deferred DataFrames whose columns are in memory, and loads those that
/// it pays to keep.
pub(super) fn use_stored_columns(plan: &mut IRPlan) -> PolarsResult<()> {
    let scans: Vec<Node> = plan
        .lp_arena
        .iter(plan.lp_top)
        .filter(|(_, ir)| matches!(ir, IR::Scan { .. }))
        .map(|(node, _)| node)
        .collect();
    for node in scans {
        // The same scan can be used twice, and is replaced by then.
        let IR::Scan {
            sources, scan_type, ..
        } = plan.lp_arena.get(node)
        else {
            continue;
        };
        match scan_type.as_ref() {
            FileScanIR::Anonymous { options, function } => {
                if derived(options, function).is_some() {
                    let function = function.clone();
                    use_derived_columns(node, &function, plan)?;
                }
            },
            #[cfg(feature = "parquet")]
            FileScanIR::Parquet { .. } => {
                if let Some(pin) = pin(sources).cloned() {
                    use_cached_columns(node, &pin, plan)?;
                }
            },
            _ => {},
        }
    }
    Ok(())
}

fn use_derived_columns(
    node: Node,
    function: &Arc<dyn AnonymousScan>,
    plan: &mut IRPlan,
) -> PolarsResult<()> {
    let derived: &DerivedFrame = function.as_any().downcast_ref().unwrap();
    let IR::Scan { output_schema, .. } = plan.lp_arena.get(node) else {
        unreachable!()
    };
    let output_schema = output_schema.as_ref().unwrap_or(&derived.schema);
    let df = derived.select(output_schema.iter_names())?;
    replace_scan(node, df, plan);
    Ok(())
}

/// Replaces a scan by a DataFrame, which has the columns of the scan and those of its predicate.
fn replace_scan(node: Node, df: DataFrame, plan: &mut IRPlan) {
    let IR::Scan {
        file_info,
        predicate,
        output_schema,
        unified_scan_args,
        ..
    } = plan.lp_arena.get(node)
    else {
        unreachable!()
    };
    let predicate = predicate.clone();
    let output_schema = output_schema.as_ref().unwrap_or(&file_info.schema).clone();
    let has_other_columns = df.width() > output_schema.len();

    let df = match unified_scan_args.pre_slice {
        Some(slice) => df.slice(slice),
        None => df,
    };
    let mut ir = IR::DataFrameScan {
        schema: df.schema().clone(),
        df: Arc::new(df),
        output_schema: None,
    };
    if let Some(predicate) = predicate {
        let input = plan.lp_arena.add(ir);
        ir = IR::Filter { input, predicate };
    }
    if has_other_columns {
        let input = plan.lp_arena.add(ir);
        ir = IR::SimpleProjection {
            input,
            columns: output_schema,
        };
    }
    plan.lp_arena.replace(node, ir);
}

#[cfg(feature = "parquet")]
fn use_cached_columns(node: Node, pin: &Pin, plan: &mut IRPlan) -> PolarsResult<()> {
    let IR::Scan {
        file_info,
        predicate,
        output_schema,
        scan_type,
        unified_scan_args,
        ..
    } = plan.lp_arena.get(node)
    else {
        unreachable!()
    };
    let FileScanIR::Parquet {
        metadata_per_source,
        ..
    } = scan_type.as_ref()
    else {
        unreachable!()
    };
    let Some(metadata) = metadata_per_source.first_metadata() else {
        return Ok(());
    };
    // The cache holds whole columns.
    if unified_scan_args.row_index.is_some() || unified_scan_args.field_selection.is_some() {
        return Ok(());
    }

    let output_schema = output_schema.as_ref().unwrap_or(&file_info.schema);
    let mut needed: PlIndexSet<PlSmallStr> = output_schema.iter_names_cloned().collect();
    if let Some(predicate) = predicate {
        needed.extend(aexpr_to_leaf_names_iter(predicate.node(), &plan.expr_arena).cloned());
    }
    if needed.is_empty() {
        return Ok(());
    }

    let mut cache = pin.cache.lock().unwrap();
    let cache = cache
        .get_or_insert_with(|| Box::new(ColumnCache::default()))
        .downcast_mut::<ColumnCache>()
        .unwrap();
    let missing: Vec<PlSmallStr> = needed
        .iter()
        .filter(|name| !cache.columns.contains_key(*name))
        .cloned()
        .collect();
    if !missing.is_empty() {
        let rows = match &unified_scan_args.pre_slice {
            Some(slice) => slice.resolve(metadata.num_rows),
            None => 0..metadata.num_rows,
        };
        let mut bytes_total = 0;
        let mut bytes_needed = 0;
        let mut first_row = 0;
        for row_group in &metadata.row_groups {
            let last_row = first_row + row_group.num_rows();
            let is_read = first_row < rows.end && rows.start < last_row;
            first_row = last_row;
            for column in row_group.parquet_columns() {
                let bytes = column.uncompressed_size()?.max(0) as u64;
                bytes_total += bytes;
                let name = column.descriptor().path_in_schema[0].as_str();
                bytes_needed += (is_read && needed.contains(name)) as u64 * bytes;
            }
        }
        if cache.bytes_read + bytes_needed <= bytes_total {
            cache.bytes_read += bytes_needed;
            return Ok(());
        }
        let df = read_columns(node, plan, missing)?;
        let columns = df.into_columns().into_iter();
        cache.columns.extend(columns.map(|c| (c.name().clone(), c)));
    }

    let columns = needed.iter().map(|name| cache.columns[name].clone());
    let df = DataFrame::new_infer_height(columns.collect())?;
    replace_scan(node, df, plan);
    Ok(())
}

/// Reads whole columns with the settings of a scan.
#[cfg(feature = "parquet")]
fn read_columns(scan: Node, plan: &IRPlan, names: Vec<PlSmallStr>) -> PolarsResult<DataFrame> {
    let mut ir = plan.lp_arena.get(scan).clone();
    let IR::Scan {
        file_info,
        predicate,
        predicate_file_skip_applied,
        output_schema,
        unified_scan_args,
        maintain_order,
        ..
    } = &mut ir
    else {
        unreachable!()
    };
    *predicate = None;
    *predicate_file_skip_applied = None;
    *maintain_order = true;
    *output_schema = Some(Arc::new(file_info.schema.try_project(&names)?));
    unified_scan_args.projection = Some(names.into());
    unified_scan_args.pre_slice = None;

    let mut ir_arena = Arena::with_capacity(2);
    let input = ir_arena.add(ir);
    let mut plan = IRPlan::new(input, ir_arena, Arena::new());
    plan.ensure_root_node_is_sink();
    run_in_memory_query(
        plan.lp_top,
        &mut plan.lp_arena,
        &mut plan.expr_arena,
        Engine::InMemory,
        None,
    )
    .map(|result| result.unwrap_single())
}
