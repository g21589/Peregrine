//! Plans that read deferred DataFrames.
//!
//! A deferred DataFrame stands for the result of a plan over pinned files (see
//! [`SourceFile`](polars_utils::source_file::SourceFile)) that has not been collected. This
//! module decides which operations can stay deferred, and keeps the columns in memory that are
//! read time and again: those of a file in a [`ColumnCache`], those of a result in a
//! [`DerivedFrame`].

use std::any::Any;
use std::cell::RefCell;
#[cfg(feature = "parquet")]
use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

#[cfg(feature = "parquet")]
use polars_arrow::array::{Array, BinaryViewArray, Utf8ViewArray};
use polars_arrow::bitmap::{Bitmap, MutableBitmap};
use polars_arrow::compute::concatenate::concatenate;
use polars_core::chunked_array::cast::CastOptions;
use polars_core::chunked_array::flags::StatisticsFlags;
use polars_core::chunked_array::ops::sort::is_arg_sort_stable;
use polars_core::frame::column::ScalarColumn;
use polars_core::prelude::*;
use polars_core::query_result::QueryResult;
use polars_core::runtime::RAYON;
use polars_core::series::IsSorted;
#[cfg(feature = "diff")]
use polars_core::series::ops::NullBehavior;
use polars_core::utils::accumulate_dataframes_vertical;
#[cfg(feature = "dynamic_group_by")]
use polars_defs::time::group_by::ClosedWindow;
#[cfg(feature = "dtype-struct")]
use polars_plan::constants::get_pl_structfields_name;
use polars_plan::dsl::{FileScanIR, ScanSources};
use polars_plan::plans::expr_ir::ExprIR;
use polars_plan::prelude::*;
use polars_plan::utils::{aexpr_to_leaf_names_iter, expr_to_leaf_column_names_iter, has_aexpr};
use polars_stream::adds_floats;
use polars_stream::compressed_table::{
    CompressedFrame, CompressedScan, CompressedTable, CompressedTableBuilder, PeakGuard, RowOrder,
    constant_value, release_unused_memory, select_rows,
};
use polars_utils::arena::{Arena, Node};
#[cfg(feature = "range")]
use polars_utils::format_pl_smallstr;
use polars_utils::regex_cache::compile_regex;
#[cfg(feature = "parquet")]
use polars_utils::slice_enum::Slice;
use polars_utils::source_file::{FileCache, SourceFile};
use polars_utils::unitvec;
use rayon::prelude::*;

use super::infallible::{fails_only_by_parameters, is_simple_evaluation, works_on_few_rows};
use crate::prelude::*;

/// The flags to run an operation on deferred DataFrames with. The operation has to raise the same
/// errors as on any other DataFrame (`EAGER`), but its plan is optimized as a lazy one.
///
/// Set `sees_input_order` if the order in which rows with equal keys are returned depends on the
/// order of the input, though the plan says that it does not matter.
pub(super) fn deferred_opt_flags(sees_input_order: bool) -> OptFlags {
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

/// Tells the optimizer that sorts keep rows with equal keys in their order, and that merged frames
/// have equal keys of the left one first, as in the in-memory engine.
pub(super) fn make_sorts_stable(top: Node, flags: OptFlags, ir: &mut Arena<IR>) {
    let checks_order = flags.contains(OptFlags::CHECK_ORDER_OBSERVE);
    let nodes: Vec<Node> = ir.iter(top).map(|(node, _)| node).collect();
    for node in nodes {
        match ir.get_mut(node) {
            IR::Sort { sort_options, .. } if checks_order => sort_options.maintain_order = true,
            #[cfg(feature = "merge_sorted")]
            IR::MergeSorted { maintain_order, .. } => *maintain_order = true,
            _ => {},
        }
    }
}

/// Leaves the order of the rows open where nothing depends on it, before all other optimizations. Then
/// the optimizer can reorder joins. Finds the order of the joins where it does matter, see
/// [`OrderOfLonger`]. Returns the top of the plan.
pub(super) fn find_join_orders(
    mut root: Node,
    flags: &mut OptFlags,
    is_deferred: bool,
    ir: &mut Arena<IR>,
    exprs: &mut Arena<AExpr>,
) -> PolarsResult<Node> {
    use polars_defs::join::MaintainOrderJoin as O;

    let has_join = |f: &dyn Fn(&JoinOptionsIR) -> bool, root: Node, ir: &Arena<IR>| {
        let mut nodes = ir.iter(root);
        nodes.any(|(_, node)| matches!(node, IR::Join { options, .. } if f(options)))
    };
    let is_open = |options: &JoinOptionsIR| options.order_of_longer.is_some();
    let has_open = has_join(&is_open, root, ir);
    if !has_open && !(is_deferred && has_join(&|_| true, root, ir)) {
        return Ok(root);
    }
    if flags.contains(OptFlags::CHECK_ORDER_OBSERVE) {
        root = drop_unobserved_orders(root, ir, exprs);
        if is_deferred {
            // The joins that had to return their rows in some order still do.
            *flags |= OptFlags::JOIN_ORDER;
        }
    }
    if !has_open {
        return Ok(root);
    }
    let nodes: Vec<Node> = ir.iter(root).map(|(node, _)| node).collect();
    for node in nodes {
        if let IR::Join { options, .. } = ir.get_mut(node)
            && is_open(options)
        {
            let options = Arc::make_mut(options);
            let order = options.order_of_longer.take().unwrap();
            // If the order of one input does not matter, it is not the one that decides.
            if options.args.maintain_order == O::LeftRight {
                options.args.maintain_order = order.find()?;
            }
        }
    }
    Ok(root)
}

/// Tells the streaming engine for which windows the in-memory engine sorts each partition with an
/// unstable sort: those that are ordered by several keys, or by one that it encodes.
pub(super) fn mark_unstable_windows(top: Node, ir: &mut Arena<IR>, exprs: &mut Arena<AExpr>) {
    let nodes: Vec<Node> = ir.iter(top).map(|(node, _)| node).collect();
    for node in nodes {
        let IR::Window {
            input,
            order_by: Some((names, _)),
            ..
        } = ir.get(node)
        else {
            continue;
        };
        let is_encoded = match names.as_slice() {
            [name] => match ir.get(*input).schema(ir).get(name) {
                #[cfg(feature = "dtype-struct")]
                Some(DataType::Struct(_)) => true,
                #[cfg(feature = "dtype-map")]
                Some(DataType::Map(_, _)) => true,
                Some(DataType::List(_)) => true,
                _ => false,
            },
            _ => true,
        };
        if !is_encoded {
            continue;
        }
        if let IR::Window {
            order_by: Some((_, options)),
            exprs: windows,
            ..
        } = ir.get_mut(node)
        {
            options.maintain_order = false;
            // The windows have to have the same options as their node.
            for window in windows {
                if let AExpr::Over {
                    order_by: Some((_, options)),
                    ..
                } = exprs.get_mut(window.node())
                {
                    options.maintain_order = false;
                }
            }
        }
    }
}

/// Returns groups and distinct values in the order in which the in-memory engine returns them, even
/// if the plan leaves the order open. That engine returns them in any order only if the values are
/// not sorted, except for boolean keys.
pub(super) fn keep_order(top: Node, ir: &mut Arena<IR>, exprs: &mut Arena<AExpr>) {
    let nodes: Vec<Node> = ir.iter(top).map(|(node, _)| node).collect();
    for node in nodes {
        match ir.get(node) {
            IR::GroupBy {
                input,
                keys,
                aggs,
                maintain_order: false,
                apply: None,
                options,
                ..
            } if !options.is_rolling()
                && !options.is_dynamic()
                && let [key] = keys.as_slice() =>
            {
                let schema = ir.get(node).schema(ir);
                let is_bool = (schema.get(key.output_name())).is_some_and(|dtype| dtype.is_bool());
                let is_sorted = may_be_computed_sorted(*input, key.node(), ir, exprs);
                if !is_sorted && !is_bool {
                    continue;
                }
                let has_nested = aggs
                    .iter()
                    .any(|e| (schema.get(e.output_name())).is_none_or(|dtype| dtype.is_nested()));
                let order = match exprs.get(key.node()) {
                    // Sorting large lists takes more memory than sorting the rows.
                    _ if has_nested && !is_bool => None,
                    // That engine uses the streaming engine for these, which returns two groups in
                    // the order of their first rows.
                    AExpr::Column(name)
                        if is_bool
                            && matches!(
                                sorted_flag(*input, name, ir, exprs),
                                None | Some(IsSorted::Not)
                            )
                            && can_pre_agg_exprs(aggs, exprs, &ir.get(*input).schema(ir)) =>
                    {
                        None
                    },
                    // It groups booleans by their value, whether they are sorted or not.
                    _ if is_bool => Some((false, false)),
                    AExpr::Column(name) => sort_of(*input, name, ir, exprs),
                    _ => None,
                };
                let Some((descending, nulls_last)) = order else {
                    if let IR::GroupBy { maintain_order, .. } = ir.get_mut(node) {
                        *maintain_order = true;
                    }
                    continue;
                };
                // Sort the groups. Then the optimizer can remove the sort of the rows.
                let name = key.output_name().clone();
                let by = AExprBuilder::col(name.clone(), exprs).expr_ir(name);
                let groups = ir.get(node).clone();
                let input = ir.add(groups);
                let sort_options = SortMultipleOptions::default()
                    .with_order_descending(descending)
                    .with_nulls_last(nulls_last);
                ir.replace(
                    node,
                    IR::Sort {
                        input,
                        by_column: vec![by],
                        slice: None,
                        sort_options,
                    },
                );
            },
            _ => {},
        }
    }
}

/// Returns groups in the order of the rows if the key is a sorted column of a DataFrame. The streaming
/// engine always does that, but does not know that a deferred DataFrame is sorted.
pub(super) fn keep_order_of_frames(top: Node, ir: &mut Arena<IR>, exprs: &Arena<AExpr>) {
    fn is_sorted(node: Node, name: &PlSmallStr, ir: &Arena<IR>, exprs: &Arena<AExpr>) -> bool {
        let (node, name, rows) = source_column(node, name, ir, exprs);
        derived_rows(node, ir)
            .and_then(|(derived, slice)| derived.sorted_flag(name, slice.or(rows)))
            .is_some_and(|flag| flag != IsSorted::Not)
    }

    let nodes: Vec<Node> = ir.iter(top).map(|(node, _)| node).collect();
    for node in nodes {
        if let IR::GroupBy { input, keys, .. } = ir.get(node)
            && let [key] = keys.as_slice()
            && is_elementwise_rec(key.node(), exprs)
            && aexpr_to_leaf_names_iter(key.node(), exprs)
                .any(|name| is_sorted(*input, name, ir, exprs))
            && let IR::GroupBy { maintain_order, .. } = ir.get_mut(node)
        {
            *maintain_order = true;
        }
    }
}

/// Tells the streaming engine which group-bys it has to aggregate as the in-memory engine does.
pub(super) fn mark_in_memory_groups(top: Node, ir: &mut Arena<IR>, exprs: &Arena<AExpr>) {
    let nodes: Vec<Node> = ir.iter(top).map(|(node, _)| node).collect();
    for node in nodes {
        let IR::GroupBy {
            input,
            keys,
            aggs,
            options,
            ..
        } = ir.get(node)
        else {
            continue;
        };
        if options.is_rolling() || options.is_dynamic() {
            continue;
        }
        let Some(in_memory) = in_memory_aggregation(*input, keys, aggs, ir, exprs) else {
            continue;
        };
        if let IR::GroupBy { options, .. } = ir.get_mut(node) {
            Arc::make_mut(options).in_memory = Some(in_memory);
        }
    }
}

fn is_top_k_by(ae: &AExpr) -> bool {
    match ae {
        #[cfg(feature = "top_k")]
        AExpr::Function { function, .. } => matches!(function, IRFunctionExpr::TopKBy { .. }),
        _ => false,
    }
}

/// Tells the streaming engine to pick the same ones of equal rows as the in-memory engine does.
#[cfg(feature = "top_k")]
pub(super) fn mark_in_memory_ties(top: Node, ir: &Arena<IR>, exprs: &mut Arena<AExpr>) {
    let mut found = Vec::new();
    for (_, node) in ir.iter(top) {
        let nodes = node.exprs().flat_map(|e| exprs.iter(e.node()));
        found.extend(
            nodes
                .filter(|(_, ae)| is_top_k_by(ae))
                .map(|(node, _)| node),
        );
    }
    for node in found {
        if let AExpr::Function {
            function: IRFunctionExpr::TopKBy { in_memory_ties, .. },
            ..
        } = exprs.get_mut(node)
        {
            *in_memory_ties = true;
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
    engine_for_eager(ldf).map(Some)
}

fn engine_for_eager(ldf: &LazyFrame) -> PolarsResult<(Engine, OptFlags)> {
    let plan = ldf.deferred_ir()?;
    let mut nodes = plan.lp_arena.iter(plan.lp_top);
    let can_stream = nodes.all(|(_, node)| can_stream(node, &plan));
    let picks_rows = |node: &IR| {
        node.exprs().any(|e| {
            has_aexpr(e.node(), &plan.expr_arena, |ae| {
                picked_by(ae).is_some() || is_top_k_by(ae)
            }) || !unordered_values(e.node(), &plan.expr_arena).is_empty()
        })
    };
    let sees_input_order = !can_stream
        || (plan.lp_arena.iter(plan.lp_top))
            .any(|(_, node)| !sorts_are_stable(node, &plan) || picks_rows(node));
    let engine = if can_stream {
        Engine::Streaming
    } else {
        Engine::InMemory
    };
    Ok((engine, deferred_opt_flags(sees_input_order)))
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
        IR::Distinct { input, .. } => return in_input(*input, name),
        IR::GroupBy {
            input,
            keys,
            maintain_order,
            options,
            apply: None,
            ..
        } if !options.is_rolling() && !options.is_dynamic() => {
            match keys.iter().find(|key| key.output_name() == name) {
                Some(_) if keys.len() > 1 && !maintain_order => return false,
                Some(key) => Some((*input, key)),
                None => return true,
            }
        },
        IR::HConcat { inputs, .. } => {
            return inputs
                .iter()
                .any(|input| ir.get(*input).schema(ir).contains(name) && in_input(*input, name));
        },
        IR::Union { inputs, .. } => {
            return inputs.iter().any(|input| {
                // Single rows count as sorted. This does not know if a part of unknown height has
                // more rows, but a single longer part is enough for a result without a flag.
                in_input(*input, name)
                    || deferred_height(*input, ir, exprs)
                        .is_none_or(|height| height.is_some_and(|height| height <= 1))
            });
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
        // These have one value per file.
        IR::Scan {
            hive_parts: Some(hive_parts),
            ..
        } if hive_parts.schema().contains(name) => return true,
        IR::Scan {
            sources, scan_type, ..
        } => {
            let (options, function) = match scan_type.as_ref() {
                FileScanIR::Anonymous { options, function } => (options, function),
                // Files are read without flags, but single rows count as sorted.
                _ => {
                    return chunks_of_files(sources, scan_type)
                        .is_none_or(|lengths| lengths.iter().all(|n| *n <= 1));
                },
            };
            let Some(derived) = derived(options, function) else {
                return true;
            };
            if derived.gathered.is_some() {
                return derived
                    .sorted
                    .get(name)
                    .is_some_and(|flag| match flag.get() {
                        Some(IsSorted::Ascending) => descending != Some(true),
                        Some(IsSorted::Descending) => descending != Some(false),
                        Some(IsSorted::Not) => false,
                        None => true,
                    });
            }
            if let Some(table) = &derived.contents.lock().unwrap().table
                && table.contains(name)
            {
                return table.may_be_flagged_as_sorted(name);
            }
            let Some(plan) = derived.optimized_plan() else {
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

/// Whether the result of an expression can carry the flag that it is sorted.
pub(super) fn may_be_computed_sorted(
    input: Node,
    expr: Node,
    ir: &Arena<IR>,
    exprs: &Arena<AExpr>,
) -> bool {
    if let AExpr::Column(name) = exprs.get(expr) {
        return sorted_flag(input, name, ir, exprs) != Some(IsSorted::Not);
    }
    let may_be_flagged =
        |name| may_be_flagged_as_sorted(input, name, None, ir, exprs, &mut Default::default());
    !is_elementwise_rec(expr, exprs) || aexpr_to_leaf_names_iter(expr, exprs).any(may_be_flagged)
}

/// The column of the input that a column of a node has all or some of the values of, in the same order
/// and with the same flag.
fn same_column<'a>(
    node: Node,
    name: &'a PlSmallStr,
    ir: &'a Arena<IR>,
    exprs: &'a Arena<AExpr>,
) -> Option<(Node, &'a PlSmallStr)> {
    let computed = |new: &'a [ExprIR]| new.iter().find(|e| e.output_name() == name);
    let source = |e: &ExprIR| match exprs.get(e.node()) {
        AExpr::Column(name) => Some(name),
        _ => None,
    };
    match ir.get(node) {
        IR::Filter { input, .. } | IR::SimpleProjection { input, .. } | IR::Slice { input, .. } => {
            Some((*input, name))
        },
        // All inputs have the same height.
        IR::HConcat {
            inputs, options, ..
        } if options.strict => {
            let has_column = |input: &&Node| ir.get(**input).schema(ir).contains(name);
            Some((*inputs.iter().find(has_column)?, name))
        },
        IR::Select { input, expr, .. } => Some((*input, source(computed(expr)?)?)),
        IR::HStack {
            input, exprs: new, ..
        } => match computed(new) {
            Some(new) => Some((*input, source(new)?)),
            None => Some((*input, name)),
        },
        // The groups are in the order of their first rows if there is one, and if the key is sorted.
        IR::GroupBy {
            input,
            keys,
            schema,
            maintain_order,
            options,
            apply: None,
            ..
        } if !options.is_rolling()
            && !options.is_dynamic()
            && (*maintain_order || (keys.len() == 1 && !schema.get(name)?.is_bool())) =>
        {
            Some((*input, source(computed(keys)?)?))
        },
        IR::Distinct { input, options } => {
            let is_ordered = options.maintain_order
                || (options.subset.as_deref() == Some(std::slice::from_ref(name))
                    && !ir.get(*input).schema(ir).get(name)?.is_bool());
            is_ordered.then_some((*input, name))
        },
        _ => None,
    }
}

/// The node that a column comes from, its name there, and a slice that all of its rows are in if there
/// is one. See [`same_column`].
fn source_column<'a>(
    mut node: Node,
    mut name: &'a PlSmallStr,
    ir: &'a Arena<IR>,
    exprs: &'a Arena<AExpr>,
) -> (Node, &'a PlSmallStr, Option<Slice>) {
    let mut rows = None;
    while let Some((input, source)) = same_column(node, name, ir, exprs) {
        rows = match ir.get(node) {
            IR::Slice { slice, .. } => Some(*slice),
            // These return a row for every row.
            IR::Select { .. }
            | IR::HStack { .. }
            | IR::SimpleProjection { .. }
            | IR::HConcat { .. } => rows,
            _ => None,
        };
        (node, name) = (input, source);
    }
    (node, name, rows)
}

/// The sort in the plan that a column is sorted by: whether it is descending, and whether nulls come
/// last.
fn sort_of(
    node: Node,
    name: &PlSmallStr,
    ir: &Arena<IR>,
    exprs: &Arena<AExpr>,
) -> Option<(bool, bool)> {
    let (node, name, _) = source_column(node, name, ir, exprs);
    match ir.get(node) {
        IR::Sort {
            by_column,
            sort_options,
            ..
        } if matches!(exprs.get(by_column[0].node()), AExpr::Column(by) if by == name) => {
            Some((sort_options.descending[0], sort_options.nulls_last[0]))
        },
        IR::Scan { scan_type, .. } => {
            let FileScanIR::Anonymous { options, function } = scan_type.as_ref() else {
                return None;
            };
            let derived = derived(options, function)?;
            if derived.gathered.is_some() {
                return None;
            }
            let plan = (!derived.is_table).then(|| derived.optimized_plan())??;
            sort_of(plan.lp_top, name, &plan.lp_arena, &plan.expr_arena)
        },
        _ => None,
    }
}

/// How the in-memory engine would flag a column, or `None` if that is not known.
fn sorted_flag(
    node: Node,
    name: &PlSmallStr,
    ir: &Arena<IR>,
    exprs: &Arena<AExpr>,
) -> Option<IsSorted> {
    let (node, name, rows) = source_column(node, name, ir, exprs);
    let known = match ir.get(node) {
        IR::Sort {
            input,
            by_column,
            sort_options,
            ..
        } if matches!(exprs.get(by_column[0].node()), AExpr::Column(by) if by == name) => {
            let schema = ir.get(*input).schema(ir);
            Some(match schema.get(name)? {
                dtype if dtype.is_categorical() || dtype.is_null() => IsSorted::Not,
                _ if sort_options.descending[0] => IsSorted::Descending,
                _ => IsSorted::Ascending,
            })
        },
        IR::DataFrameScan { df, .. } => df.column(name).ok().map(|c| c.is_sorted_flag()),
        IR::Scan { .. } => derived_rows(node, ir)
            .and_then(|(derived, slice)| derived.sorted_flag(name, slice.or(rows))),
        _ => None,
    };
    known.or_else(|| {
        let seen = &mut Default::default();
        (!may_be_flagged_as_sorted(node, name, None, ir, exprs, seen)).then_some(IsSorted::Not)
    })
}

/// Whether the in-memory engine has a column as a scalar, which it does for `lit(1)`, `len()` or
/// `max()`, and keeps through most operations. Returns `None` if it does so only if all values are
/// equal, and not null.
///
/// `max_by` and aggregations of groups pick the first row by such a column, and the last one by a
/// column of equal values with the same flag.
fn is_scalar_column(
    node: Node,
    name: &PlSmallStr,
    ir: &Arena<IR>,
    exprs: &Arena<AExpr>,
) -> Option<bool> {
    is_scalar_column_rec(node, name, ir, exprs, &Default::default())
}

/// Whether the columns of nodes are scalars, see [`is_scalar_column`]. In a chain of operations, an
/// earlier column can be used by many later ones.
type SeenScalars = RefCell<PlHashMap<(Node, PlSmallStr), Option<bool>>>;

fn is_scalar_column_rec(
    node: Node,
    name: &PlSmallStr,
    ir: &Arena<IR>,
    exprs: &Arena<AExpr>,
    seen: &SeenScalars,
) -> Option<bool> {
    /// Whether an expression gives a scalar, by whether the columns that it uses are scalars.
    fn is_scalar_expr(
        e: Node,
        exprs: &Arena<AExpr>,
        is_scalar_input: &dyn Fn(&PlSmallStr) -> Option<bool>,
    ) -> Option<bool> {
        use IRFunctionExpr as F;
        let all = |nodes: &[Node]| {
            let mut is_scalar = Some(true);
            for node in nodes {
                match is_scalar_expr(*node, exprs, is_scalar_input) {
                    Some(true) => {},
                    Some(false) => return Some(false),
                    None => is_scalar = None,
                }
            }
            is_scalar
        };
        match exprs.get(e) {
            AExpr::Column(name) => is_scalar_input(name),
            _ if is_scalar_ae(e, exprs) => Some(true),
            AExpr::Cast { expr, .. }
            | AExpr::Sort { expr, .. }
            | AExpr::SortBy { expr, .. }
            | AExpr::Filter { input: expr, .. }
            | AExpr::Slice { input: expr, .. } => all(&[*expr]),
            // Indices can be null.
            AExpr::Gather { expr, .. } => all(&[*expr]).filter(|is_scalar| !is_scalar),
            AExpr::BinaryExpr { left, right, .. } => all(&[*left, *right]),
            AExpr::Ternary {
                predicate,
                truthy,
                falsy,
            } => all(&[*predicate, *truthy, *falsy]),
            AExpr::Function {
                input,
                function: F::Reverse | F::DropNulls | F::SetSortedFlag(_),
                ..
            } => all(&[input[0].node()]),
            AExpr::Function {
                function: F::Boolean(_),
                ..
            } => Some(false),
            // Not all of these are known to.
            AExpr::Function { input, options, .. } if options.is_elementwise() => {
                let inputs: Vec<Node> = input.iter().map(|e| e.node()).collect();
                all(&inputs).filter(|is_scalar| !is_scalar)
            },
            _ => Some(false),
        }
    }

    let key = (node, name.clone());
    if let Some(is_scalar) = seen.borrow().get(&key) {
        return *is_scalar;
    }
    let in_input =
        |input: Node, name: &PlSmallStr| is_scalar_column_rec(input, name, ir, exprs, seen);
    let find = || match ir.get(node) {
        IR::Filter { input, .. }
        | IR::SimpleProjection { input, .. }
        | IR::Slice { input, .. }
        | IR::Sort { input, .. }
        | IR::Distinct { input, .. } => in_input(*input, name),
        IR::Select { input, expr, .. } => {
            let e = expr.iter().find(|e| e.output_name() == name)?;
            is_scalar_expr(e.node(), exprs, &|name| in_input(*input, name))
        },
        IR::HStack {
            input, exprs: new, ..
        } => match new.iter().find(|e| e.output_name() == name) {
            Some(e) => is_scalar_expr(e.node(), exprs, &|name| in_input(*input, name)),
            None => in_input(*input, name),
        },
        IR::HConcat { inputs, .. } => {
            let has_column = |input: &&Node| ir.get(**input).schema(ir).contains(name);
            in_input(*inputs.iter().find(has_column)?, name)
        },
        IR::Union { inputs, .. } => {
            let is_scalar = |input: &Node| in_input(*input, name) != Some(false);
            if inputs.iter().all(is_scalar) {
                None
            } else {
                Some(false)
            }
        },
        IR::Join {
            input_left,
            input_right,
            options,
            ..
        } => {
            let has_column = |input: Node, name| ir.get(input).schema(ir).contains(name);
            let is_scalar = if has_column(*input_left, name) {
                in_input(*input_left, name)
            } else if has_column(*input_right, name) {
                in_input(*input_right, name)
            } else {
                let name = name.strip_suffix(options.args.suffix().as_str())?;
                let name = PlSmallStr::from_str(name);
                has_column(*input_right, &name).then(|| in_input(*input_right, &name))?
            };
            // Rows without a match are null.
            is_scalar.filter(|is_scalar| !is_scalar)
        },
        IR::DataFrameScan { df, .. } => Some(matches!(df.column(name).ok()?, Column::Scalar(_))),
        IR::Scan { .. } => match derived_rows(node, ir) {
            Some((derived, _)) => derived.is_scalar_column(name),
            None => Some(false),
        },
        _ => Some(false),
    };
    let is_scalar = find();
    seen.borrow_mut().insert(key, is_scalar);
    is_scalar
}

/// As [`sorted_flag`], for aggregations of groups. These do not see the flag of a scalar.
fn sorted_flag_in_groups(
    node: Node,
    name: &PlSmallStr,
    ir: &Arena<IR>,
    exprs: &Arena<AExpr>,
) -> Option<IsSorted> {
    let flag = sorted_flag(node, name, ir, exprs)?;
    if flag == IsSorted::Not || is_scalar_column(node, name, ir, exprs)? {
        return Some(IsSorted::Not);
    }
    Some(flag)
}

/// The values that decide which row an expression picks, and whether it picks the largest one. If
/// several rows have that value, the order of the rows and the flag that the column is sorted
/// decide.
fn picked_by(ae: &AExpr) -> Option<(Node, bool)> {
    use IRFunctionExpr as F;
    let AExpr::Function {
        input, function, ..
    } = ae
    else {
        return None;
    };
    match function {
        F::MinBy { .. } => Some((input[1].node(), false)),
        F::MaxBy { .. } => Some((input[1].node(), true)),
        F::ArgMin => Some((input[0].node(), false)),
        F::ArgMax => Some((input[0].node(), true)),
        _ => None,
    }
}

/// Whether the in-memory engine picks other rows than the streaming engine if several have the same
/// value, because it knows that the values are sorted. Returns `None` if it is not known whether it
/// does. `flag` is the flag of a column.
fn is_flagged(
    values: Node,
    exprs: &Arena<AExpr>,
    flag: impl Fn(&PlSmallStr) -> Option<IsSorted>,
) -> Option<bool> {
    let flag = |name| Some(flag(name)? != IsSorted::Not);
    match exprs.get(values) {
        AExpr::Column(name) => flag(name),
        // Encoded rows are not flagged.
        AExpr::Function {
            function: IRFunctionExpr::RowEncode { .. },
            ..
        } => Some(false),
        // Other expressions can set or keep the flag.
        _ => {
            for name in aexpr_to_leaf_names_iter(values, exprs) {
                flag(name)?;
            }
            Some(true)
        },
    }
}

/// Whether the engines have different algorithms for this estimate. Those for `approx_quantile` are
/// the same, and give another result every time.
fn is_estimate(ae: &AExpr) -> bool {
    match ae {
        #[cfg(feature = "approx_unique")]
        AExpr::Function {
            function: IRFunctionExpr::ApproxNUnique,
            ..
        } => true,
        _ => false,
    }
}

/// Whether the streaming engine computes this from other intermediate results, which are too large
/// for the dtype in other cases.
fn overflows_otherwise(ae: &AExpr, schema: &Schema, exprs: &Arena<AExpr>) -> bool {
    match ae {
        #[cfg(feature = "log")]
        AExpr::Function {
            input,
            function: IRFunctionExpr::Entropy {
                normalize: true, ..
            },
            ..
        } => (input[0].dtype(schema, exprs)).map_or(true, |dtype| {
            dtype.is_float() && *dtype != DataType::Float64
        }),
        _ => false,
    }
}

/// Whether the engines can give different results for a group, apart from rounding errors.
fn aggregates_groups_otherwise(ae: &AExpr, schema: &Schema, exprs: &Arena<AExpr>) -> bool {
    match ae {
        // Groups of nulls.
        #[cfg(feature = "bitwise")]
        AExpr::Function {
            input,
            function:
                IRFunctionExpr::Bitwise(
                    IRBitwiseFunction::And | IRBitwiseFunction::Or | IRBitwiseFunction::Xor,
                ),
            ..
        } => (input[0].dtype(schema, exprs)).map_or(true, |dtype| dtype.is_bool()),
        // Infinite and constant values.
        #[cfg(feature = "cov")]
        AExpr::Function {
            function: IRFunctionExpr::Correlation { .. },
            ..
        } => true,
        _ => is_estimate(ae) || overflows_otherwise(ae, schema, exprs),
    }
}

/// Tells the streaming engine how the in-memory engine aggregates the groups. Returns `None` if that
/// depends on something that is not known.
fn in_memory_aggregation(
    input: Node,
    keys: &[ExprIR],
    aggs: &[ExprIR],
    ir: &Arena<IR>,
    exprs: &Arena<AExpr>,
) -> Option<InMemoryAggregation> {
    let schema = ir.get(input).schema(ir);
    let (mut is_required, mut picks_rows) = (false, false);
    for node in (aggs.iter()).flat_map(|agg| unordered_values(agg.node(), exprs)) {
        // Their order depends on the order of the rows and on the flags.
        (is_required, picks_rows) = (true, true);
        for name in aexpr_to_leaf_names_iter(node, exprs) {
            sorted_flag(input, name, ir, exprs)?;
        }
    }
    for (_, ae) in aggs.iter().flat_map(|agg| exprs.iter(agg.node())) {
        is_required |= aggregates_groups_otherwise(ae, &schema, exprs);
        let Some((by, is_max)) = picked_by(ae) else {
            continue;
        };
        picks_rows = true;
        is_required |= is_flagged(by, exprs, |name| {
            sorted_flag_in_groups(input, name, ir, exprs)
        })?;
        // The rows of sorted groups are next to each other, and then other code looks for the
        // largest value.
        let ctx = ToFieldContext::new(exprs, &schema);
        let dtype = exprs.get(by).to_dtype(&ctx).ok()?.to_physical();
        if let ([key], true) = (
            keys,
            is_max && !dtype.is_primitive_numeric() && !dtype.is_bool(),
        ) {
            for name in aexpr_to_leaf_names_iter(key.node(), exprs) {
                let is_sorted = sorted_flag(input, name, ir, exprs)? != IsSorted::Not;
                if is_sorted && !matches!(exprs.get(key.node()), AExpr::Column(_)) {
                    return None;
                }
                is_required |= is_sorted;
            }
        }
    }
    // For other aggregations the flags do not matter, and the optimizer removes the sorts that they
    // come from.
    let flagged: &[&[ExprIR]] = if picks_rows { &[keys, aggs] } else { &[] };
    let names: PlHashSet<&PlSmallStr> = (flagged.iter().copied().flatten())
        .flat_map(|e| aexpr_to_leaf_names_iter(e.node(), exprs))
        .collect();
    let is_key = |name| {
        let mut keys = keys.iter();
        keys.any(|key| aexpr_to_leaf_names_iter(key.node(), exprs).any(|key| key == name))
    };
    let flag = |name| {
        if is_key(name) {
            sorted_flag(input, name, ir, exprs)
        } else {
            sorted_flag_in_groups(input, name, ir, exprs)
        }
    };
    let sorted = names
        .into_iter()
        .filter_map(|name| match flag(name)? {
            IsSorted::Ascending => Some((name.clone(), false)),
            IsSorted::Descending => Some((name.clone(), true)),
            IsSorted::Not => None,
        })
        .collect();
    Some(InMemoryAggregation {
        is_required,
        max_rows: max_height(input, ir, exprs),
        sorted,
    })
}

/// The largest number of rows that a plan can have, if it is known.
fn max_height(node: Node, ir: &Arena<IR>, exprs: &Arena<AExpr>) -> Option<usize> {
    if let Some(Some(height)) = deferred_height(node, ir, exprs) {
        return Some(height);
    }
    match ir.get(node) {
        IR::Filter { input, .. }
        | IR::Slice { input, .. }
        | IR::HStack { input, .. }
        | IR::SimpleProjection { input, .. }
        | IR::Sort { input, .. }
        | IR::Distinct { input, .. } => max_height(*input, ir, exprs),
        IR::GroupBy { input, options, .. } if !options.is_dynamic() => {
            max_height(*input, ir, exprs)
        },
        IR::Union { inputs, .. } => inputs.iter().map(|i| max_height(*i, ir, exprs)).sum(),
        IR::Scan {
            sources, scan_type, ..
        } => match scan_type.as_ref() {
            FileScanIR::Anonymous { options, function } => {
                let derived = derived(options, function)?;
                let plan = (!derived.is_table).then(|| derived.optimized_plan())??;
                max_height(plan.lp_top, &plan.lp_arena, &plan.expr_arena)
            },
            _ if sources.is_pinned() => Some(chunks_of_files(sources, scan_type)?.iter().sum()),
            _ => None,
        },
        _ => None,
    }
}

/// Whether the engines give the same result for the aggregations in the expressions of a node that
/// is not a group-by, apart from rounding errors.
fn aggregates_the_same(node: &IR, ir: &Arena<IR>, exprs: &Arena<AExpr>) -> bool {
    let Some(input) = node.inputs().next() else {
        return true;
    };
    let schema = ir.get(input).schema(ir);
    let nodes = || node.exprs().flat_map(|e| exprs.iter(e.node()));
    let has_groups = nodes().any(|(_, ae)| matches!(ae, AExpr::Over { .. }));
    // The in-memory engine returns distinct values in a certain order if they are numbers or sorted.
    let is_in_any_order = |node: Node| match exprs.get(node) {
        AExpr::Function {
            input: values,
            function: IRFunctionExpr::Unique(_),
            ..
        } => (values[0].dtype(&schema, exprs))
            .is_ok_and(|dtype| dtype.is_string() || dtype.is_binary() || dtype.is_nested()),
        #[cfg(feature = "dtype-struct")]
        AExpr::Function {
            input: values,
            function: IRFunctionExpr::ValueCounts { .. },
            ..
        } => !may_be_computed_sorted(input, values[0].node(), ir, exprs),
        _ => true,
    };
    let mut exprs_ = node.exprs();
    if !exprs_.all(|e| {
        unordered_values(e.node(), exprs)
            .into_iter()
            .all(is_in_any_order)
    }) {
        return false;
    }
    nodes().all(|(_, ae)| {
        !is_estimate(ae)
            && !picks_ties_otherwise(ae, &schema, has_groups, exprs)
            && !slices_sorted_values(ae, input, ir, exprs)
            && !overflows_otherwise(ae, &schema, exprs)
            && !(has_groups && aggregates_groups_otherwise(ae, &schema, exprs))
            && picked_by(ae).is_none_or(|(by, _)| {
                is_flagged(by, exprs, |name| sorted_flag(input, name, ir, exprs)) == Some(false)
            })
    })
}

/// Whether an expression returns the largest values of a column that is or may be flagged as sorted.
/// The in-memory engine takes a slice of such a column.
fn slices_sorted_values(ae: &AExpr, input: Node, ir: &Arena<IR>, exprs: &Arena<AExpr>) -> bool {
    match ae {
        #[cfg(feature = "top_k")]
        AExpr::Function {
            input: values,
            function: IRFunctionExpr::TopK { .. },
            ..
        } => match exprs.get(values[0].node()) {
            AExpr::Column(name) => sorted_flag(input, name, ir, exprs) != Some(IsSorted::Not),
            _ => false,
        },
        _ => false,
    }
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
                .map(|by| {
                    let dtype = by.dtype(&schema, &plan.expr_arena).ok()?;
                    // The dtype of literals is unknown until they are evaluated.
                    dtype.clone().materialize_unknown(true).ok()
                })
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

pub(super) fn is_pinned_file(plan: &DslPlan) -> bool {
    matches!(plan, DslPlan::Scan { sources, .. } if sources.is_pinned())
}

fn derived_frame(plan: &DslPlan) -> Option<(&Arc<dyn AnonymousScan>, &DerivedFrame)> {
    let DslPlan::Scan { scan_type, .. } = plan else {
        return None;
    };
    let FileScanDsl::Anonymous {
        options, function, ..
    } = scan_type.as_ref()
    else {
        return None;
    };
    Some((function, derived(options, function)?))
}

fn is_derived_frame(plan: &DslPlan) -> bool {
    derived_frame(plan).is_some()
}

/// The most plans that a deferred concatenation has.
const MAX_CONCATENATED: usize = 4096;

/// Longer plans are run, so that they do not grow without bounds when a DataFrame is changed in a
/// loop.
const MAX_DEFERRED_NODES: usize = 32;

/// Joins that keep the order of the rows hold one side in memory, and those of a plan do so at the
/// same time. If there are more joins with large sides, see [`large_joins`], the result of the first
/// ones is stored, see [`LazyFrame::with_stored_joins`]. Plans that keep more large tables in memory
/// are run.
const MAX_LARGE_JOINS: usize = 2;

/// How often a plan that takes long runs for some of its columns before it runs for all others, if
/// these are more or less than a quarter of all columns.
const MAX_RUNS_FOR_MOST_COLUMNS: usize = 2;
const MAX_RUNS_FOR_ANY_COLUMNS: usize = 8;

/// Columns that are computed from whole columns are computed in groups that take up to this many
/// bytes.
const MAX_COMPUTED_TOGETHER: usize = 64 << 20;

/// The rows that are gathered are divided into up to this many parts, each of which takes a bit for
/// every row of the input.
const MAX_GATHER_PARTS: usize = 16;

/// The parts of the rows that are gathered have at least this many rows, unless there is only one.
const MIN_GATHER_ROWS: usize = 512 * 1024;

/// A program that goes through the parts of a DataFrame gets the rows of the next parts together: at
/// first this many rows, and more each time up to this many rows and bytes, without variable-size
/// data.
const MIN_WINDOW_ROWS: usize = 64 * 1024;
const MAX_WINDOW_ROWS: usize = 1024 * 1024;
const MAX_WINDOW_BYTES: usize = 32 << 20;

/// How often a program can read parts all over the place before their columns are computed as a
/// whole, see [`LazyFrame::in_parts`].
const MAX_JUMPS: usize = 32;

/// Plans that compute more are not run again for every operation on their result.
const MAX_CHEAP_OPERATIONS: usize = 8;

/// What is known about the result of a plan without collecting it.
pub struct Deferral {
    pub height: Option<usize>,
    /// Whether the plan can run later: it cannot fail, has no side effects and keeps the rows
    /// in order.
    pub can_defer: bool,
    /// Set if the result has the rows of the file. Lists the columns that are neither in the
    /// file nor in memory.
    pub computed_columns: Option<Vec<PlSmallStr>>,
}

#[cfg(feature = "parquet")]
impl LazyFrame {
    /// Opens the local files that this scan reads. Returns the scan of the open files, which keep
    /// their contents, and their total size.
    ///
    /// Returns `None` if the result would not be the same, or if the files have less than
    /// `min_bytes` bytes.
    pub fn pin_files(
        &self,
        min_bytes: u64,
        cache_columns: bool,
    ) -> PolarsResult<Option<(LazyFrame, u64)>> {
        let DslPlan::Scan {
            sources: ScanSources::Paths(paths),
            unified_scan_args,
            scan_type,
            ..
        } = &self.logical_plan
        else {
            return Ok(None);
        };
        if paths.iter().any(|path| path.has_scheme()) {
            return Ok(None);
        }
        let plan = self.deferred_ir()?;
        let IR::Scan {
            sources: ScanSources::Paths(paths),
            hive_parts,
            ..
        } = plan.lp_arena.get(plan.lp_top)
        else {
            return Ok(None);
        };
        // Open files have no paths, so this passes the columns in their names.
        let mut args = unified_scan_args.clone();
        args.hive_partitions = hive_parts
            .as_ref()
            .map(|parts| HivePartitions(Arc::new(parts.df().clone())));
        args.hive_options.enabled = Some(false);
        args.hive_options.schema = None;

        let mut bytes = 0;
        for path in paths.iter() {
            let metadata = std::fs::metadata(path.as_std_path())?;
            if !metadata.is_file() {
                return Ok(None);
            }
            bytes += metadata.len();
        }
        if bytes < min_bytes {
            return Ok(None);
        }
        let paths: Vec<_> = paths.iter().map(|path| path.as_std_path()).collect();
        let scan = LazyFrame::from(DslPlan::Scan {
            sources: ScanSources::Files(SourceFile::open_pinned(&paths)?.into()),
            unified_scan_args: args,
            scan_type: scan_type.clone(),
            cached_ir: Default::default(),
        });

        let plan = scan.deferred_ir()?;
        let IR::Scan {
            sources, scan_type, ..
        } = plan.lp_arena.get(plan.lp_top)
        else {
            return Ok(None);
        };
        let can_defer = match scan_type.as_ref() {
            // Reading files with other columns can fail.
            #[cfg(feature = "parquet")]
            FileScanIR::Parquet {
                metadata_per_source,
                ..
            } => metadata_per_source.have_same_schema()?,
            #[cfg(feature = "ipc")]
            FileScanIR::Ipc {
                options,
                metadata: Some(metadata),
            } => match deferrable_record_batches(sources, options, metadata)? {
                Some(lengths) => {
                    let cache = sources.file_cache().unwrap();
                    ColumnCache::lock(cache).record_batches = Some(lengths);
                    true
                },
                None => false,
            },
            _ => false,
        };
        if can_defer && !cache_columns {
            // Keep the policy on this scan, including after its Config context ends.
            ColumnCache::lock(sources.file_cache().unwrap()).disabled = true;
        }
        Ok(can_defer.then_some((scan, bytes)))
    }
}

impl LazyFrame {
    /// Returns `None` if this plan does not read a deferred DataFrame. Fails if an eager
    /// operation with this plan fails before it runs.
    pub fn deferral(&self) -> PolarsResult<Option<Deferral>> {
        if !self.has_source(|plan| is_pinned_file(plan) || is_derived_frame(plan)) {
            return Ok(None);
        }
        let plan = self.deferred_ir()?;
        let (ir, exprs) = (&plan.lp_arena, &plan.expr_arena);
        let n_nodes = plan_length(plan.lp_top, ir);
        if n_nodes > 2 * MAX_DEFERRED_NODES {
            // Also bounds the recursion below.
            return Ok(Some(Deferral {
                height: None,
                can_defer: false,
                computed_columns: None,
            }));
        }
        let height = deferred_height(plan.lp_top, ir, exprs);
        let columns = stored_columns(plan.lp_top, ir, exprs);
        #[cfg(feature = "merge_sorted")]
        let is_checked = !matches!(ir.get(plan.lp_top), IR::MergeSorted { .. });
        #[cfg(not(feature = "merge_sorted"))]
        let is_checked = true;
        Ok(Some(Deferral {
            height: height.flatten(),
            can_defer: height.is_some()
                && is_checked
                && n_nodes <= MAX_DEFERRED_NODES
                && large_joins(plan.lp_top, true, ir, exprs) <= MAX_LARGE_JOINS
                && has_valid_parameters(plan.lp_top, ir, exprs),
            computed_columns: columns.map(|columns| {
                let computed = columns.into_iter().filter(|c| c.1.is_none());
                computed.map(|c| c.0).collect()
            }),
        }))
    }

    /// Computes the given columns of a plan, see [`Deferral`], and replaces them by their contents.
    pub fn store_computed_columns(self, names: Vec<PlSmallStr>) -> PolarsResult<LazyFrame> {
        let mut height = known_height(&self.deferred_ir()?);
        let mut computed = Vec::new();
        if let Some(mut input) = self.projection_input() {
            if height.is_none() {
                height = Some(input.clone().count_rows()?);
            }
            if height == Some(0) {
                // Without rows, the streaming engine returns the types of the plan, which can
                // differ from those that the in-memory engine computes.
                let schema = input.collect_schema()?;
                let columns: Vec<_> = names.into_iter().map(column).collect();
                let empty = DataFrame::empty_with_schema(&schema).lazy();
                let empty = self.with_projection_input(empty).select(columns);
                // As Python does for an operation on a DataFrame in memory.
                let flags = OptFlags::schema_only() | OptFlags::EAGER | OptFlags::SIMPLIFY_EXPR;
                computed.push(Collected::Plain(empty.with_optimizations(flags).collect()?));
                return self.with_computed_columns(computed);
            }
        }
        let (given, names) = self.given_columns(names, height)?;
        if !given.is_empty() {
            // Nothing has to be read for these.
            let rows = DataFrame::new_infer_height(given)?.lazy();
            computed.push(rows.collect_compressed(None)?);
        }
        for names in self.columns_to_compute_together(names)? {
            let columns: Vec<_> = names.into_iter().map(column).collect();
            let rows = self.clone().select(columns).collect_compressed(None)?;
            // Series can have any length.
            polars_ensure!(
                height.is_none_or(|height| height == rows.height()),
                ShapeMismatch: "computed columns do not have the height of the DataFrame",
            );
            computed.push(rows);
        }
        self.with_computed_columns(computed)
    }

    /// Splits the names of computed columns into those that are a given Series with this height,
    /// for which it returns the values, and the others.
    fn given_columns(
        &self,
        mut names: Vec<PlSmallStr>,
        height: Option<usize>,
    ) -> PolarsResult<(Vec<Column>, Vec<PlSmallStr>)> {
        let plan = self.deferred_ir()?;
        let mut given = Vec::new();
        if let IR::Select { expr: new, .. } | IR::HStack { exprs: new, .. } =
            plan.lp_arena.get(plan.lp_top)
        {
            names.retain(|name| {
                let expr = new.iter().find(|e| e.output_name() == name);
                match expr.map(|e| plan.expr_arena.get(e.node())) {
                    Some(AExpr::Literal(LiteralValue::Series(s))) if Some(s.len()) == height => {
                        given.push(Series::clone(s).with_name(name.clone()).into_column());
                        false
                    },
                    _ => true,
                }
            });
        }
        Ok((given, names))
    }

    /// The input if the last operation computes columns.
    fn projection_input(&self) -> Option<LazyFrame> {
        match last_node(&self.logical_plan) {
            DslPlan::HStack { input, .. } | DslPlan::Select { input, .. } => {
                Some(input.as_ref().clone().into())
            },
            _ => None,
        }
    }

    /// Replaces the input of the operation that computes columns.
    fn with_projection_input(&self, new: LazyFrame) -> LazyFrame {
        let mut plan = last_node(&self.logical_plan).clone();
        if let DslPlan::HStack { input, .. } | DslPlan::Select { input, .. } = &mut plan {
            *input = Arc::new(new.logical_plan);
        }
        plan.into()
    }

    fn count_rows(self) -> PolarsResult<usize> {
        let ldf = self.select([len().cast(DataType::UInt64)]);
        let height = ldf
            .with_optimizations(deferred_opt_flags(false))
            .collect()?;
        Ok(height.columns()[0].get(0)?.extract::<usize>().unwrap())
    }

    /// Expressions that need whole columns can keep rows and results in memory until all of them
    /// have run, so large ones run one after another.
    fn columns_to_compute_together(
        &self,
        names: Vec<PlSmallStr>,
    ) -> PolarsResult<Vec<Vec<PlSmallStr>>> {
        let plan = self.deferred_ir()?;
        let (ir, exprs) = (&plan.lp_arena, &plan.expr_arena);
        let new = match ir.get(plan.lp_top) {
            IR::Select { expr, .. } => expr.as_slice(),
            IR::HStack { exprs, .. } => exprs.as_slice(),
            _ => &[],
        };
        // An unknown height is most likely large.
        let max_columns = known_height(&plan).map_or(1, max_columns_together);

        // User functions can depend on each other, and values without an order have to match.
        let runs_with_others = |e: &ExprIR| {
            is_elementwise_rec(e.node(), exprs)
                || has_aexpr(e.node(), exprs, |ae| {
                    matches!(
                        ae,
                        AExpr::AnonymousFunction { .. } | AExpr::AnonymousAgg { .. }
                    ) || has_unordered_values(ae)
                })
        };
        let mut groups = vec![Vec::new()];
        let mut n_last = 0;
        for name in names {
            let expr = new.iter().find(|e| *e.output_name() == name);
            if expr.is_none_or(runs_with_others) {
                groups[0].push(name);
            } else if groups.len() > 1 && n_last < max_columns {
                groups.last_mut().unwrap().push(name);
                n_last += 1;
            } else {
                groups.push(vec![name]);
                n_last = 1;
            }
        }
        groups.retain(|names| !names.is_empty());
        Ok(groups)
    }

    /// Runs a plan that reduces columns to single values, in several passes over the rows. Returns
    /// `None` if one pass is as good.
    ///
    /// Values such as a median or the number of unique values need all of a column, unlike a sum
    /// or a mean. In one pass, all of these columns would be in memory together.
    pub(super) fn collect_in_passes(&self, engine: Engine) -> PolarsResult<Option<DataFrame>> {
        let Some(input) = self.projection_input() else {
            return Ok(None);
        };
        if !matches!(self.logical_plan, DslPlan::Select { .. })
            || !self.opt_state.contains(OptFlags::PROJECTION_PUSHDOWN)
            || !self.has_source(|plan| is_pinned_file(plan) || is_derived_frame(plan))
        {
            return Ok(None);
        }
        let Ok(plan) = self.deferred_ir() else {
            // A single pass raises the error, which shows the plan.
            return Ok(None);
        };
        let IR::Select { expr, .. } = plan.lp_arena.get(plan.lp_top) else {
            return Ok(None);
        };
        let passes = passes_over_rows(expr, &plan.expr_arena);
        if passes.len() <= 1
            || !expr.iter().all(|e| e.is_scalar(&plan.expr_arena))
            || !(plan.lp_arena.iter(plan.lp_top)).all(|(_, node)| can_stream(node, &plan))
        {
            return Ok(None);
        }
        // Reading rows that take long to compute more than once would be slow.
        let Some(height) = input.height_if_cheap()? else {
            return Ok(None);
        };

        let max_columns = max_columns_together(height);
        let mut columns = PlHashMap::with_capacity(expr.len());
        let mut together = Vec::new();
        let mut n_together = 0;
        let mut passes = passes.into_iter().peekable();
        while let Some((names, n_columns)) = passes.next() {
            together.extend(names.into_iter().map(column));
            n_together += n_columns;
            if let Some((_, n_next)) = passes.peek()
                && n_together + n_next <= max_columns
            {
                continue;
            }
            if passes.peek().is_none() && columns.is_empty() {
                // All columns together are small.
                return Ok(None);
            }
            let pass = self.clone().select(std::mem::take(&mut together));
            let df = pass.collect_with_engine(engine)?.unwrap_single();
            columns.extend(df.into_columns().into_iter().map(|c| (c.name().clone(), c)));
            n_together = 0;
            release_unused_memory();
        }
        let columns = expr
            .iter()
            .map(|e| columns.remove(e.output_name()).unwrap())
            .collect();
        DataFrame::new(1, columns).map(Some)
    }

    /// If this plan computes columns, returns one that computes them from the columns in memory that
    /// they depend on. If it fails, then with the error of the same operation on a DataFrame in
    /// memory, which can tell something about all rows.
    pub fn with_input_in_memory(&self) -> PolarsResult<Option<LazyFrame>> {
        let Some(mut input) = self.projection_input() else {
            return Ok(None);
        };
        let schema = input.collect_schema()?;
        let plan = self.deferred_ir()?;
        let needed: PlIndexSet<PlSmallStr> = (plan.lp_arena.get(plan.lp_top).exprs())
            .flat_map(|e| aexpr_to_leaf_names_iter(e.node(), &plan.expr_arena).cloned())
            .collect();
        let mut operation = last_node(&self.logical_plan).clone();
        if let DslPlan::Select { expr, .. } | DslPlan::HStack { exprs: expr, .. } = &mut operation {
            // See `with_stored_input`.
            *expr = expand_columns(std::mem::take(expr), &schema)?;
        }
        if needed.is_empty() || !needed.iter().all(|name| schema.contains(name)) {
            return Ok(None);
        }
        let mut input = input.select(needed.into_iter().map(column).collect::<Vec<_>>());
        input.set_flags_for_engine()?;
        let mut df = input.collect()?;
        // Functions of single values run on all chunks at once, and the first error is returned.
        df.rechunk_mut();
        Ok(Some(
            LazyFrame::from(operation).with_projection_input(df.lazy()),
        ))
    }

    /// If this plan adds columns to the rows of another one, returns a plan that adds them to the
    /// stored result of that one. Then the other columns need not be computed at once. Returns
    /// `None` for all other plans.
    pub fn with_stored_input(&self) -> PolarsResult<Option<LazyFrame>> {
        if let Some(plan) = self.with_derived_left_join(None)? {
            return Ok(Some(plan));
        }
        #[cfg(feature = "asof_join")]
        if let Some(plan) = self.with_stored_left_side()? {
            return Ok(Some(plan));
        }
        let Some(mut input) = self.projection_input() else {
            return Ok(None);
        };
        let Some(deferral) = input.deferral()? else {
            return Ok(None);
        };
        let plan = self.deferred_ir()?;
        let keeps_rows = match plan.lp_arena.get(plan.lp_top) {
            IR::HStack { .. } => true,
            IR::Select { expr, .. } => {
                (expr.iter()).all(|e| is_length_preserving_ae(e.node(), &plan.expr_arena))
            },
            _ => false,
        };
        if !keeps_rows || !deferral.can_defer || deferral.computed_columns.is_some() {
            return Ok(None);
        }
        let schema = input.collect_schema()?;
        let mut needed: PlIndexSet<PlSmallStr> = (plan.lp_arena.get(plan.lp_top).exprs())
            .flat_map(|e| aexpr_to_leaf_names_iter(e.node(), &plan.expr_arena).cloned())
            .collect();
        let mut operation = last_node(&self.logical_plan).clone();
        if let DslPlan::Select { expr, .. } = &mut operation {
            // `nth(1)` or `all()` would stand for others of the columns that are needed. An
            // expression can also name columns that the engine does not read.
            *expr = expand_columns(std::mem::take(expr), &schema)?;
            needed.extend(expr.iter().flat_map(expr_to_leaf_column_names_iter));
        }
        needed.retain(|name| schema.contains(name));
        let n_needed = needed.len();
        if matches!(operation, DslPlan::Select { .. }) && n_needed > 0 {
            input = input.select(needed.iter().cloned().map(column).collect::<Vec<_>>());
        }
        let is_cheap = input.height_if_cheap()?.is_some();
        let schema = input.collect_schema()?;
        let input = if is_cheap {
            input.into_derived(deferral.height)?
        } else if 2 * n_needed < schema.len() {
            // Computes all that is needed in one run, and the number of rows too.
            let needed = schema.iter().filter(|(name, _)| needed.contains(*name));
            let needed = needed.map(|(name, dtype)| (name.clone(), dtype.clone()));
            let contents = DerivedColumns {
                height: deferral.height,
                ..Default::default()
            };
            let derived = DerivedFrame::new(input.logical_plan, schema.clone(), contents);
            derived.select(&needed.collect())?;
            scan_derived(Arc::new(derived), schema)?
        } else {
            // Computing its columns one after another would take long.
            input.collect_compressed(None)?.into_lazy()?
        };
        Ok(Some(
            LazyFrame::from(operation).with_projection_input(input),
        ))
    }

    /// If the last operation uses aggregates of whole columns, as in `col("x") > col("x").mean()`,
    /// computes these and returns the operation with their values. Returns `None` for all other
    /// plans.
    ///
    /// What remains can often be computed row by row. Otherwise, the engine would hold all rows
    /// until it has the aggregates.
    pub fn with_computed_scalars(&self) -> PolarsResult<Option<LazyFrame>> {
        let Some(mut operation) = self.last_operation()? else {
            return Ok(None);
        };
        let mut scalars = Vec::new();
        for e in &operation.exprs {
            // An aggregate on its own is returned as it is.
            let is_whole = |node: &Node| *node == e.node();
            let first = scalars.len();
            find_scalars(e.node(), &operation.schema, &operation.arena, &mut scalars);
            if scalars.last().is_some_and(is_whole)
                || is_made_of_scalars(e.node(), &scalars[first..], &operation.arena)
            {
                scalars.truncate(first);
            }
        }
        if scalars.is_empty() {
            return Ok(None);
        }
        let values = (scalars.iter().enumerate())
            .map(|(i, node)| Some(to_valid_expr(*node, &operation.arena)?.alias(i.to_string())));
        let Some(values) = values.collect::<Option<Vec<_>>>() else {
            return Ok(None);
        };
        let values = (operation.input.clone())
            .select(values)
            .collect_compressed(Some(usize::MAX))?;
        let Collected::Plain(values) = values else {
            unreachable!()
        };
        for (node, value) in scalars.into_iter().zip(values.columns()) {
            let value = Scalar::new(value.dtype().clone(), value.get(0)?.into_static());
            let value = AExpr::Literal(LiteralValue::Scalar(value));
            operation.arena.replace(node, value);
        }
        Ok(self.with_operation(operation))
    }

    /// If the last operation uses functions such as `is_duplicated()`, computes them and returns
    /// the operation with their values. Returns `None` for all other plans.
    ///
    /// The engine would hold all values, see [`LazyFrame::distinct_rows`].
    pub fn with_distinct_rows(&self) -> PolarsResult<Option<LazyFrame>> {
        let Some(mut operation) = self.last_operation()? else {
            return Ok(None);
        };
        let mut functions = Vec::new();
        for e in &operation.exprs {
            find_distinct(
                e.node(),
                &operation.schema,
                &operation.arena,
                &mut functions,
            );
        }
        if functions.is_empty() {
            return Ok(None);
        }

        let mut input = operation.input;
        let Some(deferral) = input.deferral()? else {
            return Ok(None);
        };
        if !deferral.can_defer {
            return Ok(None);
        }
        let height = match deferral.height {
            Some(height) => height,
            None => input.clone().count_rows()?,
        };
        if deferral.computed_columns.is_none_or(|c| !c.is_empty()) {
            input = input.into_derived(Some(height))?;
        }
        let mut masks = Vec::new();
        let mut names = Vec::new();
        for function in functions {
            let keys = (function.keys.iter().enumerate())
                .map(|(i, key)| Some(to_valid_expr(*key, &operation.arena)?.alias(i.to_string())));
            let Some(keys) = keys.collect::<Option<Vec<_>>>() else {
                return Ok(None);
            };
            let keys = input.clone().select(keys);
            let key_names = (0..function.keys.len()).map(|i| i.to_string().into());
            let Some(rows) = keys.distinct_rows(key_names.collect(), function.keep, height)? else {
                return Ok(None);
            };
            let mask = match rows.mask {
                Some(mask) => mask.bool()?.clone(),
                None => BooleanChunked::full(PlSmallStr::EMPTY, true, height),
            };
            let mask = if function.is_negated { !&mask } else { mask };
            let name = super::distinct_rows::unique_column_name();
            masks.push(lit(mask.into_series()).alias(name.clone()));
            names.push(name.clone());
            operation.arena.replace(function.node, AExpr::Column(name));
        }
        operation.input = input.with_columns(masks).store_computed_columns(names)?;
        let Some(mut new) = self.with_operation(operation) else {
            return Ok(None);
        };
        if !matches!(self.logical_plan, DslPlan::Select { .. }) {
            let schema = self.clone().collect_schema()?;
            new = new.select(schema.iter_names_cloned().map(column).collect::<Vec<_>>());
        }
        Ok(Some(new))
    }

    /// If the last operation is a filter that compares rows with others, as in
    /// `col("x") == col("x").max().over("y")`, or that takes much longer than to read the rows, finds
    /// the rows to keep and returns a filter that reads these. Returns `None` for all other plans.
    ///
    /// The engine would hold all columns until it knows which rows to keep, or search the same text
    /// for each operation on the result.
    pub fn with_computed_predicate(&self) -> PolarsResult<Option<LazyFrame>> {
        if !matches!(self.logical_plan, DslPlan::Filter { .. }) {
            return Ok(None);
        }
        let Some(operation) = self.last_operation()? else {
            return Ok(None);
        };
        let [predicate] = operation.exprs.as_slice() else {
            return Ok(None);
        };
        let is_slow = is_elementwise_rec(predicate.node(), &operation.arena);
        if !is_length_preserving_ae(predicate.node(), &operation.arena)
            || (is_slow && !has_aexpr(predicate.node(), &operation.arena, is_slow_function))
        {
            return Ok(None);
        }
        let Some(predicate) = to_valid_expr(predicate.node(), &operation.arena) else {
            return Ok(None);
        };

        let mut input = operation.input;
        let Some(Deferral {
            height,
            can_defer: true,
            computed_columns,
        }) = input.deferral()?
        else {
            return Ok(None);
        };
        let columns: Vec<_> = input.collect_schema()?.iter_names_cloned().collect();
        if computed_columns.is_none_or(|c| !c.is_empty()) {
            if is_slow {
                // It can leave out rows before the predicate runs.
                return Ok(None);
            }
            input = input.into_derived(height)?;
        }
        let predicate = if is_slow {
            let plan = self.clone().with_optimizations(deferred_opt_flags(false));
            let can_stream = matches!(engine_for(&plan)?, Some((Engine::Streaming, _)));
            let Some(height) =
                height.filter(|n| can_stream && *n > 0 && 64 * n >= min_compressed_bytes())
            else {
                return Ok(None);
            };
            lit(input.clone().rows_to_keep(predicate, height)?)
        } else {
            predicate
        };
        let name = super::distinct_rows::unique_column_name();
        let input = (input.with_column(predicate.alias(name.clone())))
            .store_computed_columns(vec![name.clone()])?;
        let rows = input.filter(column(name));
        Ok(Some(rows.select(
            columns.into_iter().map(column).collect::<Vec<_>>(),
        )))
    }

    /// Returns whether a filter keeps each of the `height` rows of this plan.
    fn rows_to_keep(self, predicate: Expr, height: usize) -> PolarsResult<Series> {
        // Unlike for the values of the predicate, the engine can skip parts of a file.
        let index = super::distinct_rows::unique_column_name();
        let bits = Arc::new(Mutex::new(vec![0_u8; height.div_ceil(8)]));
        let set_bits = {
            let bits = bits.clone();
            PlanCallback::new(move |rows: DataFrame| {
                let mut bits = bits.lock().unwrap();
                for rows in rows.columns()[0].idx()?.downcast_iter() {
                    for row in rows.values_iter() {
                        bits[*row as usize / 8] |= 1 << (*row % 8);
                    }
                }
                Ok(false)
            })
        };
        (self.with_row_index(index.clone(), None))
            .filter(predicate)
            .select([column(index.clone())])
            .with_optimizations(deferred_opt_flags(false))
            .sink_batches(set_bits, false, None)?
            .collect_with_engine(Engine::Streaming)?;
        let bits = std::mem::take(&mut *bits.lock().unwrap());
        let bits = Bitmap::try_new(bits, height)?;
        Ok(BooleanChunked::from_bitmap(index, bits).into_series())
    }

    /// If the last operation is a join, leaves open which order its rows have, see
    /// [`OrderOfLonger`]. The heights of the inputs are given if they are known.
    pub fn in_order_of_longer_input(mut self, heights: [Option<usize>; 2]) -> LazyFrame {
        let DslPlan::Join {
            input_left,
            input_right,
            options,
            ..
        } = &mut self.logical_plan
        else {
            return self;
        };
        if let [Some(left), Some(right)] = heights {
            if left < right {
                Arc::make_mut(options).args.maintain_order =
                    polars_defs::join::MaintainOrderJoin::RightLeft;
            }
            return self;
        }
        let inputs = [&*input_left, &*input_right].map(|input| LazyFrame::from((**input).clone()));
        let order = OrderOfLonger::new(move || {
            let [left, right] = &inputs;
            let height_of = |ldf: &LazyFrame, height: Option<usize>| match height {
                Some(height) => PolarsResult::Ok(Some(height)),
                None => Ok(known_height(&ldf.deferred_ir()?)),
            };
            let has_rows = |ldf: &LazyFrame, n: usize| {
                let first = ldf.clone().limit(n as IdxSize);
                PolarsResult::Ok(first.count_rows()? == n)
            };
            let left_height = height_of(left, heights[0])?;
            let right_height = height_of(right, heights[1])?;
            Ok(match (left_height, right_height) {
                (Some(left), Some(right)) => left < right,
                (None, Some(right)) => !has_rows(left, right)?,
                (left_height, None) => {
                    let left = match left_height {
                        Some(height) => height,
                        None => left.clone().count_rows()?,
                    };
                    has_rows(right, left + 1)?
                },
            })
        });
        Arc::make_mut(options).order_of_longer = Some(order);
        self
    }

    /// Stores the result of some joins if this plan has too many that hold large tables, see
    /// [`large_joins`]. Returns `None` if that is not so.
    pub(super) fn with_stored_joins(&self) -> PolarsResult<Option<LazyFrame>> {
        let plans = self.logical_plan.into_iter();
        let n_joins = plans.filter(|plan| matches!(plan, DslPlan::Join { .. }));
        if n_joins.count() <= MAX_LARGE_JOINS
            || !self.has_source(|plan| is_pinned_file(plan) || is_derived_frame(plan))
            || !self.has_many_large_joins()?
        {
            return Ok(None);
        }
        let mut plan = self.logical_plan.clone();
        store_first_joins(&mut plan)?;
        let mut new: LazyFrame = plan.into();
        new.opt_state = self.opt_state;
        Ok(Some(new))
    }

    /// Whether more than [`MAX_LARGE_JOINS`] joins hold a large table.
    fn has_many_large_joins(&self) -> PolarsResult<bool> {
        let IRPlan {
            mut lp_arena,
            mut expr_arena,
            lp_top,
        } = self.deferred_ir()?;
        let mut top = lp_top;
        if self.opt_state.contains(OptFlags::CHECK_ORDER_OBSERVE) {
            top = drop_unobserved_orders(top, &mut lp_arena, &mut expr_arena);
        }
        Ok(large_joins(top, false, &lp_arena, &expr_arena) > MAX_LARGE_JOINS)
    }

    /// The last operation if it evaluates expressions on all rows.
    pub(super) fn last_operation(&self) -> PolarsResult<Option<Operation>> {
        use DslPlan::{Filter, HStack, Select};

        let (Filter { input, .. } | HStack { input, .. } | Select { input, .. }) =
            &self.logical_plan
        else {
            return Ok(None);
        };
        // Predicates that are pushed down can be split.
        let flags = deferred_opt_flags(false).difference(OptFlags::PREDICATE_PUSHDOWN);
        let plan = self.clone().with_optimizations(flags).to_alp()?;
        let operation = plan.lp_arena.get(plan.lp_top);
        let Some(input_node) = operation.inputs().next() else {
            return Ok(None);
        };
        Ok(Some(Operation {
            input: input.as_ref().clone().into(),
            schema: (plan.lp_arena.get(input_node).schema(&plan.lp_arena)).into_owned(),
            exprs: operation.exprs().cloned().collect(),
            arena: plan.expr_arena,
            input_node,
            ir_arena: plan.lp_arena,
        }))
    }

    /// Replaces the input and the expressions of the last operation. Returns `None` if an
    /// expression only has a form for the engine.
    pub(super) fn with_operation(&self, new: Operation) -> Option<LazyFrame> {
        let exprs = new.exprs.iter().map(|e| {
            let expr = to_valid_expr(e.node(), &new.arena)?;
            Some(expr.alias(e.output_name().clone()))
        });
        let mut exprs = exprs.collect::<Option<Vec<_>>>()?;
        let mut plan = self.logical_plan.clone();
        let input = match &mut plan {
            DslPlan::Filter { input, predicate } => {
                *predicate = exprs.pop().unwrap();
                input
            },
            DslPlan::HStack {
                input, exprs: old, ..
            }
            | DslPlan::Select {
                input, expr: old, ..
            } => {
                *old = exprs;
                input
            },
            _ => unreachable!(),
        };
        *input = Arc::new(new.input.logical_plan);
        Some(plan.into())
    }

    /// Replaces the computed columns of a plan, see [`Deferral`], by their contents.
    fn with_computed_columns(self, computed: Vec<Collected>) -> PolarsResult<LazyFrame> {
        let plan = self.deferred_ir()?;
        let columns = stored_columns(plan.lp_top, &plan.lp_arena, &plan.expr_arena)
            .ok_or_else(|| polars_err!(InvalidOperation: "the plan does not keep its rows"))?;

        // The columns of the file, or those of the derived DataFrame that are not stored yet.
        let mut from_source = Vec::new();
        let mut source = None;
        let mut in_memory = Vec::new();
        let mut table: Option<CompressedTable> = None;
        let mut add_to_table = |column: CompressedTable| match &mut table {
            Some(table) => table.extend(column),
            None => table = Some(column),
        };
        for (name, stored) in &columns {
            match stored {
                Some(Stored::InFile(files, file_name)) => {
                    from_source.push(column(file_name.clone()).alias(name.clone()));
                    // A join reads other files too.
                    let cache = files.file_cache();
                    let mut plans = self.logical_plan.into_iter();
                    let scan = plans.find(|p| {
                        matches!(p, DslPlan::Scan { sources, .. } if cache.is_some_and(|cache| {
                            (sources.file_cache()).is_some_and(|other| Arc::ptr_eq(cache, other))
                        }))
                    });
                    polars_ensure!(
                        scan.is_some(), InvalidOperation: "the plan does not read these files",
                    );
                    source = scan.cloned();
                },
                Some(Stored::InDerived(scan, derived_name)) => {
                    let derived: &DerivedFrame = scan.as_any().downcast_ref().unwrap();
                    let contents = derived.contents.lock().unwrap();
                    if let Some(table) = &contents.table
                        && table.contains(derived_name)
                    {
                        add_to_table(table.select_as(derived_name, name.clone()));
                    } else if let Some(column) = contents.columns.get(derived_name) {
                        in_memory.push(column.clone().with_name(name.clone()));
                    } else {
                        from_source.push(column(derived_name.clone()).alias(name.clone()));
                        let scan = scan_derived(scan.clone(), derived.schema.clone())?;
                        source = Some(scan.logical_plan);
                    }
                },
                Some(Stored::InMemory(column)) => {
                    in_memory.push(column.clone().with_name(name.clone()))
                },
                None => match computed.iter().find(|rows| rows.contains(name)) {
                    Some(Collected::Plain(df)) => in_memory.push(df.column(name)?.clone()),
                    Some(Collected::Compressed(table)) => {
                        add_to_table(table.select_as(name, name.clone()))
                    },
                    None => polars_bail!(ColumnNotFound: "{name}"),
                },
            }
        }

        let mut inputs = Vec::new();
        if let Some(source) = source {
            inputs.push(LazyFrame::from(source).select(from_source).logical_plan);
        }
        if let Some(table) = table {
            inputs.push(scan_table(table)?.logical_plan);
        }
        if !in_memory.is_empty() {
            let df = DataFrame::new_infer_height(in_memory)?;
            inputs.push(df.lazy().logical_plan);
        }
        if inputs.len() == 1 {
            // All columns are in order.
            return Ok(inputs.pop().unwrap().into());
        }
        let all = DslPlan::HConcat {
            inputs,
            options: HConcatOptions {
                strict: true,
                ..Default::default()
            },
        };
        let names = columns.into_iter().map(|(name, _)| column(name));
        Ok(LazyFrame::from(all).select(names.collect::<Vec<_>>()))
    }

    /// The most rows that a DataFrame which this plan reads has, if running this plan takes hardly
    /// longer than reading that DataFrame: it only filters rows and computes simple columns.
    pub fn height_if_cheap(&self) -> PolarsResult<Option<usize>> {
        let plan = self.deferred_ir()?;
        let (ir, exprs) = (&plan.lp_arena, &plan.expr_arena);
        let mut max_height = 0;
        let mut n_computed = 0;
        for (node, input) in ir.iter(plan.lp_top) {
            match input {
                IR::Scan { .. } | IR::DataFrameScan { .. } => {
                    let Some(Some(height)) = deferred_height(node, ir, exprs) else {
                        return Ok(None);
                    };
                    max_height = max_height.max(height);
                },
                IR::SimpleProjection { .. } | IR::HConcat { .. } => {},
                IR::Slice {
                    slice: Slice::Positive { .. } | Slice::PositiveUnbounded { .. },
                    ..
                } => {},
                IR::Select { expr, .. } if gathers_columns(expr, exprs) => {},
                IR::Select { .. } | IR::HStack { .. } | IR::Filter { .. } => {
                    let schema = ir.get(ir.get(node).inputs().next().unwrap()).schema(ir);
                    for e in input.exprs() {
                        let Some(n) = cheap_operations(e.node(), &schema, exprs) else {
                            return Ok(None);
                        };
                        n_computed += n;
                    }
                },
                _ => return Ok(None),
            }
        }
        Ok((n_computed <= MAX_CHEAP_OPERATIONS).then_some(max_height))
    }

    /// Returns a plan that reads the result of this one, see [`DerivedFrame`].
    ///
    /// If a left join keeps each row of its left side once, only computes the other columns.
    pub fn into_derived(mut self, height: Option<usize>) -> PolarsResult<LazyFrame> {
        let schema = self.collect_schema()?;
        let mut contents = DerivedColumns {
            height,
            ..Default::default()
        };
        if let Some((mut left, left_height)) = self.left_side_to_keep()?
            && height.is_none_or(|height| height == left_height)
        {
            let n_left = left.collect_schema()?.len();
            let new = schema.iter_names_cloned().skip(n_left).map(column);
            let new = self.clone().select(new.collect::<Vec<_>>());
            let new = new.collect_compressed(None)?;
            if new.height() == left_height {
                // Every row of the left side is there at least once.
                let all = DslPlan::HConcat {
                    inputs: vec![left.logical_plan, new.into_lazy()?.logical_plan],
                    options: HConcatOptions {
                        strict: true,
                        ..Default::default()
                    },
                };
                return Ok(all.into());
            }
            contents.insert(new)?;
        } else if let Some(plan) = self.with_derived_left_join(height)? {
            let computed = plan.deferral()?.and_then(|d| d.computed_columns);
            let computed_width = |computed: &Vec<PlSmallStr>| -> f64 {
                let dtypes = computed.iter().filter_map(|name| schema.get(name));
                dtypes.map(width).sum()
            };
            let total_width: f64 = schema.iter_values().map(width).sum();
            match computed {
                Some(computed) if computed.is_empty() => return Ok(plan),
                Some(computed) if computed_width(&computed) <= total_width / 2.0 => {
                    return plan.store_computed_columns(computed);
                },
                _ => self = plan,
            }
        }
        let derived = DerivedFrame::new(self.logical_plan, schema.clone(), contents);
        scan_derived(Arc::new(derived), schema)
    }

    /// If this is an asof join, returns the join with the stored result of its left side. The join
    /// keeps the rows of that side, so then only the other columns have to be computed. Returns
    /// `None` for other plans, and if the left side is stored already.
    #[cfg(feature = "asof_join")]
    fn with_stored_left_side(&self) -> PolarsResult<Option<LazyFrame>> {
        let mut new = last_node(&self.logical_plan).clone();
        let DslPlan::Join { input_left, .. } = &mut new else {
            return Ok(None);
        };
        let plan = self.deferred_ir()?;
        let IR::Join { options, .. } = plan.lp_arena.get(plan.lp_top) else {
            return Ok(None);
        };
        if !matches!(options.options, JoinTypeOptionsIR::AsOf { .. }) {
            return Ok(None);
        }
        let left: LazyFrame = input_left.as_ref().clone().into();
        let Some(Deferral {
            can_defer: true,
            computed_columns: None,
            ..
        }) = left.deferral()?
        else {
            return Ok(None);
        };
        *input_left = Arc::new(left.collect_compressed(None)?.into_lazy()?.logical_plan);
        Ok(Some(new.into()))
    }

    /// Replaces a left join by a plan that reads its result, see [`Self::into_derived`], if all that
    /// follows it computes or selects columns, as in `update()`.
    fn with_derived_left_join(&self, height: Option<usize>) -> PolarsResult<Option<LazyFrame>> {
        let Some(input) = self.projection_input() else {
            return Ok(None);
        };
        let plan = self.deferred_ir()?;
        let operation = plan.lp_arena.get(plan.lp_top);
        let keeps_rows = match operation {
            IR::HStack { .. } | IR::SimpleProjection { .. } => true,
            IR::Select { expr, .. } => {
                (expr.iter()).all(|e| is_length_preserving_ae(e.node(), &plan.expr_arena))
            },
            _ => false,
        };
        if !keeps_rows {
            return Ok(None);
        }
        let input = if let Some((mut left, _)) = input.left_side_to_keep()? {
            // This would compute all columns from the right side.
            let left_schema = left.collect_schema()?;
            let schema = input.clone().collect_schema()?;
            let new = || schema.iter().skip(left_schema.len());
            let is_needed = |name: &PlSmallStr| match operation {
                IR::SimpleProjection { columns, .. } => columns.contains(name),
                IR::Select { expr, .. } => (expr.iter())
                    .flat_map(|e| aexpr_to_leaf_names_iter(e.node(), &plan.expr_arena))
                    .any(|needed| needed == name),
                _ => true,
            };
            let needed = new().filter(|(name, _)| is_needed(name));
            let needed_width: f64 = needed.map(|(_, dtype)| width(dtype)).sum();
            let new_width: f64 = new().map(|(_, dtype)| width(dtype)).sum();
            if needed_width < new_width / 2.0 {
                return Ok(None);
            }
            input.into_derived(height)?
        } else {
            match input.with_derived_left_join(height)? {
                Some(input) => input,
                None => return Ok(None),
            }
        };
        Ok(Some(self.with_projection_input(input)))
    }

    /// If this is a left join in the order of its left side, returns a plan that reads that side,
    /// and its height. Returns `None` if the join adds no columns, or if these are more than half
    /// of the result.
    fn left_side_to_keep(&self) -> PolarsResult<Option<(LazyFrame, usize)>> {
        use polars_defs::join::{JoinType, MaintainOrderJoin};

        let DslPlan::Join { input_left, .. } = last_node(&self.logical_plan) else {
            return Ok(None);
        };
        let plan = self.deferred_ir()?;
        let IR::Join {
            schema, options, ..
        } = plan.lp_arena.get(plan.lp_top)
        else {
            return Ok(None);
        };
        let args = &options.args;
        let keeps_order = matches!(
            args.maintain_order,
            MaintainOrderJoin::Left | MaintainOrderJoin::LeftRight
        );
        if args.how != JoinType::Left || !keeps_order {
            return Ok(None);
        }

        let mut left: LazyFrame = input_left.as_ref().clone().into();
        let Some(Deferral {
            height: Some(height),
            can_defer: true,
            computed_columns: Some(computed),
        }) = left.deferral()?
        else {
            return Ok(None);
        };
        let left_schema = left.collect_schema()?;
        let left_width: f64 = left_schema.iter_values().map(width).sum();
        let new_width: f64 = (schema.iter_values().skip(left_schema.len()))
            .map(width)
            .sum();
        if schema.len() == left_schema.len()
            || new_width > left_width
            || !schema.iter().zip(left_schema.iter()).all(|(a, b)| a == b)
        {
            return Ok(None);
        }
        if !computed.is_empty() {
            left = left.into_derived(Some(height))?;
        }
        Ok(Some((left, height)))
    }

    /// Divides a column of the result of this plan into the same chunks as in Polars, if these are
    /// known. Then sums of floats add up in the same order.
    pub fn match_chunks(&self, s: Series) -> PolarsResult<Series> {
        match self.chunks()?.get(s.name()) {
            Some(lengths) => with_chunk_lengths(s, lengths),
            None => Ok(s),
        }
    }

    /// See [`LazyFrame::match_chunks`], for the whole result.
    pub fn match_all_chunks(&self, df: DataFrame) -> PolarsResult<DataFrame> {
        match_all_chunks(df, &self.chunks()?)
    }

    pub(super) fn chunks(&self) -> PolarsResult<PlHashMap<PlSmallStr, Arc<[usize]>>> {
        let plan = self.deferred_ir()?;
        Ok(chunks(plan.lp_top, &plan.lp_arena, &plan.expr_arena))
    }

    /// Divides the rows of this plan, which has this height, into blocks of at most `max_rows`.
    ///
    /// Reading some rows of a row group can take as long as reading all of them, so each block has
    /// whole ones if these are not larger.
    pub fn block_lengths(&self, height: usize, max_rows: usize) -> PolarsResult<Vec<usize>> {
        let chunks = self.chunks()?;
        let row_groups = chunks.values().next().filter(|lengths| {
            lengths.iter().sum::<usize>() == height && lengths.iter().all(|n| *n <= max_rows)
        });
        let Some(row_groups) = row_groups else {
            let starts = (0..height).step_by(max_rows);
            return Ok(starts.map(|start| max_rows.min(height - start)).collect());
        };
        let mut blocks: Vec<usize> = Vec::new();
        for n_rows in row_groups.iter().copied().filter(|n| *n > 0) {
            match blocks.last_mut() {
                Some(last) if *last + n_rows <= max_rows => *last += n_rows,
                _ => blocks.push(n_rows),
            }
        }
        Ok(blocks)
    }

    /// The flags that the columns of the result have in the in-memory engine that tell whether they
    /// are sorted, or `None` if one is not known.
    pub fn sorted_flags(&mut self) -> PolarsResult<Option<Vec<IsSorted>>> {
        let schema = self.collect_schema()?;
        let plan = self.deferred_ir()?;
        let flag = |name| sorted_flag(plan.lp_top, name, &plan.lp_arena, &plan.expr_arena);
        Ok(schema.iter_names().map(flag).collect())
    }

    /// Whether this eager operation makes new rows from a DataFrame in memory that takes at least
    /// `min_bytes` bytes, or a long range. Its result can be about as large.
    ///
    /// Other operations share the columns that they do not change with their input.
    pub fn copies_large_frame(&self, min_bytes: usize) -> bool {
        use DslPlan::*;

        let is_large = |input: &DslPlan| match input {
            DataFrameScan { df, .. } => df.estimated_size(false) >= min_bytes,
            _ => false,
        };
        match &self.logical_plan {
            Select { input, expr, .. } => {
                is_without_columns(input) && expr.iter().any(is_long_range)
            },
            Filter { input, .. }
            | Sort { input, .. }
            | GroupBy { input, .. }
            | Distinct { input, .. } => is_large(input),
            Join {
                input_left,
                input_right,
                options,
                ..
            } => {
                if is_large(input_left) || is_large(input_right) {
                    return true;
                }
                // Every pair of rows.
                match (&**input_left, &**input_right) {
                    (DataFrameScan { df: left, .. }, DataFrameScan { df: right, .. })
                        if matches!(options.args.how, JoinType::Cross) =>
                    {
                        let left_size = left.estimated_size(false) as f64;
                        let right_size = right.estimated_size(false) as f64;
                        left_size * right.height() as f64 + right_size * left.height() as f64
                            >= min_bytes as f64
                    },
                    _ => false,
                }
            },
            _ => false,
        }
    }

    /// The size of all files and buffers that this plan reads, or `None` if it is not known, as
    /// for files that are not local.
    pub fn source_size(&self) -> PolarsResult<Option<u64>> {
        let plan = self.deferred_ir()?;
        let mut size = 0;
        for (_, node) in plan.lp_arena.iter(plan.lp_top) {
            let IR::Scan { sources, .. } = node else {
                continue;
            };
            match sources {
                ScanSources::Paths(paths) => {
                    for path in paths.iter() {
                        if path.has_scheme() {
                            return Ok(None);
                        }
                        size += std::fs::metadata(path.as_std_path())?.len();
                    }
                },
                ScanSources::Buffers(buffers) => {
                    size += buffers
                        .iter()
                        .map(|buffer| buffer.len() as u64)
                        .sum::<u64>()
                },
                ScanSources::Files(_) => return Ok(None),
            }
        }
        Ok(Some(size))
    }

    /// Runs this plan, which reads files or is an eager operation. The result is compressed while
    /// it arrives if it takes `min_bytes` bytes or more, or by default as many as other results
    /// that are kept compressed.
    pub fn collect_compressed(mut self, min_bytes: Option<usize>) -> PolarsResult<Collected> {
        if let Some(df) = self.collect_in_passes(Engine::Streaming)? {
            return Ok(Collected::Plain(df));
        }
        let schema = self.collect_schema()?;
        let can_stream = self.set_flags_for_engine()?;
        let min_bytes = min_bytes.unwrap_or_else(min_compressed_bytes);
        let makes_range = matches!(
            &self.logical_plan,
            DslPlan::Select { input, .. } if is_without_columns(input)
        );
        let mut result = collect_stored(self, &schema, can_stream, min_bytes)?;
        if makes_range && let Collected::Plain(df) = &mut result {
            df.rechunk_mut_par();
        }
        Ok(result)
    }

    /// Runs a query of the user like [`LazyFrame::collect_with_engine`]. If the streaming engine
    /// does, the result is compressed while it arrives if it takes `min_bytes` bytes or more.
    pub fn collect_query(self, engine: Engine, min_bytes: usize) -> PolarsResult<Collected> {
        let mut result = None;
        let collected = self.collect_plan(engine, |plan, engine| {
            if engine == Engine::Streaming {
                result = QueryRows::replace_sink(plan, min_bytes);
            }
        })?;
        Ok(match (result, collected) {
            (Some(rows), _) => rows.finish()?,
            (None, QueryResult::Single(df)) => Collected::Plain(df),
            (None, QueryResult::Multiple(_)) => Collected::Plain(DataFrame::empty()),
        })
    }

    /// Prepares this plan to run. Returns whether the streaming engine can run it.
    pub(super) fn set_flags_for_engine(&mut self) -> PolarsResult<bool> {
        let eager = self.clone().with_optimizations(deferred_opt_flags(false));
        if let Some((engine, _)) = engine_for(&eager)? {
            *self = eager;
            return Ok(matches!(engine, Engine::Streaming));
        }
        if !self.has_source(|plan| matches!(plan, DslPlan::Scan { .. })) {
            // This is an eager operation on DataFrames in memory.
            let (engine, flags) = engine_for_eager(self)?;
            *self = self.clone().with_optimizations(flags);
            return Ok(matches!(engine, Engine::Streaming));
        }
        let plan = self.deferred_ir()?;
        Ok((plan.lp_arena.iter(plan.lp_top)).all(|(_, ir)| can_stream(ir, &plan)))
    }

    /// Returns the rows of this plan at some positions, which have to be smaller than `height`, in
    /// that order. The result is compressed if it takes `min_bytes` bytes or more.
    ///
    /// Reads the plan once. Each row that is needed is first put with the others that end up in the
    /// same part of the result, so that one part at a time has to be read in another order.
    pub fn gather_rows(
        mut self,
        positions: &[IdxSize],
        height: usize,
        min_bytes: usize,
    ) -> PolarsResult<Collected> {
        let schema = self.collect_schema()?;
        if !self.set_flags_for_engine()? || !can_compress(&schema) {
            let positions = IdxCa::from_slice(PlSmallStr::EMPTY, positions);
            return Ok(Collected::Plain(self.collect()?.take(&positions)?));
        }

        if positions.is_empty() {
            return Ok(Collected::Plain(DataFrame::empty_with_schema(&schema)));
        }
        let scalars = scalar_columns(&self.deferred_ir()?, &schema);
        let part_rows = positions.len().div_ceil(MAX_GATHER_PARTS);
        let part_rows = part_rows
            .max(MIN_GATHER_ROWS)
            .next_multiple_of(CompressedTable::BLOCK_ROWS);
        let parts = RAYON.install(|| {
            let positions = positions.par_chunks(part_rows);
            positions
                .map(|rows| GatherPart::new(rows, height))
                .collect()
        });
        let sink: Arc<Mutex<(usize, Vec<GatherPart>)>> = Arc::new(Mutex::new((0, parts)));
        let callback = {
            let sink = sink.clone();
            PlanCallback::new(move |df: DataFrame| {
                let (offset, parts) = &mut *sink.lock().unwrap();
                RAYON.install(|| {
                    let parts = parts.par_iter_mut();
                    parts.try_for_each(|part| part.push(&df, *offset))
                })?;
                *offset += df.height();
                Ok(false)
            })
        };
        // Larger frames than usual, as each part takes only some of the rows.
        let batch_rows = 4 * CompressedTable::BLOCK_ROWS;
        self.sink_batches(callback, true, NonZeroUsize::new(batch_rows))?
            .collect_with_engine(Engine::Streaming)?;

        let (n_rows, parts) = std::mem::take(&mut *sink.lock().unwrap());
        assert_eq!(n_rows, height);
        let is_single = parts.len() == 1;
        let mut builder = CompressedTableBuilder::default();
        for (part, positions) in parts.into_iter().zip(positions.chunks(part_rows)) {
            let (df, rows) = part.finish(positions)?;
            let bytes = df.estimated_size(false) as f64 * rows.len() as f64 / df.height() as f64;
            if is_single && bytes < min_bytes as f64 {
                // SAFETY: `finish` returns rows of `df`.
                let df = unsafe { df.take_slice_unchecked(&rows) };
                let mut rows = Collected::Plain(df);
                rows.keep_scalars(&scalars);
                return Ok(rows);
            }
            let n_threads = RAYON.current_num_threads();
            for rows in rows.chunks(CompressedTable::BLOCK_ROWS * n_threads) {
                let blocks: Vec<DataFrame> = RAYON.install(|| {
                    rows.par_chunks(CompressedTable::BLOCK_ROWS)
                        // SAFETY: as above.
                        .map(|rows| unsafe { df.take_slice_unchecked_impl(rows, false) })
                        .collect()
                });
                blocks.into_iter().for_each(|df| builder.push(df));
            }
        }
        let mut rows = Collected::Compressed(builder.finish());
        release_unused_memory();
        rows.keep_scalars(&scalars);
        Ok(rows)
    }

    /// Returns a plan that reads the rows of this one group by group, in the order of the groups.
    /// The rows of a group stay in order.
    ///
    /// `groups` has one column with the number of the group of every row, and `lengths` the number
    /// of rows of each group. This only finds out where the rows of each group are. The columns
    /// are read, but not sorted, when an operation needs them.
    ///
    /// If `keep_flags` is set, a column that is flagged as sorted is so in each group too.
    pub fn in_order_of_groups(
        mut self,
        groups: LazyFrame,
        lengths: &[IdxSize],
        keep_flags: bool,
    ) -> PolarsResult<LazyFrame> {
        let schema = self.collect_schema()?;
        let height = lengths.iter().map(|n| *n as usize).sum();
        let rows = match groups.clone().collect_schema()?.get_at_index(0) {
            Some((_, DataType::UInt8)) => rows_by_group::<UInt8Type>(groups, lengths, height),
            Some((_, DataType::UInt16)) => rows_by_group::<UInt16Type>(groups, lengths, height),
            _ => rows_by_group::<IdxType>(groups, lengths, height),
        }?;
        let contents = DerivedColumns {
            height: Some(height),
            ..Default::default()
        };
        let mut derived = DerivedFrame::new(self.logical_plan, schema.clone(), contents);
        derived.order = Some(Arc::new(RowOrder::new(&rows)));
        derived.gathered = Some(lengths.iter().map(|n| *n as usize).collect());
        if keep_flags {
            derived.sorted = derived.flags_of_plan();
        }
        drop(rows);
        release_unused_memory();
        scan_derived(Arc::new(derived), schema)
    }

    /// Returns a plan that reads the rows of this one, which has this height, for a program that goes
    /// through them [part](Self::part) by part. The columns of a part are read when they are used, and
    /// not computed as a whole unless the program reads parts all over the place.
    pub fn in_parts(mut self, height: usize) -> PolarsResult<LazyFrame> {
        let schema = self.collect_schema()?;
        let contents = DerivedColumns {
            height: Some(height),
            ..Default::default()
        };
        let mut derived = DerivedFrame::new(self.logical_plan, schema.clone(), contents);
        derived.n_jumps = Some(AtomicUsize::new(0));
        derived.sorted = derived.flags_of_plan();
        scan_derived(Arc::new(derived), schema)
    }

    /// Returns a plan that reads some of the rows of a plan from
    /// [`in_order_of_groups`](Self::in_order_of_groups) or [`in_parts`](Self::in_parts).
    ///
    /// Any number of these hardly take memory: what they read is kept for the one that was used
    /// last.
    pub fn part(&self, rows: Range<usize>) -> PolarsResult<LazyFrame> {
        let (function, whole) = self.derived_frame()?;
        let schema = whole.schema.clone();
        let contents = DerivedColumns {
            height: Some(rows.len()),
            ..Default::default()
        };
        let slice = self.clone().slice((rows.start, rows.len()));
        let mut derived = DerivedFrame::new(slice.logical_plan, schema.clone(), contents);
        derived.gathered = Some(Arc::new([rows.len()]));
        derived.sorted = whole.sorted.clone();
        derived.part_of = Some((function.clone(), rows));
        scan_derived(Arc::new(derived), schema)
    }

    /// Reads some rows of a [`part`](Self::part) of this plan, and all columns if there are no
    /// names. If `copy` is set, a few rows do not keep the others in memory.
    pub fn read_part(
        &self,
        part: Range<usize>,
        rows: Range<usize>,
        names: Option<&[PlSmallStr]>,
        copy: bool,
    ) -> PolarsResult<DataFrame> {
        let (_, whole) = self.derived_frame()?;
        match names {
            None => whole.read_part(part, rows, &whole.schema, copy),
            Some(names) => {
                let schema = whole.schema.try_project(names)?;
                whole.read_part(part, rows, &schema, copy)
            },
        }
    }

    /// Reads the parts of DataFrames that an eager operation needs, see [`part`](Self::part), so
    /// that it runs on DataFrames in memory. Returns `None` if there are none.
    pub fn with_parts_in_memory(&self) -> PolarsResult<Option<LazyFrame>> {
        let is_part =
            |plan: &DslPlan| derived_frame(plan).is_some_and(|(_, d)| d.part_of.is_some());
        if !self.has_source(is_part) {
            return Ok(None);
        }
        let mut plan = self.logical_plan.clone();
        Ok(read_parts(&mut plan, None)?.then(|| plan.into()))
    }

    /// Whether a column has the flag that it is sorted, as far as that is known.
    pub fn is_flagged_as_sorted(&self, name: &PlSmallStr) -> PolarsResult<bool> {
        let plan = self.deferred_ir()?;
        let flag = sorted_flag(plan.lp_top, name, &plan.lp_arena, &plan.expr_arena);
        Ok(flag.is_some_and(|flag| flag != IsSorted::Not))
    }

    fn derived_frame(&self) -> PolarsResult<(&Arc<dyn AnonymousScan>, &DerivedFrame)> {
        let derived = derived_frame(last_node(&self.logical_plan));
        derived.ok_or_else(|| polars_err!(InvalidOperation: "not a derived DataFrame"))
    }

    pub(super) fn has_source(&self, f: impl Fn(&DslPlan) -> bool) -> bool {
        self.logical_plan.into_iter().any(f)
    }

    /// Whether this plan reads rows that are in memory, and not only files.
    pub fn holds_rows(&self) -> bool {
        self.has_source(|plan| {
            matches!(plan, DslPlan::DataFrameScan { .. }) || is_derived_frame(plan)
        })
    }

    fn deferred_ir(&self) -> PolarsResult<IRPlan> {
        self.clone()
            .with_optimizations(deferred_opt_flags(false))
            .to_alp()
    }
}

/// The last operation of a plan. A plan whose schema was asked for has a node on top that holds
/// its conversion.
pub(super) fn last_node(plan: &DslPlan) -> &DslPlan {
    match plan {
        DslPlan::IR { dsl, .. } => last_node(dsl),
        plan => plan,
    }
}

/// The bytes that a value takes, without data of variable size.
pub(super) fn width(dtype: &DataType) -> f64 {
    dtype.byte_width().unwrap_or(16.0)
}

/// Returns `None` if a part of the expression only has a form for the engine.
pub(super) fn to_valid_expr(node: Node, exprs: &Arena<AExpr>) -> Option<Expr> {
    let expr = node_to_expr(node, exprs);
    let is_valid = !(expr.into_iter()).any(|e| matches!(e, Expr::Display { .. }));
    is_valid.then_some(expr)
}

/// An operation that evaluates expressions on the rows of its input.
#[derive(Clone)]
pub(super) struct Operation {
    pub input: LazyFrame,
    /// The schema of the input.
    pub schema: SchemaRef,
    pub exprs: Vec<ExprIR>,
    pub arena: Arena<AExpr>,
    /// The input, in `ir_arena`.
    pub input_node: Node,
    pub ir_arena: Arena<IR>,
}

/// Whether the inputs of an expression are evaluated on the same rows as the expression itself.
fn has_inputs_of_same_rows(ae: &AExpr) -> bool {
    !matches!(
        ae,
        // These evaluate some of their inputs for each group or list.
        AExpr::Over { .. }
            | AExpr::Rolling { .. }
            | AExpr::Eval { .. }
            | AExpr::StructEval { .. }
            // A user function gets its inputs as they are.
            | AExpr::AnonymousFunction { .. }
            | AExpr::AnonymousAgg { .. }
    )
}

/// Finds the innermost aggregates of whole columns in an expression. Returns whether there are any.
fn find_scalars(
    node: Node,
    schema: &Schema,
    exprs: &Arena<AExpr>,
    scalars: &mut Vec<Node>,
) -> bool {
    let ae = exprs.get(node);
    if !has_inputs_of_same_rows(ae) || matches!(ae, AExpr::Literal(_) | AExpr::Column(_)) {
        return false;
    }
    let mut inputs = unitvec![];
    ae.children_rev(&mut inputs);
    let mut has_scalars = false;
    for input in inputs {
        has_scalars |= find_scalars(input, schema, exprs, scalars);
    }
    let is_scalar = !has_scalars
        && is_scalar_ae(node, exprs)
        && (matches!(ae, AExpr::Len) || aexpr_to_leaf_names_iter(node, exprs).next().is_some())
        && (ae.to_dtype(&ToFieldContext::new(exprs, schema))).is_ok_and(|dtype| is_plain(&dtype));
    if is_scalar {
        scalars.push(node);
    }
    has_scalars || is_scalar
}

/// Whether an expression combines the aggregates in `scalars` with each other only, not with rows,
/// as in `col("x").sum() / col("y").sum()`. The engine needs one pass over the rows for these.
fn is_made_of_scalars(node: Node, scalars: &[Node], exprs: &Arena<AExpr>) -> bool {
    if has_aexpr(node, exprs, |ae| !reduces_in_parts(ae)) {
        return false;
    }
    let mut stack = unitvec![node];
    while let Some(node) = stack.pop() {
        if scalars.contains(&node) {
            continue;
        }
        let is_combined = matches!(
            exprs.get(node),
            AExpr::Literal(_)
                | AExpr::BinaryExpr { .. }
                | AExpr::Cast { .. }
                | AExpr::Ternary { .. }
        );
        if !is_combined || !is_scalar_ae(node, exprs) {
            return false;
        }
        exprs.get(node).children_rev(&mut stack);
    }
    true
}

/// A function that tells for each row whether others have the same keys.
struct DistinctFunction {
    node: Node,
    keys: Vec<Node>,
    /// The function is true for the rows that `unique` keeps, or for all others.
    keep: UniqueKeepStrategy,
    is_negated: bool,
}

/// Finds functions such as `is_duplicated()` of columns in an expression.
fn find_distinct(
    node: Node,
    schema: &Schema,
    exprs: &Arena<AExpr>,
    functions: &mut Vec<DistinctFunction>,
) {
    use UniqueKeepStrategy as Keep;

    let ae = exprs.get(node);
    if let AExpr::Function {
        input,
        function: IRFunctionExpr::Boolean(function),
        ..
    } = ae
    {
        let kept = match function {
            #[cfg(feature = "is_first_distinct")]
            IRBooleanFunction::IsFirstDistinct => Some((Keep::First, false)),
            #[cfg(feature = "is_last_distinct")]
            IRBooleanFunction::IsLastDistinct => Some((Keep::Last, false)),
            #[cfg(feature = "is_unique")]
            IRBooleanFunction::IsUnique => Some((Keep::None, false)),
            #[cfg(feature = "is_unique")]
            IRBooleanFunction::IsDuplicated => Some((Keep::None, true)),
            _ => None,
        };
        if let Some((keep, is_negated)) = kept {
            let keys = match exprs.get(input[0].node()) {
                #[cfg(feature = "dtype-struct")]
                AExpr::Function {
                    input,
                    function: IRFunctionExpr::AsStruct,
                    ..
                } => input.iter().map(ExprIR::node).collect(),
                _ => vec![input[0].node()],
            };
            let has_column = |key: &Node| aexpr_to_leaf_names_iter(*key, exprs).next().is_some();
            if keys.iter().all(|key| is_simple(*key, schema, exprs)) && keys.iter().any(has_column)
            {
                functions.push(DistinctFunction {
                    node,
                    keys,
                    keep,
                    is_negated,
                });
            }
            return;
        }
    }
    if has_inputs_of_same_rows(ae) {
        let mut inputs = unitvec![];
        ae.children_rev(&mut inputs);
        for input in inputs {
            find_distinct(input, schema, exprs, functions);
        }
    }
}

/// The number of whole columns that can be in memory together, for rows of 8 bytes.
fn max_columns_together(height: usize) -> usize {
    MAX_COMPUTED_TOGETHER / (8 * height).max(1)
}

/// Divides expressions that return single values by the rows that they keep in memory. Returns the
/// names of the expressions for each pass over the rows, and how many whole columns they need.
/// Those that need none come first, unless another pass reads their columns anyway.
fn passes_over_rows(exprs: &[ExprIR], arena: &Arena<AExpr>) -> Vec<(Vec<PlSmallStr>, usize)> {
    let mut passes: PlIndexMap<Vec<PlSmallStr>, Vec<PlSmallStr>> = PlIndexMap::new();
    let mut in_parts = Vec::new();
    for e in exprs {
        let mut columns: Vec<_> = aexpr_to_leaf_names_iter(e.node(), arena).cloned().collect();
        columns.sort_unstable();
        columns.dedup();
        if has_aexpr(e.node(), arena, |ae| !reduces_in_parts(ae)) {
            passes
                .entry(columns)
                .or_default()
                .push(e.output_name().clone());
        } else {
            in_parts.push((columns, e.output_name().clone()));
        }
    }
    let mut first = Vec::new();
    for (columns, name) in in_parts {
        let mut others = passes.iter_mut();
        match others.find(|(other, _)| columns.iter().all(|c| other.contains(c))) {
            Some((_, names)) => names.push(name),
            None => first.push(name),
        }
    }
    let passes = passes
        .into_iter()
        .map(|(columns, names)| (names, columns.len()));
    let first = (!first.is_empty()).then_some((first, 0));
    first.into_iter().chain(passes).collect()
}

/// Whether an expression needs only a part of the rows in memory at a time, given that it returns
/// a single value.
fn reduces_in_parts(ae: &AExpr) -> bool {
    match ae {
        AExpr::Column(_)
        | AExpr::Literal(_)
        | AExpr::Len
        | AExpr::BinaryExpr { .. }
        | AExpr::Cast { .. }
        | AExpr::Ternary { .. } => true,
        AExpr::Agg(agg) => !matches!(
            agg,
            IRAggExpr::Median(_) | IRAggExpr::NUnique(_) | IRAggExpr::Implode { .. }
        ),
        AExpr::Function {
            function, options, ..
        } => {
            use IRBooleanFunction as B;
            options.is_elementwise()
                || matches!(
                    function,
                    IRFunctionExpr::NullCount
                        | IRFunctionExpr::Boolean(B::Any { .. } | B::All { .. } | B::HasNulls)
                )
        },
        _ => false,
    }
}

/// The number of nodes of a plan. Of the inputs of a concatenation, which do not depend on each
/// other, only the longest counts.
fn plan_length(top: Node, ir: &Arena<IR>) -> usize {
    let mut length = 0;
    // The nodes to visit, and the inputs of concatenations with their number of nodes.
    let mut stack = vec![top];
    while let Some(node) = stack.pop() {
        length += 1;
        // Bounds the recursion.
        if length > 2 * MAX_DEFERRED_NODES {
            break;
        }
        match ir.get(node) {
            IR::Union { inputs, .. } if inputs.len() > MAX_CONCATENATED => return usize::MAX,
            IR::Union { inputs, .. } => {
                length += (inputs.iter())
                    .map(|input| plan_length(*input, ir))
                    .max()
                    .unwrap_or(0);
            },
            node => stack.extend(node.inputs()),
        }
    }
    length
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

/// Whether an expression returns distinct values in any order.
fn has_unordered_values(ae: &AExpr) -> bool {
    use IRFunctionExpr as F;
    match ae {
        AExpr::Function { function, .. } => match function {
            F::Unique(maintain_order) => !maintain_order,
            #[cfg(feature = "dtype-struct")]
            F::ValueCounts { sort, .. } => !sort,
            #[cfg(feature = "mode")]
            F::Mode { maintain_order } => !maintain_order,
            _ => false,
        },
        _ => false,
    }
}

/// Whether an expression picks others of the rows with equal values than the in-memory engine, or
/// returns them in another order. That engine always picks the same ones.
///
/// `has_groups` is set if this can be done for groups of rows, where the streaming engine cannot
/// tell.
fn picks_ties_otherwise(
    ae: &AExpr,
    schema: &Schema,
    has_groups: bool,
    exprs: &Arena<AExpr>,
) -> bool {
    // The streaming engine does the same with keys of these types.
    let ctx = ToFieldContext::new(exprs, schema);
    let has_known_order = |key: Node| {
        !has_groups
            && exprs.get(key).to_dtype(&ctx).is_ok_and(|dtype| {
                dtype.is_primitive_numeric()
                    || dtype.is_temporal()
                    || dtype.is_string()
                    || dtype.is_binary()
                    || dtype.is_bool()
            })
    };
    match ae {
        #[cfg(feature = "top_k")]
        AExpr::Function {
            input,
            function: IRFunctionExpr::TopKBy { .. },
            ..
        } => {
            let is_known = matches!(
                exprs.get(input[1].node()),
                AExpr::Literal(k) if k.extract_usize().is_ok_and(|k| IdxSize::try_from(k).is_ok())
            );
            !is_known || !input[2..].iter().all(|key| has_known_order(key.node()))
        },
        AExpr::SortBy {
            by, sort_options, ..
        } if by.len() > 1 && !sort_options.maintain_order => {
            sort_options.limit.is_some()
                || !sort_options.multithreaded
                || !by.iter().all(|key| has_known_order(*key))
        },
        _ => false,
    }
}

/// The functions in an expression that return distinct values in any order, unless their order does
/// not matter for the result.
pub(super) fn unordered_values(expr: Node, exprs: &Arena<AExpr>) -> Vec<Node> {
    use IRFunctionExpr as F;
    let mut found = Vec::new();
    let mut stack = vec![(expr, true)];
    while let Some((node, is_observed)) = stack.pop() {
        let ae = exprs.get(node);
        if is_observed && has_unordered_values(ae) {
            found.push(node);
        }
        let is_observed = match ae {
            AExpr::Sort { .. } => false,
            AExpr::Agg(
                IRAggExpr::Min { .. }
                | IRAggExpr::Max { .. }
                | IRAggExpr::NUnique(_)
                | IRAggExpr::Count { .. },
            ) => false,
            AExpr::Function {
                function: F::Unique(false),
                ..
            } => false,
            AExpr::Cast { .. } => is_observed,
            AExpr::Function { options, .. } if options.is_elementwise() => is_observed,
            _ => true,
        };
        let mut children = Vec::new();
        ae.children_rev(&mut children);
        stack.extend(children.into_iter().map(|child| (child, is_observed)));
    }
    found
}

/// Whether an expression that does not depend on the rows of its input, such as a Series or a range,
/// has more than one row. This does not need to know all of these expressions.
fn has_many_rows(node: Node, exprs: &Arena<AExpr>) -> bool {
    if !is_known_length_ae(node, exprs) {
        return false;
    }
    let mut has_many_rows = false;
    for (_, ae) in exprs.iter(node) {
        match ae {
            AExpr::Literal(LiteralValue::Series(s)) if s.len() == 1 => return false,
            AExpr::Literal(LiteralValue::Series(_)) => has_many_rows = true,
            // A range from a fixed number up to one that grows with the rows. If the input has a
            // single row, so can the range.
            #[cfg(feature = "range")]
            AExpr::Function {
                input,
                function: IRFunctionExpr::Range(IRRangeFunction::IntRange { step: 1, .. }),
                ..
            } if let [start, end] = input.as_slice()
                && matches!(exprs.get(start.node()), AExpr::Literal(_))
                && has_aexpr(end.node(), exprs, |ae| matches!(ae, AExpr::Len)) =>
            {
                has_many_rows = true
            },
            _ => {},
        }
    }
    has_many_rows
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
    let mut node_exprs = node.exprs();
    if node_exprs.any(|e| has_aexpr(e.node(), exprs, is_user_function)) {
        return false;
    }
    // The streaming engine does not sort rows with equal keys of a group as the in-memory engine.
    let is_unstable_sort = |ae: &AExpr| {
        matches!(
            ae,
            AExpr::SortBy { by, sort_options, .. } if by.len() > 1 && !sort_options.maintain_order
        )
    };
    let has_unstable_sort = |e: &ExprIR| has_aexpr(e.node(), exprs, is_unstable_sort);
    if matches!(node, IR::GroupBy { .. }) && node.exprs().any(has_unstable_sort) {
        return false;
    }
    // The streaming engine returns the values in another order each time, but values that are
    // computed in the same operation have to match.
    let nodes = node.exprs().flat_map(|e| exprs.iter(e.node()));
    if nodes.filter(|(_, ae)| has_unordered_values(ae)).count() > 1 {
        return false;
    }
    let ir = &plan.lp_arena;
    let is_same = match node {
        IR::GroupBy {
            input,
            keys,
            aggs,
            options,
            ..
        } if !options.is_rolling() && !options.is_dynamic() => {
            in_memory_aggregation(*input, keys, aggs, ir, exprs).is_some()
        },
        _ => aggregates_the_same(node, ir, exprs),
    };
    if !is_same {
        return false;
    }
    // The streaming engine broadcasts columns of one row, which is an error in the in-memory engine
    // unless they are scalars. The columns of the input can have one row too.
    let is_broadcast_the_same = |input: Node, new: &[ExprIR]| {
        let has_rows_of_input = |e: &ExprIR| e.is_length_preserving(exprs) || e.is_scalar(exprs);
        new.iter().all(has_rows_of_input)
            || (new
                .iter()
                .all(|e| has_rows_of_input(e) || has_many_rows(e.node(), exprs))
                && (deferred_height(input, ir, exprs).flatten()).is_some_and(|height| height != 1))
    };
    match node {
        IR::Select { input, expr, .. } => {
            expr.len() == 1
                || gathered_rows(expr, exprs).is_some()
                || reshaped_rows(expr, exprs).is_some()
                || is_broadcast_the_same(*input, expr)
        },
        IR::HStack {
            input, exprs: new, ..
        } => is_broadcast_the_same(*input, new),
        IR::Sort { by_column, .. }
            if !by_column.iter().all(|by| by.is_length_preserving(exprs)) =>
        {
            false
        },
        IR::GroupBy { keys, .. }
            if !keys
                .iter()
                .all(|key| key.is_length_preserving(exprs) || key.is_scalar(exprs)) =>
        {
            false
        },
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
            !is_overlapping || aggs.iter().all(|agg| never_rounds(agg, &schema, exprs))
        },
        // The in-memory engine raises an error if there are no keys.
        IR::Distinct { options, .. } => {
            (options.subset.as_ref()).is_none_or(|subset| !subset.is_empty())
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
    /// The pinned files, and the name there.
    InFile(ScanSources, PlSmallStr),
    /// The [`DerivedFrame`], and the name there.
    InDerived(Arc<dyn AnonymousScan>, PlSmallStr),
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
        IR::Scan {
            sources,
            file_info,
            scan_type,
            ..
        } => {
            // Fails for scans that are not supported.
            deferred_height(node, ir, exprs)?;
            let names = file_info.schema.iter_names_cloned();
            let stored = names.map(|name| {
                let stored = match scan_type.as_ref() {
                    FileScanIR::Anonymous { function, .. } => {
                        Stored::InDerived(function.clone(), name.clone())
                    },
                    _ => Stored::InFile(sources.clone(), name.clone()),
                };
                (name, Some(stored))
            });
            Some(stored.collect())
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
        IR::Select { expr, .. }
            if gathered_rows(expr, exprs).is_some() || reshaped_rows(expr, exprs).is_some() =>
        {
            None
        },
        IR::Select { input, expr, .. } => {
            let keeps_rows = |e: &ExprIR| is_length_preserving_ae(e.node(), exprs);
            if !expr.iter().all(keeps_rows) {
                // Then this has the rows of its input or fails here.
                deferred_height(node, ir, exprs)?;
            }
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
        #[cfg(feature = "asof_join")]
        IR::Join {
            input_left,
            schema,
            options,
            ..
        } if matches!(options.options, JoinTypeOptionsIR::AsOf { .. })
            && options.args.slice.is_none() =>
        {
            // This keeps each row of the left side once.
            let mut stored = stored_columns(*input_left, ir, exprs)?;
            let mut names = schema.iter_names();
            let keeps_columns = stored.keys().all(|name| names.next() == Some(name));
            stored.extend(names.map(|name| (name.clone(), None)));
            keeps_columns.then_some(stored)
        },
        IR::HConcat { inputs, .. } => {
            // Other than our own plans, this can combine two files or extend columns by nulls.
            let mut height = None;
            let mut stored = PlIndexMap::default();
            for input in inputs {
                let input_height = deferred_height(*input, ir, exprs)?;
                if stored.is_empty() {
                    height = input_height;
                } else {
                    // Only the first input can be one that has not run yet.
                    is_stored(*input, ir).then_some(())?;
                    (height.is_none() || height == input_height).then_some(())?;
                    height = input_height;
                }
                stored.extend(stored_columns(*input, ir, exprs)?);
            }
            Some(stored)
        },
        _ => None,
    }
}

/// The number of rows of each row group or record batch of files that can be deferred. Polars reads
/// each of them as one chunk.
fn chunks_of_files(sources: &ScanSources, scan_type: &FileScanIR) -> Option<Arc<[usize]>> {
    match scan_type {
        #[cfg(feature = "parquet")]
        FileScanIR::Parquet {
            metadata_per_source,
            ..
        } => {
            metadata_per_source.num_rows()?;
            let files = metadata_per_source.resolved_metadata().iter();
            let row_groups = files.flat_map(|file| &file.row_groups);
            Some(row_groups.map(|row_group| row_group.num_rows()).collect())
        },
        #[cfg(feature = "ipc")]
        FileScanIR::Ipc { .. } => (ColumnCache::lock(sources.file_cache()?).record_batches).clone(),
        _ => None,
    }
}

/// The most rows of a record batch of a deferred file. The decoder reads a whole one at a time.
#[cfg(feature = "ipc")]
const MAX_RECORD_BATCH_ROWS: usize = 1 << 19;

/// Returns the number of rows of each record batch of an IPC file that can be deferred.
#[cfg(feature = "ipc")]
fn deferrable_record_batches(
    sources: &ScanSources,
    options: &polars_io::ipc::IpcScanOptions,
    metadata: &polars_arrow::io::ipc::read::FileMetadata,
) -> PolarsResult<Option<Arc<[usize]>>> {
    // Every scan would have to read all dictionaries.
    let has_dictionaries =
        (metadata.dictionaries.as_ref()).is_some_and(|blocks| !blocks.is_empty());
    if options.record_batch_statistics || has_dictionaries {
        return Ok(None);
    }
    let lengths = record_batch_lengths(sources, metadata)?;
    Ok(lengths.filter(|lengths| lengths.iter().all(|n| *n <= MAX_RECORD_BATCH_ROWS)))
}

/// The number of rows of each record batch, if this is one file that is not remote.
#[cfg(feature = "ipc")]
fn record_batch_lengths(
    sources: &ScanSources,
    metadata: &polars_arrow::io::ipc::read::FileMetadata,
) -> PolarsResult<Option<Arc<[usize]>>> {
    use std::io::{BufReader, Cursor};

    use polars_arrow::io::ipc::read::{ReadSeek, get_row_count_from_blocks};
    use polars_io::ipc::pl_ipc_metadata::PlIpcMetadata;
    use polars_plan::dsl::ScanSourceRef;
    use polars_utils::source_file::Contents;

    if sources.len() != 1 || sources.is_cloud_url() {
        return Ok(None);
    }
    // Polars writes them to the footer.
    if let Some(metadata) = PlIpcMetadata::from_ipc_footer(metadata) {
        let ends = metadata.record_batch_cum_len.iter().map(|n| *n as usize);
        let mut start = 0;
        let lengths = ends.map(|end| end - std::mem::replace(&mut start, end));
        return Ok(Some(lengths.collect()));
    }

    let count = |reader: &mut dyn ReadSeek| -> PolarsResult<_> {
        let blocks = metadata.blocks.chunks(1);
        let rows = blocks.map(|block| get_row_count_from_blocks(&mut *reader, block));
        rows.map(|n| Ok(n? as usize)).collect()
    };
    let lengths = match sources.at(0) {
        ScanSourceRef::File(file) => file.read(|contents| match contents {
            Contents::File(file) => count(&mut BufReader::new(file)),
            Contents::Memory(bytes) => count(&mut Cursor::new(bytes)),
        })?,
        source => count(&mut Cursor::new(source.to_memslice()?))?,
    };
    Ok(Some(lengths))
}

/// The lengths of the chunks that the columns of a result have in Polars, as far as they are known:
/// for columns of files and of DataFrames, and those that are computed from them row by row.
fn chunks(node: Node, ir: &Arena<IR>, exprs: &Arena<AExpr>) -> PlHashMap<PlSmallStr, Arc<[usize]>> {
    match ir.get(node) {
        IR::Scan {
            sources,
            file_info,
            scan_type,
            unified_scan_args,
            ..
        } => {
            let slice = unified_scan_args.pre_slice.as_ref();
            let lengths = match scan_type.as_ref() {
                FileScanIR::Anonymous { options, function } => {
                    let Some(derived) = derived(options, function) else {
                        return Default::default();
                    };
                    let mut output = derived.chunks();
                    if let Some(slice) = slice {
                        slice_all_chunks(&mut output, slice);
                    }
                    return output;
                },
                #[cfg(feature = "ipc")]
                FileScanIR::Ipc {
                    metadata: Some(metadata),
                    ..
                } if !sources.is_pinned() => record_batch_lengths(sources, metadata).ok().flatten(),
                _ => chunks_of_files(sources, scan_type),
            };
            let Some(lengths) = lengths else {
                return Default::default();
            };
            let all = Slice::Positive {
                offset: 0,
                len: usize::MAX,
            };
            let slice = slice.unwrap_or(&all);
            let lengths = slice_chunks(&lengths, slice);
            let names = file_info.schema.iter_names_cloned();
            names.map(|name| (name, lengths.clone())).collect()
        },
        IR::DataFrameScan { df, .. } => (df.columns().iter())
            .filter_map(|c| Some((c.name().clone(), chunk_lengths(c)?)))
            .collect(),
        IR::SimpleProjection { input, columns } => {
            let mut output = chunks(*input, ir, exprs);
            output.retain(|name, _| columns.contains(name));
            output
        },
        IR::Select { input, expr, .. } => {
            let input = chunks(*input, ir, exprs);
            let lengths = |e: &ExprIR| chunks_of_expr(e.node(), &input, exprs);
            (expr.iter())
                .filter_map(|e| Some((e.output_name().clone(), lengths(e)?)))
                .collect()
        },
        IR::HStack {
            input, exprs: new, ..
        } => {
            let mut output = chunks(*input, ir, exprs);
            let lengths = |e: &ExprIR| chunks_of_expr(e.node(), &output, exprs);
            let new: Vec<_> = (new.iter())
                .map(|e| (e.output_name().clone(), lengths(e)))
                .collect();
            for (name, lengths) in new {
                match lengths {
                    Some(lengths) => output.insert(name, lengths),
                    None => output.remove(&name),
                };
            }
            output
        },
        IR::HConcat { inputs, .. } => (inputs.iter())
            .flat_map(|input| chunks(*input, ir, exprs))
            .collect(),
        IR::Union { inputs, options } if options.slice.is_none() => {
            let mut inputs = inputs.iter().map(|input| chunks(*input, ir, exprs));
            let Some(first) = inputs.next() else {
                return Default::default();
            };
            let first = first.into_iter();
            let mut output: PlHashMap<_, _> = first.map(|(name, n)| (name, n.to_vec())).collect();
            for input in inputs {
                output.retain(|name, lengths| match input.get(name) {
                    Some(others) => {
                        lengths.extend_from_slice(others);
                        true
                    },
                    None => false,
                });
            }
            let output = output.into_iter();
            output.map(|(name, n)| (name, n.into())).collect()
        },
        IR::Slice { input, slice } => {
            let mut output = chunks(*input, ir, exprs);
            slice_all_chunks(&mut output, slice);
            output
        },
        _ => Default::default(),
    }
}

/// The lengths of the chunks, without empty ones, of a slice of a column.
fn slice_chunks(lengths: &[usize], slice: &Slice) -> Arc<[usize]> {
    let kept = slice.resolve(lengths.iter().sum());
    let mut first = 0;
    let sliced = lengths.iter().map(|n| {
        let rows = first.max(kept.start)..(first + n).min(kept.end);
        first += n;
        rows.len()
    });
    sliced.filter(|n| *n > 0).collect()
}

fn slice_all_chunks(chunks: &mut PlHashMap<PlSmallStr, Arc<[usize]>>, slice: &Slice) {
    // Most columns have the same chunks.
    let mut last: Option<(Arc<[usize]>, Arc<[usize]>)> = None;
    for lengths in chunks.values_mut() {
        let sliced = match &last {
            Some((other, sliced)) if Arc::ptr_eq(other, lengths) => sliced.clone(),
            _ => slice_chunks(lengths, slice),
        };
        last = Some((std::mem::replace(lengths, sliced.clone()), sliced));
    }
}

/// See [`chunks`], for a column that is computed from others.
fn chunks_of_expr(
    expr: Node,
    input: &PlHashMap<PlSmallStr, Arc<[usize]>>,
    exprs: &Arena<AExpr>,
) -> Option<Arc<[usize]>> {
    if !is_elementwise_rec(expr, exprs) {
        return match exprs.get(expr) {
            AExpr::Cast { expr, .. } => chunks_of_expr(*expr, input, exprs),
            AExpr::BinaryExpr { left, right, .. } => {
                let left = chunks_of_expr(*left, input, exprs)?;
                let right = chunks_of_expr(*right, input, exprs)?;
                // See `align_chunks_binary`.
                Some(if right.len() == 1 { left } else { right })
            },
            AExpr::Function {
                input: args,
                function,
                ..
            } => chunks_of_function(function, args, input, exprs),
            _ => None,
        };
    }
    let mut output: Option<&Arc<[usize]>> = None;
    for name in aexpr_to_leaf_names_iter(expr, exprs) {
        let lengths = input.get(name)?;
        match output {
            Some(output) if output == lengths || lengths.len() == 1 => {},
            Some(output) if output.len() > 1 => return None,
            _ => output = Some(lengths),
        }
    }
    output.cloned()
}

/// See [`chunks`], for the result of a function that depends on other rows.
fn chunks_of_function(
    function: &IRFunctionExpr,
    args: &[ExprIR],
    input: &PlHashMap<PlSmallStr, Arc<[usize]>>,
    exprs: &Arena<AExpr>,
) -> Option<Arc<[usize]>> {
    let lengths = chunks_of_expr(args.first()?.node(), input, exprs)?;
    let height: usize = lengths.iter().sum();
    let number = |i: usize| match exprs.get(args.get(i)?.node()) {
        AExpr::Literal(value) => value.extract_i64().ok(),
        _ => None,
    };
    // A shift puts a chunk of new values before or after the others.
    let shifted = || {
        let periods = number(1)?;
        let num_new = usize::try_from(periods.unsigned_abs()).ok()?;
        if num_new >= height {
            return Some([height].into());
        }
        let kept = Slice::Positive {
            offset: if periods < 0 { num_new } else { 0 },
            len: height - num_new,
        };
        let mut lengths = slice_chunks(&lengths, &kept).to_vec();
        match periods {
            0 => {},
            1.. => lengths.insert(0, num_new),
            _ => lengths.push(num_new),
        }
        Some(lengths.into())
    };
    match function {
        IRFunctionExpr::Shift | IRFunctionExpr::ShiftAndFill => shifted(),
        #[cfg(feature = "diff")]
        IRFunctionExpr::Diff(NullBehavior::Ignore) => shifted(),
        #[cfg(feature = "pct_change")]
        IRFunctionExpr::PctChange => shifted(),
        IRFunctionExpr::GatherEvery { n: 1, offset } if *offset < height => {
            let all_after = Slice::Positive {
                offset: *offset,
                len: usize::MAX,
            };
            Some(slice_chunks(&lengths, &all_after))
        },
        IRFunctionExpr::GatherEvery { n, offset } if *n > 0 => {
            Some([height.saturating_sub(*offset).div_ceil(*n)].into())
        },
        IRFunctionExpr::ExtendConstant => {
            let num_new = usize::try_from(number(2)?).ok()?;
            let new = (num_new > 0).then_some(num_new);
            Some(lengths.iter().copied().chain(new).collect())
        },
        // These make one chunk, and leave columns without nulls as they are.
        IRFunctionExpr::FillNullWithStrategy(_) => Some([height].into()),
        #[cfg(feature = "interpolate")]
        IRFunctionExpr::Interpolate(_) => Some([height].into()),
        #[cfg(feature = "cum_agg")]
        IRFunctionExpr::CumSum { .. }
        | IRFunctionExpr::CumProd { .. }
        | IRFunctionExpr::CumMin { .. }
        | IRFunctionExpr::CumMax { .. } => Some([height].into()),
        #[cfg(feature = "ewma")]
        IRFunctionExpr::EwmMean { .. }
        | IRFunctionExpr::EwmStd { .. }
        | IRFunctionExpr::EwmVar { .. } => Some([height].into()),
        #[cfg(feature = "rolling_window")]
        IRFunctionExpr::RollingExpr { .. } => Some([height].into()),
        #[cfg(feature = "rolling_window_by")]
        IRFunctionExpr::RollingExprBy { .. } => Some([height].into()),
        _ => None,
    }
}

fn chunk_lengths(column: &Column) -> Option<Arc<[usize]>> {
    Some(column.as_series()?.chunk_lengths().collect())
}

/// Replaces the parts of DataFrames that a plan reads by their contents, see
/// [`LazyFrame::with_parts_in_memory`]. Returns whether there are any.
///
/// Reads only the columns in `needed` if that is given. Leaves out the inputs of operations that are
/// never eager ones.
fn read_parts(plan: &mut DslPlan, needed: Option<&PlHashSet<PlSmallStr>>) -> PolarsResult<bool> {
    let read_input = |input: &mut Arc<DslPlan>, needed: Option<&PlHashSet<PlSmallStr>>| {
        let mut new = last_node(input).clone();
        let has_parts = read_parts(&mut new, needed)?;
        if has_parts {
            *input = Arc::new(new);
        }
        PolarsResult::Ok(has_parts)
    };
    match plan {
        DslPlan::Scan { .. } => {
            let Some((_, derived)) = derived_frame(plan) else {
                return Ok(false);
            };
            let Some((whole, rows)) = &derived.part_of else {
                return Ok(false);
            };
            let whole: &DerivedFrame = whole.as_any().downcast_ref().unwrap();
            let schema = match needed {
                // The usual error shows the columns that there are.
                Some(names) if names.iter().all(|name| derived.schema.contains(name)) => {
                    let names = derived
                        .schema
                        .iter_names()
                        .filter(|name| names.contains(*name));
                    &derived.schema.try_project(names)?
                },
                _ => derived.schema.as_ref(),
            };
            let df = whole.read_part(rows.clone(), rows.clone(), schema, false)?;
            *plan = df.lazy().logical_plan;
            Ok(true)
        },
        DslPlan::Select { input, expr, .. } => read_input(input, columns_of(expr.iter()).as_ref()),
        DslPlan::GroupBy {
            input,
            keys,
            predicates,
            aggs,
            options,
            apply: None,
            ..
        } if !options.is_rolling() && !options.is_dynamic() => {
            let exprs = keys.iter().chain(predicates.iter()).chain(aggs.iter());
            read_input(input, columns_of(exprs).as_ref())
        },
        DslPlan::IR { dsl, .. } => {
            let mut new = dsl.as_ref().clone();
            let has_parts = read_parts(&mut new, needed)?;
            if has_parts {
                *plan = new;
            }
            Ok(has_parts)
        },
        DslPlan::Filter { input, .. }
        | DslPlan::HStack { input, .. }
        | DslPlan::GroupBy { input, .. }
        | DslPlan::Distinct { input, .. }
        | DslPlan::Sort { input, .. }
        | DslPlan::Slice { input, .. }
        | DslPlan::MapFunction { input, .. } => read_input(input, None),
        DslPlan::Join {
            input_left,
            input_right,
            ..
        } => Ok(read_input(input_left, None)? | read_input(input_right, None)?),
        DslPlan::Union { inputs, .. } | DslPlan::HConcat { inputs, .. } => {
            let mut has_parts = false;
            for input in inputs {
                has_parts |= read_parts(input, None)?;
            }
            Ok(has_parts)
        },
        _ => Ok(false),
    }
}

/// The column with this name. In [`col`], names like `*` and `^x$` stand for other columns.
pub(super) fn column(name: PlSmallStr) -> Expr {
    Expr::Column(name)
}

/// Replaces everything that stands for columns of a DataFrame with this schema, such as selectors
/// and positions, by the names of these columns.
fn expand_columns(exprs: Vec<Expr>, schema: &Schema) -> PolarsResult<Vec<Expr>> {
    let mut flags = deferred_opt_flags(false);
    Ok(prepare_projection(exprs, schema, &mut flags)?.0)
}

/// The columns that expressions read, or `None` if they can read others too.
fn columns_of<'a>(exprs: impl Iterator<Item = &'a Expr>) -> Option<PlHashSet<PlSmallStr>> {
    let mut names = PlHashSet::new();
    for e in exprs.flatten() {
        match e {
            Expr::Column(name) => {
                names.insert(name.clone());
            },
            Expr::Cast { dtype, .. } if dtype.as_literal().is_some() => {},
            Expr::Alias(..)
            | Expr::Literal(_)
            | Expr::BinaryExpr { .. }
            | Expr::Sort { .. }
            | Expr::Gather { .. }
            | Expr::SortBy { .. }
            | Expr::Agg(_)
            | Expr::Ternary { .. }
            | Expr::Function { .. }
            | Expr::Explode { .. }
            | Expr::Filter { .. }
            | Expr::Over { .. }
            | Expr::Slice { .. }
            | Expr::KeepName(_)
            | Expr::Len
            | Expr::RenameAlias { .. } => {},
            _ => return None,
        }
    }
    Some(names)
}

/// Returns the numbers of the rows of every group, one group after another. See
/// [`LazyFrame::in_order_of_groups`].
fn rows_by_group<T>(
    groups: LazyFrame,
    lengths: &[IdxSize],
    height: usize,
) -> PolarsResult<Vec<IdxSize>>
where
    T: PolarsNumericType,
    T::Native: Into<u64>,
{
    let group_of: Arc<Mutex<Vec<T::Native>>> = Arc::new(Mutex::new(Vec::with_capacity(height)));
    let callback = {
        let group_of = group_of.clone();
        PlanCallback::new(move |df: DataFrame| {
            let groups = df.columns()[0].as_materialized_series();
            let groups: &ChunkedArray<T> = groups.unpack()?;
            polars_ensure!(groups.null_count() == 0, ComputeError: "a row has no group");
            let mut group_of = group_of.lock().unwrap();
            groups
                .downcast_iter()
                .for_each(|groups| group_of.extend_from_slice(groups.values()));
            Ok(false)
        })
    };
    groups
        .sink_batches(callback, true, None)?
        .collect_with_engine(Engine::Streaming)?;
    let group_of = std::mem::take(&mut *group_of.lock().unwrap());
    assert_eq!(group_of.len(), height);

    // Every thread finds the rows of some of the groups, about as many as the others.
    let mut rows: Vec<IdxSize> = vec![0; height];
    let part_rows = height.div_ceil(RAYON.current_num_threads());
    let mut parts = Vec::new();
    let mut rest = rows.as_mut_slice();
    let mut first = 0;
    while first < lengths.len() {
        // Where the next row of each group belongs.
        let mut places = Vec::new();
        let mut n_rows = 0;
        for length in &lengths[first..] {
            if n_rows >= part_rows {
                break;
            }
            places.push(n_rows);
            n_rows += *length as usize;
        }
        let (part, others) = rest.split_at_mut(n_rows);
        rest = others;
        let n_groups = places.len();
        parts.push((first, places, part));
        first += n_groups;
    }
    RAYON.install(|| {
        parts.into_par_iter().for_each(|(first, mut places, part)| {
            for (row, group) in group_of.iter().enumerate() {
                let group: u64 = (*group).into();
                if let Some(place) = places.get_mut((group as usize).wrapping_sub(first)) {
                    part[*place] = row as IdxSize;
                    *place += 1;
                }
            }
        })
    });
    Ok(rows)
}

/// A part of the result of [`LazyFrame::gather_rows`].
struct GatherPart {
    /// Which rows of the input this part needs.
    is_needed: Bitmap,
    /// These rows, in the order of the input.
    rows: Vec<CompressedFrame>,
}

impl GatherPart {
    fn new(positions: &[IdxSize], height: usize) -> Self {
        let mut is_needed = MutableBitmap::from_len_zeroed(height);
        for position in positions {
            is_needed.set(*position as usize, true);
        }
        Self {
            is_needed: is_needed.freeze(),
            rows: Vec::new(),
        }
    }

    /// Takes the rows that this part needs from a part of the input that starts at `offset`.
    fn push(&mut self, df: &DataFrame, offset: usize) -> PolarsResult<()> {
        let is_needed = self.is_needed.clone().sliced(offset, df.height());
        if is_needed.set_bits() > 0 {
            let is_needed = BooleanChunked::from_bitmap(PlSmallStr::EMPTY, is_needed);
            let rows = df.filter_seq(&is_needed)?;
            self.rows.push(CompressedFrame::new(&rows));
        }
        Ok(())
    }

    /// Returns the rows that this part needs, and for each position, its row among these.
    fn finish(self, positions: &[IdxSize]) -> PolarsResult<(DataFrame, Vec<IdxSize>)> {
        let mut words = self.is_needed.fast_iter_u64();
        let mut blocks: Vec<u64> = words.by_ref().collect();
        blocks.extend(words.remainder().0);
        // How many rows are needed before each block of 64 rows.
        let mut n_before = Vec::with_capacity(blocks.len());
        let mut n_rows = 0;
        for block in &blocks {
            n_before.push(n_rows);
            n_rows += block.count_ones() as IdxSize;
        }
        // The number of the row among those that are needed.
        let row = |position: &IdxSize| {
            let block = *position as usize / 64;
            let before = blocks[block] & ((1 << (position % 64)) - 1);
            n_before[block] + before.count_ones() as IdxSize
        };
        let (rows, frames): (Vec<IdxSize>, Vec<DataFrame>) = RAYON.install(|| {
            let frames = self.rows.into_par_iter().map(|df| df.decompress());
            (positions.par_iter().map(row).collect(), frames.collect())
        });
        let mut df = accumulate_dataframes_vertical(frames)?;
        df.rechunk_mut_par();
        assert_eq!(df.height(), n_rows as usize);
        Ok((df, rows))
    }
}

/// Moves the values of a Series into chunks of these lengths, one chunk at a time. Leaves out empty
/// chunks.
#[cfg(feature = "parquet")]
fn with_chunk_lengths(mut s: Series, lengths: &[usize]) -> PolarsResult<Series> {
    let not_empty = lengths.iter().copied().filter(|n| *n > 0);
    if s.is_empty()
        || lengths.iter().sum::<usize>() != s.len()
        || s.chunk_lengths().eq(not_empty.clone())
    {
        return Ok(s);
    }
    let (name, dtype, is_sorted) = (s.name().clone(), s.dtype().clone(), s.is_sorted_flag());
    // SAFETY: the Series is not used again.
    let chunks = std::mem::take(unsafe { s.chunks_mut() });
    drop(s);

    let mut chunks = VecDeque::from(chunks);
    let mut output = Vec::with_capacity(lengths.len());
    for length in not_empty {
        let mut parts = Vec::new();
        let mut missing = length;
        while missing > 0 {
            let mut chunk = chunks.pop_front().unwrap();
            if chunk.len() > missing {
                chunks.push_front(chunk.sliced(missing, chunk.len() - missing));
                chunk = chunk.sliced(0, missing);
            }
            missing -= chunk.len();
            if !chunk.is_empty() {
                parts.push(chunk);
            }
        }
        output.push(match <[_; 1]>::try_from(parts) {
            Ok([part]) => part,
            Err(parts) => {
                let parts: Vec<&dyn Array> = parts.iter().map(|part| &**part).collect();
                concatenate(&parts)?
            },
        });
    }
    // SAFETY: the chunks have the same type as before.
    let mut s = unsafe { Series::from_chunks_and_dtype_unchecked(name, output, &dtype) };
    s.set_sorted_flag(is_sorted);
    Ok(s)
}

/// The number of joins that run at the same time and hold a side with at least half as many rows as
/// the largest DataFrame that the plan reads. Tables that are small next to it take little memory.
///
/// If `only_in_memory`, these are the joins for which this side is in memory before they run.
fn large_joins(top: Node, only_in_memory: bool, ir: &Arena<IR>, exprs: &Arena<AExpr>) -> usize {
    use polars_defs::join::MaintainOrderJoin;

    fn count(node: Node, is_large: &dyn Fn(Node) -> bool, ir: &Arena<IR>) -> usize {
        let node = ir.get(node);
        let inputs = node.inputs().map(|input| count(input, is_large, ir));
        match node {
            IR::Union { .. } => inputs.max().unwrap_or(0),
            IR::Join {
                input_left,
                input_right,
                options,
                ..
            } => {
                let held = match options.args.maintain_order {
                    MaintainOrderJoin::Right | MaintainOrderJoin::RightLeft => *input_left,
                    _ => *input_right,
                };
                let is_ordered = options.args.maintain_order != MaintainOrderJoin::None;
                inputs.sum::<usize>() + usize::from(is_ordered && is_large(held))
            },
            _ => inputs.sum(),
        }
    }

    let nodes = || ir.iter(top);
    let n_joins = nodes().filter(|(_, node)| matches!(node, IR::Join { .. }));
    if n_joins.count() <= MAX_LARGE_JOINS {
        return 0;
    }
    let largest = nodes()
        .filter(|(_, node)| matches!(node, IR::Scan { .. } | IR::DataFrameScan { .. }))
        .filter_map(|(node, _)| max_height(node, ir, exprs))
        .max()
        .unwrap_or(0);
    let is_large = |height: usize| height >= largest.div_ceil(2);
    let is_large_node = |node: Node| {
        max_height(node, ir, exprs).is_some_and(is_large)
            && (!only_in_memory
                || ir.iter(node).any(|(_, node)| {
                    matches!(node, IR::DataFrameScan { df, .. } if is_large(df.height()))
                }))
    };
    count(top, &is_large_node, ir)
}

/// Replaces some of the first joins of a plan that has too many by their result, which is computed
/// once it is known which of its columns are needed.
fn store_first_joins(plan: &mut DslPlan) -> PolarsResult<()> {
    if let DslPlan::IR { dsl, .. } = plan {
        *plan = last_node(dsl).clone();
    }
    let inputs: Vec<&mut Arc<DslPlan>> = match plan {
        DslPlan::Select { input, .. }
        | DslPlan::Filter { input, .. }
        | DslPlan::HStack { input, .. }
        | DslPlan::GroupBy { input, .. }
        | DslPlan::Distinct { input, .. }
        | DslPlan::Sort { input, .. }
        | DslPlan::Slice { input, .. }
        | DslPlan::Sink { input, .. }
        | DslPlan::MapFunction { input, .. } => vec![input],
        DslPlan::Join {
            input_left,
            input_right,
            ..
        } => vec![input_left, input_right],
        DslPlan::Union { inputs, .. } | DslPlan::HConcat { inputs, .. } => {
            for input in inputs {
                if LazyFrame::from(input.clone()).has_many_large_joins()? {
                    return store_first_joins(input);
                }
            }
            return Ok(());
        },
        _ => return Ok(()),
    };
    let n_joins = |plan: &DslPlan| {
        let joins = plan.into_iter();
        joins
            .filter(|plan| matches!(plan, DslPlan::Join { .. }))
            .count()
    };
    let mut last = None;
    for input in inputs {
        if LazyFrame::from(input.as_ref().clone()).has_many_large_joins()? {
            return store_first_joins(Arc::make_mut(input));
        }
        let n = n_joins(input);
        if last.as_ref().is_none_or(|(n_last, _)| n > *n_last) {
            last = Some((n, input));
        }
    }
    // This is the join that is one too many.
    if let Some((1.., input)) = last {
        let joined = LazyFrame::from(input.as_ref().clone()).into_derived(None)?;
        *input = Arc::new(joined.logical_plan);
    }
    Ok(())
}

/// The height of a plan whose last operation can add columns that cannot be deferred.
fn known_height(plan: &IRPlan) -> Option<usize> {
    let (ir, exprs) = (&plan.lp_arena, &plan.expr_arena);
    if let Some(height) = deferred_height(plan.lp_top, ir, exprs) {
        return height;
    }
    let input = ir.get(plan.lp_top).inputs().next()?;
    deferred_height(input, ir, exprs).flatten()
}

/// Whether all columns that a scan reads are in memory.
fn is_stored(node: Node, ir: &Arena<IR>) -> bool {
    match ir.get(node) {
        IR::DataFrameScan { .. } => true,
        IR::Scan {
            file_info,
            scan_type,
            ..
        } => {
            let FileScanIR::Anonymous { options, function } = scan_type.as_ref() else {
                return false;
            };
            derived(options, function).is_some_and(|derived| {
                let contents = derived.contents.lock().unwrap();
                (contents.height.is_some())
                    && (file_info.schema.iter_names()).all(|name| contents.contains(name))
            })
        },
        IR::SimpleProjection { input, .. } => is_stored(*input, ir),
        _ => false,
    }
}

/// Returns `None` if the plan cannot run later, and `Some(None)` if only its height is unknown.
fn deferred_height(node: Node, ir: &Arena<IR>, exprs: &Arena<AExpr>) -> Option<Option<usize>> {
    let all_simple = |e: &[ExprIR], input: Node| {
        let schema = ir.get(input).schema(ir);
        e.iter()
            .all(|e| can_run_later(e.node(), &schema, exprs, true))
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
            _ if sources.is_pinned() => {
                let lengths = chunks_of_files(sources, scan_type)?;
                Some(Some(lengths.iter().sum()))
            },
            _ => None,
        },
        IR::DataFrameScan { df, .. } => Some(Some(df.height())),
        IR::Union { inputs, options } if options.maintain_order && options.slice.is_none() => {
            let mut height = Some(0);
            for input in inputs {
                height = height
                    .zip(deferred_height(*input, ir, exprs)?)
                    .map(|(a, b)| a + b);
            }
            Some(height)
        },
        // Python has checked that the keys are in order, see `merge_sorted` there.
        #[cfg(feature = "merge_sorted")]
        IR::MergeSorted {
            input_left,
            input_right,
            maintain_order: true,
            ..
        } => {
            let left = deferred_height(*input_left, ir, exprs)?;
            let right = deferred_height(*input_right, ir, exprs)?;
            Some(left.zip(right).map(|(left, right)| left + right))
        },
        IR::SimpleProjection { input, .. } => deferred_height(*input, ir, exprs),
        IR::Slice { input, slice } => {
            let height = deferred_height(*input, ir, exprs)?;
            Some(height.map(|height| slice.resolve(height).len()))
        },
        IR::HConcat { inputs, .. } if stored_columns(node, ir, exprs).is_some() => {
            // The height of the first can be unknown.
            deferred_height(*inputs.last()?, ir, exprs)
        },
        IR::Select { input, expr, .. } if let Some((n, offset)) = gathered_rows(expr, exprs) => {
            let is_simple = |e: &ExprIR| match exprs.get(e.node()) {
                AExpr::Function { input: rows, .. } => all_simple(rows, *input),
                _ => false,
            };
            expr.iter().all(is_simple).then_some(())?;
            let height = deferred_height(*input, ir, exprs)?;
            Some(height.map(|height| height.saturating_sub(offset).div_ceil(n)))
        },
        IR::Select { input, expr, .. } if let Some((names, dims)) = reshaped_rows(expr, exprs) => {
            let schema = ir.get(*input).schema(ir);
            let has_values = |name: &&PlSmallStr| schema.get(name).is_some_and(is_plain);
            names.iter().all(has_values).then_some(())?;
            // This fails if the number of values does not fit.
            let n_values = deferred_height(*input, ir, exprs)?.filter(|n| *n > 0)?;
            let mut width = 1_usize;
            for dim in &dims[1..] {
                width = width.checked_mul(usize::try_from(dim.get()?).ok()?)?;
            }
            (width > 0 && n_values.is_multiple_of(width)).then_some(())?;
            let height = n_values / width;
            let is_given = |n: u64| n == height as u64;
            (dims[0].get()).is_none_or(is_given).then_some(Some(height))
        },
        IR::Select {
            input,
            expr,
            options,
            ..
        } => {
            // Without a column, the result has one row.
            let has_column = expr
                .iter()
                .any(|e| aexpr_to_leaf_names_iter(e.node(), exprs).next().is_some());
            (has_column && (options.is_verified || all_simple(expr, *input)))
                .then(|| deferred_height(*input, ir, exprs))?
        },
        IR::HStack {
            input,
            exprs: e,
            options,
            ..
        } => (options.is_verified || all_simple(e, *input))
            .then(|| deferred_height(*input, ir, exprs))?,
        // Columns of lists can have other lengths than each other.
        IR::MapFunction {
            input,
            function: FunctionIR::Explode { columns, .. },
        } if columns.len() == 1 => deferred_height(*input, ir, exprs).map(|_| None),
        #[cfg(feature = "dtype-struct")]
        IR::MapFunction {
            input,
            function: FunctionIR::Unnest { .. },
        } => deferred_height(*input, ir, exprs),
        IR::Sort {
            input,
            by_column,
            slice: None,
            ..
        } if by_column.iter().all(|by| by.is_length_preserving(exprs)) => {
            all_simple(by_column, *input).then(|| deferred_height(*input, ir, exprs))?
        },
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
            if args.how.is_cross() {
                (args.maintain_order != MaintainOrderJoin::None && args.slice.is_none())
                    .then_some(())?;
                let left = deferred_height(*input_left, ir, exprs)??;
                let right = deferred_height(*input_right, ir, exprs)??;
                // The operation itself has to fail if there are too many rows.
                let height = left.checked_mul(right)?;
                return (height < IdxSize::MAX as usize).then_some(Some(height));
            }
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

/// Returns `n` and `offset` if this selects the same rows of all columns with `gather_every`.
fn gathered_rows(new: &[ExprIR], exprs: &Arena<AExpr>) -> Option<(usize, usize)> {
    let rows = |e: &ExprIR| match exprs.get(e.node()) {
        AExpr::Function {
            function: IRFunctionExpr::GatherEvery { n, offset },
            ..
        } if *n > 0 => Some((*n, *offset)),
        _ => None,
    };
    let first = rows(new.first()?)?;
    new.iter().all(|e| rows(e) == Some(first)).then_some(first)
}

/// Whether this searches text in a way that takes longer than to read it.
fn is_slow_function(ae: &AExpr) -> bool {
    match ae {
        #[cfg(feature = "regex")]
        AExpr::Function {
            function: IRFunctionExpr::StringExpr(function),
            ..
        } => matches!(
            function,
            IRStringFunction::Contains { literal: false, .. }
                | IRStringFunction::CountMatches(false)
                | IRStringFunction::Extract(_)
                | IRStringFunction::Replace { literal: false, .. }
        ),
        _ => false,
    }
}

/// Whether this selects the same rows of some columns with `gather_every`.
fn gathers_columns(new: &[ExprIR], exprs: &Arena<AExpr>) -> bool {
    let is_of_column = |e: &ExprIR| match exprs.get(e.node()) {
        AExpr::Function { input, .. } => matches!(exprs.get(input[0].node()), AExpr::Column(_)),
        _ => false,
    };
    gathered_rows(new, exprs).is_some() && new.iter().all(is_of_column)
}

/// Returns the names and the new dimensions if this only gives columns another shape.
fn reshaped_rows<'a>(
    new: &[ExprIR],
    exprs: &'a Arena<AExpr>,
) -> Option<(Vec<&'a PlSmallStr>, &'a [ReshapeDimension])> {
    let mut names = Vec::with_capacity(new.len());
    let mut shape = None;
    for e in new {
        let AExpr::Function {
            input,
            function: IRFunctionExpr::Reshape(dims),
            ..
        } = exprs.get(e.node())
        else {
            return None;
        };
        let AExpr::Column(name) = exprs.get(input[0].node()) else {
            return None;
        };
        names.push(name);
        if dims.len() < 2 || *shape.get_or_insert(dims) != dims {
            return None;
        }
    }
    Some((names, shape?))
}

/// Whether the functions of the last operation of a plan accept their parameters. Those of the
/// operations before have run or have been checked in the same way.
fn has_valid_parameters(node: Node, ir: &Arena<IR>, exprs: &Arena<AExpr>) -> bool {
    match ir.get(node) {
        IR::SimpleProjection { input, .. } | IR::Slice { input, .. } => {
            has_valid_parameters(*input, ir, exprs)
        },
        IR::Select { options, .. } | IR::HStack { options, .. } if options.is_verified => true,
        IR::Select { expr, .. } if reshaped_rows(expr, exprs).is_some() => true,
        IR::Select {
            input, expr: new, ..
        }
        | IR::HStack {
            input, exprs: new, ..
        } => works_on_few_rows(new, &ir.get(*input).schema(ir), exprs),
        _ => true,
    }
}

/// Whether an expression computes one value from each row, cannot fail on any data and has no side
/// effects.
fn is_simple(node: Node, schema: &Schema, exprs: &Arena<AExpr>) -> bool {
    can_run_later(node, schema, exprs, false)
}

/// Whether an expression gives one value per row, cannot fail on any data and has no side
/// effects. This lists what is known to be safe, as Polars does not tell for every function. Some of
/// these can still have parameters that they do not accept, see [`has_valid_parameters`].
///
/// With `sees_rows`, a value can depend on other rows too. Then it must not depend on how the
/// engine splits the rows, not even by a rounding error, and must not need all of them in memory.
pub(super) fn can_run_later(
    node: Node,
    schema: &Schema,
    exprs: &Arena<AExpr>,
    sees_rows: bool,
) -> bool {
    all_nodes(node, exprs, |ae| {
        is_simple_node(ae, schema, exprs, sees_rows)
    })
}

/// Whether an expression gives one value per row, and only from this row, if `is_other` tells so
/// for the functions that are not known.
pub(super) fn runs_on_each_row(
    node: Node,
    schema: &Schema,
    exprs: &Arena<AExpr>,
    is_other: impl Fn(&AExpr) -> bool,
) -> bool {
    all_nodes(node, exprs, |ae| {
        is_simple_node(ae, schema, exprs, false) || is_other(ae)
    })
}

/// Whether all operations of an expression have some property. This asks for functions, but not for
/// their parameters.
fn all_nodes(node: Node, exprs: &Arena<AExpr>, f: impl Fn(&AExpr) -> bool) -> bool {
    let mut stack = unitvec![node];
    while let Some(node) = stack.pop() {
        let ae = exprs.get(node);
        if !f(ae) {
            return false;
        }
        match ae {
            // The node covers the parameters of a function.
            AExpr::Function { input, .. } => stack.extend(
                (input.iter().map(ExprIR::node))
                    .filter(|input| !matches!(exprs.get(*input), AExpr::Literal(_))),
            ),
            // The node covers the evaluation.
            AExpr::Eval { expr, columns, .. } => {
                stack.push(*expr);
                stack.extend(columns.iter().map(ExprIR::node));
            },
            #[cfg(feature = "dtype-struct")]
            AExpr::StructEval { expr, .. } => stack.push(*expr),
            _ => ae.children_rev(&mut stack),
        }
    }
    true
}

/// Whether a node of an expression is one that [`can_run_later`] describes, given that its inputs
/// are.
pub(super) fn is_simple_node(
    ae: &AExpr,
    schema: &Schema,
    exprs: &Arena<AExpr>,
    sees_rows: bool,
) -> bool {
    let ctx = ToFieldContext::new(exprs, schema);
    let dtype = |node: Node| exprs.get(node).to_dtype(&ctx).ok();
    match ae {
        AExpr::Column(_) | AExpr::Ternary { .. } => true,
        AExpr::Literal(value) => value.is_scalar(),
        AExpr::BinaryExpr { left, op, right } => {
            let (Some(left), Some(right)) = (dtype(*left), dtype(*right)) else {
                return false;
            };
            // Other combinations can turn out not to be supported.
            (left.is_primitive_numeric() && right.is_primitive_numeric())
                || (!op.is_arithmetic() && left == right && !left.is_nested())
                || (op.is_comparison() && left.is_decimal() && right.is_decimal())
                || ((left.is_decimal() || right.is_decimal())
                    && is_exact_decimal(ae, schema, exprs))
        },
        AExpr::Cast {
            expr,
            dtype: to,
            options,
        } => dtype(*expr).is_some_and(|from| {
            // Some casts are not supported, even if they are not strict.
            let is_supported = |dtype: &DataType| is_plain(dtype) && !dtype.is_temporal();
            keeps_all_values(&from, to)
                || (matches!(options, CastOptions::NonStrict)
                    && is_supported(&from)
                    && is_supported(to)
                    && !(from.is_string() && to.is_bool()))
        }),
        AExpr::Function {
            input, function, ..
        } => {
            let inputs: Option<Vec<_>> = input.iter().map(|e| dtype(e.node())).collect();
            let Some(inputs) = inputs else {
                return false;
            };
            let literals: Vec<_> = input
                .iter()
                .map(|e| match exprs.get(e.node()) {
                    AExpr::Literal(value) => Some(value),
                    _ => None,
                })
                .collect();
            #[cfg(feature = "is_in")]
            if let IRFunctionExpr::Boolean(IRBooleanFunction::IsIn { needle_cast, .. }) = function {
                return needle_cast.is_none()
                    && literals[1].is_some_and(|values| values.is_single_value())
                    && matches!(&inputs[1], DataType::List(inner) if **inner == inputs[0])
                    && is_plain(&inputs[0]);
            }
            let are_scalars = || literals.iter().flatten().all(|value| value.is_scalar());
            (is_simple_function(function, &inputs, &literals) && are_scalars())
                || (sees_rows && is_running_function(function, &inputs, &literals) && are_scalars())
                || fails_only_by_parameters(function, &inputs, &literals)
        },
        AExpr::Eval {
            expr,
            evaluation,
            variant,
            columns,
        } => {
            let Some(list) = dtype(*expr) else {
                return false;
            };
            let schema = variant
                .element_dtype(&list)
                .and_then(|element| eval_schema(columns, element, schema, exprs));
            schema.is_ok_and(|schema| is_simple_evaluation(*evaluation, variant, &schema, exprs))
        },
        #[cfg(feature = "dtype-struct")]
        AExpr::StructEval {
            expr, evaluation, ..
        } => {
            let Some(fields) = dtype(*expr) else {
                return false;
            };
            let mut schema = schema.clone();
            schema.insert(get_pl_structfields_name(), fields);
            (evaluation.iter()).all(|e| can_run_later(e.node(), &schema, exprs, false))
        },
        // Only in the evaluation of the above.
        #[cfg(feature = "dtype-struct")]
        AExpr::StructField(_) => true,
        _ => false,
    }
}

/// Whether an operation on decimals gives a result for all values that its columns can have.
#[cfg(feature = "dtype-decimal")]
fn is_exact_decimal(ae: &AExpr, schema: &Schema, exprs: &Arena<AExpr>) -> bool {
    /// Returns the most digits of the values, and how many of these are after the decimal point.
    fn digits(ae: &AExpr, schema: &Schema, exprs: &Arena<AExpr>) -> Option<(usize, usize)> {
        let of_dtype = |dtype: &DataType| {
            Some(match dtype {
                DataType::Decimal(precision, scale) => (*precision, *scale),
                DataType::Int8 | DataType::UInt8 => (3, 0),
                DataType::Int16 | DataType::UInt16 => (5, 0),
                DataType::Int32 | DataType::UInt32 => (10, 0),
                DataType::Int64 => (19, 0),
                DataType::UInt64 => (20, 0),
                _ => return None,
            })
        };
        let (n_digits, scale) = match ae {
            AExpr::Column(name) => of_dtype(schema.get(name)?)?,
            AExpr::Literal(value) => match value.to_any_value()? {
                AnyValue::Decimal(value, precision, scale) => {
                    (precision.min(n_digits(value.unsigned_abs())), scale)
                },
                value => (n_digits(value.extract::<i128>()?.unsigned_abs()), 0),
            },
            AExpr::Cast { expr, dtype, .. } => {
                let (n_digits, scale) = digits(exprs.get(*expr), schema, exprs)?;
                let DataType::Decimal(precision, new_scale) = dtype else {
                    return None;
                };
                // Values that do not fit raise an error or are null.
                let new = (n_digits + new_scale).checked_sub(scale)? + 1;
                (new.min(*precision), *new_scale)
            },
            AExpr::BinaryExpr { left, op, right } => {
                let (left, left_scale) = digits(exprs.get(*left), schema, exprs)?;
                let (right, right_scale) = digits(exprs.get(*right), schema, exprs)?;
                let scale = left_scale.max(right_scale);
                let n_digits = match op {
                    Operator::Plus | Operator::Minus => {
                        (left + scale - left_scale).max(right + scale - right_scale) + 1
                    },
                    // The last digits are rounded.
                    Operator::Multiply => {
                        (left + right).saturating_sub(left_scale.min(right_scale)) + 1
                    },
                    _ => return None,
                };
                (n_digits, scale)
            },
            _ => return None,
        };
        (n_digits <= polars_compute::decimal::DEC128_MAX_PREC).then_some((n_digits, scale))
    }

    fn n_digits(value: u128) -> usize {
        value.checked_ilog10().map_or(1, |n| n as usize + 1)
    }

    digits(ae, schema, exprs).is_some()
}

#[cfg(not(feature = "dtype-decimal"))]
fn is_exact_decimal(_ae: &AExpr, _schema: &Schema, _exprs: &Arena<AExpr>) -> bool {
    false
}

/// The number of operations of a simple expression, or `None` if it can take much longer than
/// reading its columns.
fn cheap_operations(node: Node, schema: &Schema, exprs: &Arena<AExpr>) -> Option<usize> {
    let ctx = ToFieldContext::new(exprs, schema);
    // Other than strings, and lists in `is_in`.
    let is_plain = |node: Node| {
        let dtype = exprs.get(node).to_dtype(&ctx);
        dtype.is_ok_and(|dtype| {
            let dtype = dtype.materialize_unknown(true);
            dtype.is_ok_and(|dtype| {
                dtype.is_primitive_numeric()
                    || dtype.is_decimal()
                    || dtype.is_bool()
                    || dtype.is_temporal()
            })
        })
    };
    let mut n_operations = 0;
    for (_, ae) in exprs.iter(node) {
        let is_cheap = match ae {
            AExpr::Column(_) | AExpr::Literal(_) => continue,
            AExpr::BinaryExpr { left, right, .. } => is_plain(*left) && is_plain(*right),
            AExpr::Cast { expr, .. } => is_plain(*expr),
            AExpr::Ternary { .. } => true,
            AExpr::Function {
                input, function, ..
            } => {
                (input.iter().all(|e| is_plain(e.node())))
                    && match function {
                        IRFunctionExpr::Boolean(_) | IRFunctionExpr::FillNull => true,
                        #[cfg(feature = "abs")]
                        IRFunctionExpr::Abs => true,
                        #[cfg(feature = "round_series")]
                        IRFunctionExpr::Floor
                        | IRFunctionExpr::Ceil
                        | IRFunctionExpr::Clip { .. }
                        | IRFunctionExpr::Round { .. }
                        | IRFunctionExpr::Truncate { .. } => true,
                        #[cfg(feature = "sign")]
                        IRFunctionExpr::Sign => true,
                        IRFunctionExpr::Negate
                        | IRFunctionExpr::Pow(IRPowFunction::Sqrt)
                        | IRFunctionExpr::ToPhysical => true,
                        _ => false,
                    }
            },
            _ => false,
        };
        if !is_cheap {
            return None;
        }
        n_operations += 1;
    }
    Some(n_operations)
}

/// Whether every value of a type can be cast to the other type, if only approximately, so that a
/// strict cast cannot fail either.
fn keeps_all_values(from: &DataType, to: &DataType) -> bool {
    if from.is_integer() && to.is_integer() {
        let grows = to.byte_width() > from.byte_width();
        return match (from.is_signed_integer(), to.is_signed_integer()) {
            (false, true) => grows,
            (from_signed, to_signed) => {
                from_signed == to_signed && (grows || to.byte_width() == from.byte_width())
            },
        };
    }
    match to {
        DataType::Float32 | DataType::Float64 => {
            from.is_primitive_numeric() || from.is_decimal() || from.is_bool()
        },
        DataType::Decimal(precision, scale) => {
            // The most digits before the decimal point.
            let n_digits = match from {
                DataType::Decimal(precision, from_scale) if from_scale <= scale => {
                    precision - from_scale
                },
                DataType::Int8 | DataType::UInt8 => 3,
                DataType::Int16 | DataType::UInt16 => 5,
                DataType::Int32 | DataType::UInt32 => 10,
                DataType::Int64 | DataType::UInt64 => 20,
                _ => return false,
            };
            n_digits <= precision - scale
        },
        DataType::String => from.is_primitive_numeric() || from.is_bool() || from.is_string(),
        DataType::Binary => from.is_string() || from.is_binary(),
        _ => from.is_bool() && to.is_integer(),
    }
}

/// Whether this is a number, boolean, string, date or time.
pub(super) fn is_plain(dtype: &DataType) -> bool {
    dtype.is_primitive_numeric()
        || dtype.is_bool()
        || dtype.is_string()
        || matches!(dtype, DataType::Date | DataType::Time)
        || matches!(dtype, DataType::Datetime(_, _) | DataType::Duration(_))
}

/// Gets the dtypes of the inputs, and the values of those that are literals.
pub(super) fn is_simple_function(
    function: &IRFunctionExpr,
    inputs: &[DataType],
    literals: &[Option<&LiteralValue>],
) -> bool {
    match function {
        IRFunctionExpr::FillNull => is_plain(&inputs[0]) && inputs[0] == inputs[1],
        #[cfg(feature = "abs")]
        IRFunctionExpr::Abs => inputs[0].is_primitive_numeric(),
        #[cfg(feature = "round_series")]
        IRFunctionExpr::Floor | IRFunctionExpr::Ceil => inputs[0].is_primitive_numeric(),
        #[cfg(feature = "round_series")]
        IRFunctionExpr::Round { .. } | IRFunctionExpr::Truncate { .. } => {
            inputs[0].is_primitive_numeric()
        },
        #[cfg(feature = "round_series")]
        IRFunctionExpr::RoundSF { digits } => *digits >= 1 && inputs[0].is_primitive_numeric(),
        #[cfg(feature = "round_series")]
        IRFunctionExpr::Clip { .. } => {
            // The bounds must not need a cast that can fail.
            let has_type = |(dtype, value): (&DataType, &Option<&LiteralValue>)| {
                *dtype == inputs[0]
                    || value.is_some_and(|value| {
                        value.is_null()
                            || (value.to_any_value())
                                .is_some_and(|value| value.strict_cast(&inputs[0]).is_some())
                    })
            };
            inputs[0].is_primitive_numeric() && inputs.iter().zip(literals).all(has_type)
        },
        #[cfg(feature = "sign")]
        IRFunctionExpr::Sign => inputs[0].is_primitive_numeric(),
        IRFunctionExpr::Negate => inputs[0].is_signed_integer() || inputs[0].is_float(),
        IRFunctionExpr::Pow(IRPowFunction::Sqrt | IRPowFunction::Cbrt) => {
            inputs[0].is_primitive_numeric()
        },
        IRFunctionExpr::Pow(IRPowFunction::Generic) => {
            // An integer can only be raised to a power that is not negative.
            inputs.iter().all(|dtype| dtype.is_primitive_numeric())
                && (inputs.iter().any(|dtype| dtype.is_float())
                    || matches!(
                        inputs[1],
                        DataType::UInt8 | DataType::UInt16 | DataType::UInt32
                    )
                    || literals[1].is_some_and(|value| {
                        (value.extract_i64()).is_ok_and(|value| u32::try_from(value).is_ok())
                    }))
        },
        #[cfg(feature = "trigonometry")]
        IRFunctionExpr::Trigonometry(_) | IRFunctionExpr::Atan2 => {
            inputs.iter().all(|dtype| dtype.is_primitive_numeric())
        },
        #[cfg(feature = "log")]
        IRFunctionExpr::Log
        | IRFunctionExpr::Log1p
        | IRFunctionExpr::Exp
        | IRFunctionExpr::Erf
        | IRFunctionExpr::Erfc
        | IRFunctionExpr::XLogY { .. } => inputs.iter().all(|dtype| dtype.is_primitive_numeric()),
        #[cfg(feature = "bitwise")]
        IRFunctionExpr::Bitwise(f) => {
            use IRBitwiseFunction as F;
            match f {
                F::CountOnes
                | F::CountZeros
                | F::LeadingOnes
                | F::LeadingZeros
                | F::TrailingOnes
                | F::TrailingZeros => inputs[0].is_integer() || inputs[0].is_bool(),
                F::And | F::Or | F::Xor => false,
            }
        },
        IRFunctionExpr::MaxHorizontal
        | IRFunctionExpr::MinHorizontal
        | IRFunctionExpr::SumHorizontal { .. }
        | IRFunctionExpr::MeanHorizontal { .. } => {
            inputs.iter().all(|dtype| dtype.is_primitive_numeric())
        },
        IRFunctionExpr::Coalesce => {
            is_plain(&inputs[0]) && inputs.iter().all(|dtype| *dtype == inputs[0])
        },
        IRFunctionExpr::ToPhysical => is_plain(&inputs[0]),
        #[cfg(feature = "row_hash")]
        IRFunctionExpr::Hash(_) => is_plain(&inputs[0]),
        IRFunctionExpr::Boolean(f) => {
            use IRBooleanFunction as F;
            match f {
                F::IsNull | F::IsNotNull => true,
                F::IsNan | F::IsNotNan | F::IsFinite | F::IsInfinite => inputs[0].is_float(),
                F::Not | F::AllHorizontal | F::AnyHorizontal => {
                    inputs.iter().all(|dtype| dtype.is_bool())
                },
                #[cfg(feature = "is_close")]
                F::IsClose {
                    abs_tol, rel_tol, ..
                } => {
                    abs_tol.0 >= 0.0
                        && (0.0..1.0).contains(&rel_tol.0)
                        && inputs.iter().all(|dtype| dtype.is_primitive_numeric())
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
            let text = |i: usize| literals[i].and_then(|value| value.extract_str());
            let number = |i: usize| literals[i].and_then(|value| value.extract_i64().ok());
            let is_pattern = |i: usize, literal: bool| {
                text(i).is_some_and(|text| literal || compile_regex(text).is_ok())
            };
            if !inputs[0].is_string() {
                return false;
            }
            match f {
                F::Uppercase
                | F::Lowercase
                | F::LenBytes
                | F::LenChars
                | F::StartsWith
                | F::EndsWith => inputs.iter().all(|dtype| dtype.is_string()),
                #[cfg(feature = "concat_str")]
                F::ConcatHorizontal { .. } => inputs.iter().all(|dtype| dtype.is_string()),
                #[cfg(feature = "regex")]
                F::Contains { literal, .. } => is_pattern(1, *literal),
                #[cfg(feature = "regex")]
                F::Replace { n: 1 | -1, literal } => is_pattern(1, *literal) && text(2).is_some(),
                F::StripChars
                | F::StripCharsStart
                | F::StripCharsEnd
                | F::StripPrefix
                | F::StripSuffix => {
                    matches!(inputs[1], DataType::String | DataType::Null) && literals[1].is_some()
                },
                F::Slice => {
                    let has_length = number(2).is_some_and(|length| length >= 0);
                    number(1).is_some()
                        && (has_length || literals[2].is_some_and(|length| length.is_null()))
                },
                F::Head | F::Tail => number(1).is_some(),
                #[cfg(feature = "string_reverse")]
                F::Reverse => true,
                #[cfg(feature = "string_normalize")]
                F::Normalize { .. } => true,
                #[cfg(feature = "string_encoding")]
                F::HexEncode | F::Base64Encode => true,
                #[cfg(feature = "regex")]
                F::EscapeRegex => true,
                #[cfg(feature = "regex")]
                F::Find { literal, .. } => is_pattern(1, *literal),
                #[cfg(feature = "regex")]
                F::CountMatches(literal) => is_pattern(1, *literal),
                _ => false,
            }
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
                F::Millennium | F::Century | F::IsLeapYear | F::IsoYear => {
                    matches!(inputs, [DataType::Date | DataType::Datetime(_, None)])
                },
                F::Hour | F::Minute | F::Second | F::Date => {
                    matches!(inputs, [DataType::Datetime(_, _)])
                },
                F::Millisecond | F::Microsecond | F::Nanosecond => {
                    matches!(inputs, [DataType::Datetime(_, None)])
                },
                F::TotalDays { .. }
                | F::TotalHours { .. }
                | F::TotalMinutes { .. }
                | F::TotalSeconds { .. }
                | F::TotalMilliseconds { .. }
                | F::TotalMicroseconds { .. }
                | F::TotalNanoseconds { .. } => matches!(inputs, [DataType::Duration(_)]),
                _ => false,
            }
        },
        _ => false,
    }
}

/// Whether this computes each value from the rows up to there, or a few after that, in the way
/// that [`can_run_later`] describes. Gets the same as [`is_simple_function`].
fn is_running_function(
    function: &IRFunctionExpr,
    inputs: &[DataType],
    literals: &[Option<&LiteralValue>],
) -> bool {
    let is_number = inputs[0].is_primitive_numeric();
    let has_offset = || literals[1].is_some_and(|value| value.extract_i64().is_ok());
    match function {
        #[cfg(feature = "cum_agg")]
        IRFunctionExpr::CumCount { reverse: false } => is_plain(&inputs[0]),
        #[cfg(feature = "cum_agg")]
        IRFunctionExpr::CumSum { reverse: false }
        | IRFunctionExpr::CumProd { reverse: false }
        | IRFunctionExpr::CumMin { reverse: false }
        | IRFunctionExpr::CumMax { reverse: false } => is_number,
        IRFunctionExpr::Shift => is_plain(&inputs[0]) && has_offset(),
        #[cfg(feature = "diff")]
        IRFunctionExpr::Diff(NullBehavior::Ignore) => is_number && has_offset(),
        IRFunctionExpr::FillNullWithStrategy(
            FillNullStrategy::Forward(_) | FillNullStrategy::Backward(_),
        ) => is_plain(&inputs[0]),
        #[cfg(feature = "interpolate")]
        IRFunctionExpr::Interpolate(_) => is_number,
        #[cfg(feature = "ewma")]
        IRFunctionExpr::EwmMean { .. }
        | IRFunctionExpr::EwmSum { .. }
        | IRFunctionExpr::EwmStd { .. }
        | IRFunctionExpr::EwmVar { .. } => inputs[0].is_float(),
        #[cfg(feature = "rolling_window")]
        IRFunctionExpr::RollingExpr { function, options } => {
            use IRRollingFunction as F;
            let is_known = match function {
                F::Min | F::Max | F::Mean | F::Sum => true,
                F::Quantile | F::Var | F::Std | F::Rank => true,
                #[cfg(feature = "moment")]
                F::Skew | F::Kurtosis => true,
                #[cfg(feature = "cov")]
                F::CorrCov { .. } => inputs.iter().all(DataType::is_primitive_numeric),
                _ => false,
            };
            let has_valid_parameters = match &options.fn_params {
                Some(RollingFnParams::Quantile(params)) => (0.0..=1.0).contains(&params.prob),
                // Seeded random ranks depend on the rows before.
                Some(RollingFnParams::Rank { method, .. }) => {
                    !matches!(method, RollingRankMethod::Random)
                },
                _ => true,
            };
            is_number
                && is_known
                && options.weights.is_none()
                && (1..=1 << 16).contains(&options.window_size)
                && options.min_samples <= options.window_size
                && has_valid_parameters
        },
        #[cfg(feature = "rle")]
        IRFunctionExpr::RLEID => is_plain(&inputs[0]),
        #[cfg(feature = "peaks")]
        IRFunctionExpr::PeakMin | IRFunctionExpr::PeakMax => is_number,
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
    /// See [`DerivedFrame::optimized_plan`].
    optimized: OnceLock<Option<IRPlan>>,
    /// Whether all columns were there from the start, so that `plan` does not tell where they come
    /// from.
    is_table: bool,
    /// If set, these are the rows of the plan in another order, see
    /// [`LazyFrame::in_order_of_groups`].
    order: Option<Arc<RowOrder>>,
    /// If set, these are some of the rows of another [`DerivedFrame`], see [`LazyFrame::part`].
    part_of: Option<(Arc<dyn AnonymousScan>, Range<usize>)>,
    /// Set if the plan runs for the rows that are read, and not for all rows, see
    /// [`LazyFrame::in_parts`]. This is how often other rows were read than the next ones.
    n_jumps: Option<AtomicUsize>,
    /// If set, Polars gathers the rows instead of leaving them where the plan has them. These are
    /// the lengths of the chunks that it makes: one for each group.
    gathered: Option<Arc<[usize]>>,
    /// The flags that the columns have in each of these groups. Those that are not flagged as sorted
    /// are left out. For some columns this is only known once they are read.
    sorted: Arc<PlHashMap<PlSmallStr, OnceLock<IsSorted>>>,
    schema: SchemaRef,
    contents: Mutex<DerivedColumns>,
    window: Mutex<Window>,
}

/// Rows of a [`DerivedFrame`] that are in memory for the part that was used last, see
/// [`LazyFrame::part`].
#[derive(Default)]
struct Window {
    rows: Range<usize>,
    columns: PlHashMap<PlSmallStr, Column>,
    last_part: Range<usize>,
}

#[derive(Default)]
struct DerivedColumns {
    height: Option<usize>,
    /// How often the plan ran to compute columns.
    n_runs: usize,
    /// Small results, or those that cannot be compressed.
    columns: PlHashMap<PlSmallStr, Column>,
    /// Set once a result is large. Then `columns` is not used.
    table: Option<CompressedTable>,
}

const DERIVED: &str = "DERIVED DATAFRAME";

fn derived<'a>(
    options: &AnonymousScanOptions,
    function: &'a Arc<dyn AnonymousScan>,
) -> Option<&'a DerivedFrame> {
    // Not all implementations support `as_any`.
    (options.fmt_str == DERIVED).then(|| function.as_any().downcast_ref())?
}

/// The [`DerivedFrame`] that a scan reads, and which of its rows if it does not read all of them.
fn derived_rows(node: Node, ir: &Arena<IR>) -> Option<(&DerivedFrame, Option<Slice>)> {
    let IR::Scan {
        scan_type,
        unified_scan_args,
        ..
    } = ir.get(node)
    else {
        return None;
    };
    let FileScanIR::Anonymous { options, function } = scan_type.as_ref() else {
        return None;
    };
    let derived = derived(options, function)?;
    Some((derived, unified_scan_args.pre_slice))
}

fn scan_derived(derived: Arc<dyn AnonymousScan>, schema: SchemaRef) -> PolarsResult<LazyFrame> {
    let args = ScanArgsAnonymous {
        schema: Some(schema),
        name: DERIVED,
        ..Default::default()
    };
    LazyFrame::anonymous_scan(derived, args)
}

/// Returns a plan that reads a table.
fn scan_table(table: CompressedTable) -> PolarsResult<LazyFrame> {
    let schema: SchemaRef = Arc::new(table.schema());
    let contents = DerivedColumns {
        height: Some(table.height()),
        table: Some(table),
        ..Default::default()
    };
    // All columns are there, so that the plan never runs. It could hold large buffers.
    let plan = DataFrame::empty_with_schema(&schema).lazy().logical_plan;
    let mut derived = DerivedFrame::new(plan, schema.clone(), contents);
    derived.is_table = true;
    scan_derived(Arc::new(derived), schema)
}

/// Rows of some columns, see [`LazyFrame::collect_compressed`].
pub enum Collected {
    Plain(DataFrame),
    Compressed(CompressedTable),
}

impl Collected {
    fn height(&self) -> usize {
        match self {
            Self::Plain(df) => df.height(),
            Self::Compressed(table) => table.height(),
        }
    }

    fn contains(&self, name: &str) -> bool {
        match self {
            Self::Plain(df) => df.schema().contains(name),
            Self::Compressed(table) => table.contains(name),
        }
    }

    /// Returns a plan that reads these rows.
    pub fn into_lazy(self) -> PolarsResult<LazyFrame> {
        match self {
            Self::Plain(df) => Ok(df.lazy()),
            Self::Compressed(table) => scan_table(table),
        }
    }

    /// Returns the first `n_rows` rows.
    fn read(self, n_rows: usize, schema: &Schema) -> PolarsResult<DataFrame> {
        match self {
            Self::Plain(df) => Ok(df.head(Some(n_rows))),
            Self::Compressed(table) => table.read(0..n_rows.min(table.height()), schema),
        }
    }

    /// The flag of a column, or `None` if it is not there.
    fn sorted_flag(&self, name: &str) -> PolarsResult<Option<IsSorted>> {
        Ok(match self {
            Self::Plain(df) => df.column(name).ok().map(|column| column.is_sorted_flag()),
            Self::Compressed(table) if !table.contains(name) => None,
            Self::Compressed(table) => Some(match table.sorted_flag(name) {
                Some(flag) => flag,
                None if !table.may_be_flagged_as_sorted(name) => IsSorted::Not,
                // The values where one block ends and the next one starts decide.
                None => {
                    let column = table.select([&PlSmallStr::from_str(name)].into_iter());
                    let df = column.read(0..table.height(), &column.schema())?;
                    df.columns()[0].is_sorted_flag()
                },
            }),
        })
    }

    /// Sets the flag of a column, if it is there.
    fn set_sorted_flag(&mut self, name: &str, sorted: IsSorted) {
        match self {
            Self::Plain(df) => {
                if let Some(i) = df.get_column_index(name) {
                    // SAFETY: the column keeps its name and length.
                    let columns = unsafe { df.columns_mut_retain_schema() };
                    columns[i].set_sorted_flag(sorted);
                }
            },
            Self::Compressed(table) => {
                if table.contains(name) {
                    table.set_sorted_flag(name, sorted);
                }
            },
        }
    }

    /// Sets the flags of the columns, given the schema. A compressed table only keeps those that tell
    /// whether a column is sorted.
    pub fn set_flags(&mut self, schema: &Schema, flags: &[Option<StatisticsFlags>]) {
        for (i, (name, flags)) in schema.iter_names().zip(flags).enumerate() {
            let Some(flags) = *flags else {
                continue;
            };
            match self {
                Self::Plain(df) => {
                    // SAFETY: the column keeps its name and length.
                    let columns = unsafe { df.columns_mut_retain_schema() };
                    columns[i].set_flags(flags);
                },
                Self::Compressed(_) => self.set_sorted_flag(name, flags.is_sorted()),
            }
        }
    }

    /// Stores those of these columns that have the same value in all rows as scalars.
    fn keep_scalars(&mut self, columns: &[MaybeScalar]) {
        for MaybeScalar { name, can_be_null } in columns {
            let is_scalar = |value: &Scalar| *can_be_null || !value.is_null();
            match self {
                Self::Plain(df) => {
                    if let Some(i) = df.get_column_index(name)
                        && !matches!(df.columns()[i], Column::Scalar(_))
                        && let Some(value) = constant_value(&df.columns()[i]).filter(is_scalar)
                    {
                        let height = df.height();
                        // SAFETY: the column keeps its name, type and length.
                        let columns = unsafe { df.columns_mut_retain_schema() };
                        columns[i] = if height == 1 {
                            // Keeps the row too, which can be a long list.
                            let s = std::mem::take(&mut columns[i]).take_materialized_series();
                            ScalarColumn::unit_scalar_from_series(s).into()
                        } else {
                            Column::new_scalar(name.clone(), value, height)
                        };
                    }
                },
                Self::Compressed(table) => {
                    if let Some(value) = table.find_constant(name).filter(is_scalar) {
                        table.set_constant(name, value);
                    }
                },
            }
        }
    }

    fn compress(self) -> CompressedTable {
        match self {
            Self::Plain(df) => {
                let mut builder = CompressedTableBuilder::default();
                // The table gets its columns from the first block.
                for start in (0..df.height().max(1)).step_by(CompressedTable::BLOCK_ROWS) {
                    builder.push(df.slice((start, CompressedTable::BLOCK_ROWS)));
                }
                let mut table = builder.finish();
                for column in df.columns() {
                    table.set_sorted_flag(column.name(), column.is_sorted_flag());
                    if let Some(lengths) = chunk_lengths(column) {
                        table.set_chunk_lengths(column.name(), lengths);
                    }
                    if let Column::Scalar(column) = column
                        && !column.is_empty()
                    {
                        table.set_constant(column.name(), column.scalar().clone());
                    }
                }
                table
            },
            Self::Compressed(table) => table,
        }
    }
}

/// Results that take less memory than this are not compressed. `PEREG_COMPRESS_MIN_MB`.
pub(super) fn min_compressed_bytes() -> usize {
    match polars_core::error::env_var("POLARS_MEMORY_COMPRESSION").as_deref() {
        Ok("always") => return 0,
        Ok("never") => return usize::MAX,
        _ => {},
    }
    let mb = match std::env::var("PEREG_COMPRESS_MIN_MB") {
        Ok(mb) => mb
            .parse::<f64>()
            .unwrap_or_else(|_| panic!("invalid value for PEREG_COMPRESS_MIN_MB: {mb}")),
        Err(_) => 16.0,
    };
    (mb * 1024.0 * 1024.0) as usize
}

/// Collects a result, compressed if it is large. The rows are the same as those that `collect`
/// returns.
fn collect_stored(
    ldf: LazyFrame,
    schema: &Schema,
    can_stream: bool,
    min_compressed_bytes: usize,
) -> PolarsResult<Collected> {
    let plan = ldf.deferred_ir()?;
    let (ir, exprs) = (&plan.lp_arena, &plan.expr_arena);
    let chunks = chunks(plan.lp_top, ir, exprs);
    let sorted: Vec<(PlSmallStr, IsSorted)> = schema
        .iter_names()
        .filter_map(|name| Some((name.clone(), sorted_flag(plan.lp_top, name, ir, exprs)?)))
        .collect();
    let scalars = scalar_columns(&plan, schema);
    let height = chunks.values().next().map(|lengths| lengths.iter().sum());
    let is_early = is_worth_compressing_early(&plan, schema, height, min_compressed_bytes);
    drop(plan);
    let mut collector = Collector::new(min_compressed_bytes);
    if is_early {
        collector = collector.compress_early(schema);
    }
    let mut rows = match run_and_store(ldf, schema, can_stream, collector)? {
        Collected::Compressed(mut table) => {
            // The next operation adds to the memory that is in use now.
            release_unused_memory();
            for (name, lengths) in chunks {
                if table.contains(&name) && lengths.iter().sum::<usize>() == table.height() {
                    table.set_chunk_lengths(&name, lengths);
                }
            }
            Collected::Compressed(table)
        },
        Collected::Plain(df) => Collected::Plain(match_all_chunks(df, &chunks)?),
    };
    for (name, sorted) in sorted {
        rows.set_sorted_flag(&name, sorted);
    }
    rows.keep_scalars(&scalars);
    Ok(rows)
}

/// See [`Collector::compress_early`]. `height` is that of the result, if it is known.
fn is_worth_compressing_early(
    plan: &IRPlan,
    schema: &Schema,
    height: Option<usize>,
    min_compressed_bytes: usize,
) -> bool {
    let is_text = |dtype: &DataType| matches!(dtype, DataType::String | DataType::Binary);
    if let Some(height) = height {
        let row_bytes: f64 = schema.iter_values().map(width).sum();
        if height as f64 * row_bytes >= min_compressed_bytes as f64 {
            return true;
        }
        if !schema.iter_values().any(is_text) {
            return false;
        }
    }
    is_slow(plan.lp_top, &plan.lp_arena)
}

/// Whether the rows take much longer to compute than to compress.
fn is_slow(node: Node, ir: &Arena<IR>) -> bool {
    match ir.get(node) {
        IR::GroupBy { .. } | IR::Distinct { .. } | IR::Join { .. } | IR::Sort { .. } => true,
        IR::Select { input, .. }
        | IR::HStack { input, .. }
        | IR::Filter { input, .. }
        | IR::Slice { input, .. }
        | IR::SimpleProjection { input, .. } => is_slow(*input, ir),
        IR::MapFunction { input, .. } => is_slow(*input, ir),
        _ => false,
    }
}

/// A column that the in-memory engine has as a scalar if all of its values are equal.
struct MaybeScalar {
    name: PlSmallStr,
    /// Whether this also holds for null, which joins give for rows without a match.
    can_be_null: bool,
}

/// The columns that the in-memory engine can have as scalars, see [`is_scalar_column`].
fn scalar_columns(plan: &IRPlan, schema: &Schema) -> Vec<MaybeScalar> {
    let is_scalar = |name| is_scalar_column(plan.lp_top, name, &plan.lp_arena, &plan.expr_arena);
    let columns = schema.iter_names().filter_map(|name| {
        let can_be_null = match is_scalar(name) {
            Some(true) => true,
            Some(false) => return None,
            None => false,
        };
        let name = name.clone();
        Some(MaybeScalar { name, can_be_null })
    });
    columns.collect()
}

fn match_all_chunks(
    df: DataFrame,
    chunks: &PlHashMap<PlSmallStr, Arc<[usize]>>,
) -> PolarsResult<DataFrame> {
    let height = df.height();
    let columns = df.into_columns().into_iter();
    let columns = columns.map(|c| match chunks.get(c.name()) {
        Some(lengths) => {
            let s = with_chunk_lengths(c.take_materialized_series(), lengths)?;
            Ok(s.into_column())
        },
        None => Ok(c),
    });
    let columns = columns.collect::<PolarsResult<_>>()?;
    DataFrame::new(height, columns)
}

fn can_compress(schema: &Schema) -> bool {
    // Encoded rows (`BinaryOffset`) only leave the engine in tests.
    let mut dtypes = schema.iter_values();
    dtypes.all(|dtype| !dtype.contains_objects() && *dtype != DataType::BinaryOffset)
}

fn run_and_store(
    ldf: LazyFrame,
    schema: &Schema,
    can_stream: bool,
    collector: Collector,
) -> PolarsResult<Collected> {
    // Also while the parts of the result are put together.
    let _peak = PeakGuard::new();
    let can_compress = can_compress(schema);
    if !can_compress || !can_stream {
        let df = ldf.collect()?;
        let is_small = df.estimated_size(false) < collector.min_compressed_bytes;
        let rows = Collected::Plain(df);
        return Ok(if !can_compress || is_small {
            rows
        } else {
            Collected::Compressed(rows.compress())
        });
    }

    let collector = Arc::new(Mutex::new(Some(collector)));
    let callback = {
        let collector = collector.clone();
        PlanCallback::new(move |df: DataFrame| {
            collector.lock().unwrap().as_mut().unwrap().push(df);
            Ok(false)
        })
    };
    // A few rows of nested types can take much memory, so the builder makes blocks of those.
    let is_nested = schema.iter_values().any(|dtype| dtype.is_nested());
    let batch_rows = if is_nested {
        None
    } else {
        NonZeroUsize::new(CompressedTable::BLOCK_ROWS)
    };
    ldf.sink_batches(callback, true, batch_rows)?
        .collect_with_engine(Engine::Streaming)?;
    let collector = collector.lock().unwrap().take().unwrap();
    collector.finish(schema)
}

/// Collects the result of a query of the user.
struct QueryRows {
    schema: SchemaRef,
    collector: Arc<Mutex<Option<Collector>>>,
    /// Until the parts of the result are put together.
    _peak: PeakGuard,
}

impl QueryRows {
    /// Lets the engine send the result here. Returns `None` if the plan has no single result that
    /// can be compressed.
    fn replace_sink(plan: &mut IRPlan, min_bytes: usize) -> Option<Self> {
        let IR::Sink { input, payload } = plan.lp_arena.get(plan.lp_top) else {
            return None;
        };
        let schema = IR::schema(plan.lp_arena.get(*input), &plan.lp_arena).into_owned();
        if !matches!(payload, SinkTypeIR::Memory) || schema.is_empty() || !can_compress(&schema) {
            return None;
        }
        let mut collector = Collector::with_flags(min_bytes);
        if is_slow(*input, &plan.lp_arena) {
            collector = collector.compress_early(&schema);
        }
        let collector = Arc::new(Mutex::new(Some(collector)));
        let function = {
            let collector = collector.clone();
            PlanCallback::new(move |df: DataFrame| {
                collector.lock().unwrap().as_mut().unwrap().push(df);
                Ok(false)
            })
        };
        let sink = SinkTypeIR::Callback(CallbackSinkType {
            function,
            maintain_order: true,
            // The frames are those that `collect` puts together.
            chunk_size: None,
        });
        if let IR::Sink { payload, .. } = plan.lp_arena.get_mut(plan.lp_top) {
            *payload = sink;
        }
        Some(Self {
            schema,
            collector,
            _peak: PeakGuard::new(),
        })
    }

    fn finish(self) -> PolarsResult<Collected> {
        let collector = self.collector.lock().unwrap().take().unwrap();
        let mut rows = collector.finish(&self.schema)?;
        match &mut rows {
            // The next operation adds to the memory that is in use now.
            Collected::Compressed(_) => release_unused_memory(),
            Collected::Plain(df) => df.materialize_dictionary_columns(),
        }
        Ok(rows)
    }
}

/// Finds out how columns are flagged as sorted once frames are appended to each other.
#[derive(Default)]
struct SortedFlags {
    /// The rows of each column that decide about it.
    columns: Vec<Series>,
}

impl SortedFlags {
    fn push(&mut self, df: &DataFrame) {
        if df.height() == 0 {
            return;
        }
        if self.columns.is_empty() {
            let columns = df.columns().iter();
            self.columns = columns.map(ends).collect();
            return;
        }
        for (rows, column) in self.columns.iter_mut().zip(df.columns()) {
            if rows.len() > 1 && !rows.has_nulls() && rows.is_sorted_flag() == IsSorted::Not {
                continue;
            }
            rows.append(&ends(column))
                .expect("all frames have the same columns");
            *rows = ends(&std::mem::take(rows).into_column());
        }
    }

    fn finish(self) -> impl Iterator<Item = (PlSmallStr, IsSorted)> {
        let columns = self.columns.into_iter();
        let flags = columns.map(|s| (s.name().clone(), s.is_sorted_flag()));
        flags.filter(|(_, sorted)| *sorted != IsSorted::Not)
    }
}

/// Returns the first and last row, and the first and last one that are not null, flagged as
/// `column`, which has rows.
fn ends(column: &Column) -> Series {
    let rows = [
        Some(0),
        column.first_non_null(),
        column.last_non_null(),
        Some(column.len() - 1),
    ];
    let mut rows: Vec<_> = (rows.into_iter().flatten())
        .map(|row| row as IdxSize)
        .collect();
    rows.dedup();
    // SAFETY: these are rows of the column.
    let ends = unsafe { column.take_slice_unchecked(&rows) };
    let mut ends = ends.take_materialized_series();
    ends.set_sorted_flag(column.is_sorted_flag());
    ends
}

/// Whether this is a DataFrame without columns, as in `pl.select`.
fn is_without_columns(plan: &DslPlan) -> bool {
    matches!(plan, DslPlan::DataFrameScan { df, .. } if df.width() == 0)
}

/// Whether this expression makes a range with many values, and does not depend on any column. Then
/// it takes less memory to make the values one after another.
#[cfg(feature = "range")]
fn is_long_range(expr: &Expr) -> bool {
    const MIN_ROWS: f64 = (1 << 20) as f64;

    let (input, function) = match expr {
        Expr::Alias(expr, _) => return is_long_range(expr),
        Expr::Function {
            input,
            function: FunctionExpr::Range(function),
        } => (input, function),
        _ => return false,
    };
    // The type in which the arguments are compared, and the distance between two values in it.
    let (dtype, step) = match function {
        RangeFunction::IntRange { step, .. } => (DataType::Float64, *step as f64),
        RangeFunction::LinearSpace { .. } => (DataType::Float64, 1.0),
        #[cfg(feature = "dtype-date")]
        RangeFunction::DateRange {
            interval: Some(interval),
            ..
        } => {
            let dtype = DataType::Datetime(TimeUnit::Milliseconds, None);
            (dtype, interval.duration_ms() as f64)
        },
        #[cfg(feature = "dtype-datetime")]
        RangeFunction::DatetimeRange {
            interval: Some(interval),
            ..
        } => {
            let dtype = DataType::Datetime(TimeUnit::Milliseconds, None);
            (dtype, interval.duration_ms() as f64)
        },
        #[cfg(feature = "dtype-time")]
        RangeFunction::TimeRange { interval, .. } => {
            (DataType::Time, interval.duration_ns() as f64)
        },
        _ => return false,
    };
    let args = (input.iter().enumerate()).map(|(i, arg)| {
        let arg = arg.clone().cast(dtype.clone()).to_physical();
        arg.cast(DataType::Float64)
            .alias(format_pl_smallstr!("{i}"))
    });
    let args = DataFrame::empty().lazy().select(args.collect::<Vec<_>>());
    // Running the plan raises the error, if there is one.
    let Some(args) = args.collect().ok().filter(|args| args.height() == 1) else {
        return false;
    };
    let arg = |i: usize| args.columns()[i].get(0).ok()?.extract::<f64>();
    let length = match function {
        RangeFunction::LinearSpace { .. } => arg(2),
        _ => arg(1).zip(arg(0)).map(|(end, start)| (end - start) / step),
    };
    length.is_some_and(|length| length >= MIN_ROWS)
}

#[cfg(not(feature = "range"))]
fn is_long_range(_expr: &Expr) -> bool {
    false
}

/// Collects frames that follow each other. They are compressed once they take up some memory.
pub struct Collector {
    /// Smaller results are not compressed.
    min_compressed_bytes: usize,
    /// The size from which on frames are compressed as they arrive, at most `min_compressed_bytes`.
    /// If all of them turn out to be smaller, they are decompressed in the end.
    compress_from: usize,
    /// The first frames, until they are large enough.
    frames: Vec<DataFrame>,
    /// The size of all frames until it reaches `min_compressed_bytes`.
    bytes: usize,
    /// The heights of these.
    heights: Vec<usize>,
    builder: Option<CompressedTableBuilder>,
    /// To flag the result as if the frames were appended to each other.
    flags: Option<SortedFlags>,
    /// Whether this is of use for compressed results.
    has_flags: bool,
}

impl Collector {
    /// A collector for frames whose sorted flags do not matter, as they are set later.
    pub fn new(min_compressed_bytes: usize) -> Self {
        Self {
            min_compressed_bytes,
            compress_from: min_compressed_bytes,
            frames: Vec::new(),
            bytes: 0,
            heights: Vec::new(),
            builder: None,
            flags: None,
            has_flags: false,
        }
    }

    /// A collector that flags columns as sorted like appending the frames to each other does.
    pub fn with_flags(min_compressed_bytes: usize) -> Self {
        Self {
            flags: Some(SortedFlags::default()),
            has_flags: true,
            ..Self::new(min_compressed_bytes)
        }
    }

    /// Compresses the first frames too, before it is known whether the result is large enough. This
    /// is for results that are large in all likelihood, or that take much longer to compute than to
    /// decompress.
    pub fn compress_early(mut self, schema: &Schema) -> Self {
        // Blocks do not keep the flags of the values in nested types.
        if !schema.iter_values().any(|dtype| dtype.is_nested()) {
            self.compress_from = self.min_compressed_bytes / 16;
            self.flags.get_or_insert_default();
        }
        self
    }

    pub fn push(&mut self, mut df: DataFrame) {
        if let Some(flags) = &mut self.flags {
            flags.push(&df);
        }
        if self.is_small() {
            // Appending columns that are stored as codes loses the sorted flags.
            df.materialize_dictionary_columns();
            df = without_unused_bytes(df);
            self.bytes += df.estimated_size(false);
            self.heights.push(df.height());
        }
        if let Some(builder) = &mut self.builder {
            builder.push(df);
            return;
        }
        self.frames.push(df);
        // A single row would have to be decompressed as a whole for every use.
        let has_rows = || self.frames.iter().map(DataFrame::height).sum::<usize>() > 1;
        if self.bytes >= self.compress_from && has_rows() {
            let mut builder = CompressedTableBuilder::default();
            self.frames.drain(..).for_each(|df| builder.push(df));
            self.builder = Some(builder);
        }
    }

    fn is_small(&self) -> bool {
        self.bytes < self.min_compressed_bytes
    }

    pub fn finish(self, schema: &Schema) -> PolarsResult<Collected> {
        let is_small = self.is_small();
        let flags = self.flags.into_iter().flat_map(SortedFlags::finish);
        Ok(match self.builder {
            Some(builder) if is_small => {
                let df = builder.decompress()?;
                let lengths: Arc<[usize]> = self.heights.into();
                let names = schema.iter_names().cloned();
                let chunks = names.map(|name| (name, lengths.clone())).collect();
                let mut rows = Collected::Plain(match_all_chunks(df, &chunks)?);
                for (name, sorted) in flags {
                    rows.set_sorted_flag(&name, sorted);
                }
                rows
            },
            Some(builder) => {
                let mut rows = Collected::Compressed(builder.finish());
                for (name, sorted) in flags.filter(|_| self.has_flags) {
                    rows.set_sorted_flag(&name, sorted);
                }
                rows
            },
            None if self.frames.is_empty() => {
                Collected::Plain(DataFrame::empty_with_schema(schema))
            },
            None => Collected::Plain(accumulate_dataframes_vertical(self.frames)?),
        })
    }
}

/// Copies strings that are in much larger buffers, as is the case for a few rows of a file.
fn without_unused_bytes(df: DataFrame) -> DataFrame {
    let height = df.height();
    let columns = df.into_columns().into_iter().map(|column| {
        let Column::Series(series) = &column else {
            return column;
        };
        if !matches!(series.dtype(), DataType::String | DataType::Binary) {
            return column;
        }
        let mut series = column.take_materialized_series();
        let sorted = series.is_sorted_flag();
        // SAFETY: the values stay the same.
        for chunk in unsafe { series.chunks_mut() } {
            let array = chunk.as_any_mut();
            if let Some(array) = array.downcast_mut::<Utf8ViewArray>() {
                let empty = Utf8ViewArray::new_empty(array.dtype().clone());
                *array = std::mem::replace(array, empty).maybe_gc();
            } else if let Some(array) = array.downcast_mut::<BinaryViewArray>() {
                let empty = BinaryViewArray::new_empty(array.dtype().clone());
                *array = std::mem::replace(array, empty).maybe_gc();
            }
        }
        series.set_sorted_flag(sorted);
        series.into_column()
    });
    // SAFETY: only the bytes of strings are elsewhere.
    unsafe { DataFrame::new_unchecked(height, columns.collect()) }
}

impl DerivedColumns {
    fn contains(&self, name: &str) -> bool {
        match &self.table {
            Some(table) => table.contains(name),
            None => self.columns.contains_key(name),
        }
    }

    fn insert(&mut self, rows: Collected) -> PolarsResult<()> {
        match rows {
            Collected::Plain(df) if self.table.is_none() => {
                self.height = Some(df.height());
                let columns = df.into_columns().into_iter();
                self.columns.extend(columns.map(|c| (c.name().clone(), c)));
            },
            rows => {
                let mut table = rows.compress();
                self.height = Some(table.height());
                if !self.columns.is_empty() {
                    let columns = self.columns.drain().map(|(_, c)| c).collect();
                    table.extend(
                        Collected::Plain(DataFrame::new(table.height(), columns)?).compress(),
                    );
                }
                match &mut self.table {
                    Some(stored) => stored.extend(table),
                    None => self.table = Some(table),
                }
            },
        }
        Ok(())
    }

    fn select<'a>(&self, names: impl Iterator<Item = &'a PlSmallStr>) -> PolarsResult<Collected> {
        Ok(match &self.table {
            Some(table) => Collected::Compressed(table.select(names)),
            None => {
                let columns = names.map(|name| self.columns[name].clone());
                Collected::Plain(DataFrame::new(self.height.unwrap(), columns.collect())?)
            },
        })
    }
}

impl DerivedFrame {
    fn new(plan: DslPlan, schema: SchemaRef, contents: DerivedColumns) -> Self {
        Self {
            plan,
            optimized: OnceLock::new(),
            is_table: false,
            order: None,
            part_of: None,
            n_jumps: None,
            gathered: None,
            sorted: Default::default(),
            schema,
            contents: Mutex::new(contents),
            window: Default::default(),
        }
    }

    /// The plan, to look up where its columns come from.
    fn optimized_plan(&self) -> Option<&IRPlan> {
        let optimize = || LazyFrame::from(self.plan.clone()).deferred_ir().ok();
        self.optimized.get_or_init(optimize).as_ref()
    }

    /// The flags of the columns that the plan can return sorted, see `sorted`.
    fn flags_of_plan(&self) -> Arc<PlHashMap<PlSmallStr, OnceLock<IsSorted>>> {
        let Some(plan) = self.optimized_plan() else {
            return Default::default();
        };
        let (ir, exprs) = (&plan.lp_arena, &plan.expr_arena);
        let flags = self.schema.iter_names().filter_map(|name| {
            let flag = sorted_flag(plan.lp_top, name, ir, exprs);
            (flag != Some(IsSorted::Not))
                .then(|| (name.clone(), flag.map(OnceLock::from).unwrap_or_default()))
        });
        Arc::new(flags.collect())
    }

    /// Returns some rows of a part of this DataFrame, see [`LazyFrame::read_part`].
    fn read_part(
        &self,
        part: Range<usize>,
        rows: Range<usize>,
        schema: &Schema,
        copy: bool,
    ) -> PolarsResult<DataFrame> {
        let set_flag = |column: &mut Column| {
            if let Some(flag) = self.sorted.get(column.name()).and_then(|flag| flag.get()) {
                column.set_sorted_flag(*flag);
            }
        };
        let mut window = self.window.lock().unwrap();
        let is_inside = window.rows.start <= rows.start && rows.end <= window.rows.end;
        if !is_inside {
            let last = std::mem::replace(&mut window.last_part, part.clone());
            // The program can leave out some parts.
            let end = last.end.max(window.rows.end) + 4 * last.len().max(part.len());
            let is_next = last.start <= part.start && part.start <= end;
            let max_rows = if is_next {
                // It most likely needs the same columns as before.
                let is_needed =
                    |name: &PlSmallStr| schema.contains(name) || window.columns.contains_key(name);
                let needed = self.schema.iter().filter(|(name, _)| is_needed(name));
                let row_width: f64 = needed.map(|(_, dtype)| width(dtype)).sum();
                (4 * window.rows.len())
                    .clamp(MIN_WINDOW_ROWS, MAX_WINDOW_ROWS)
                    .min((MAX_WINDOW_BYTES as f64 / row_width) as usize)
            } else {
                if let Some(n_jumps) = self.n_jumps.as_ref().filter(|_| !last.is_empty()) {
                    n_jumps.fetch_add(1, Ordering::Relaxed);
                }
                0
            };
            window.rows = if part.len() <= max_rows / 4 {
                let height = self.contents.lock().unwrap().height.unwrap();
                part.start..(part.start + max_rows).min(height)
            } else if rows.len() >= part.len() / 2 {
                part
            } else {
                drop(window);
                let mut df = self.read_rows(rows, schema)?;
                // SAFETY: the columns keep their names and lengths.
                let columns = unsafe { df.columns_mut_retain_schema() };
                columns.iter_mut().for_each(set_flag);
                return Ok(df);
            };
            window.columns.clear();
        }

        let window_rows = window.rows.clone();
        let stored = schema.iter_names().map(|name| window.columns.get(name));
        let mut columns: Vec<Option<Column>> = stored.map(|column| column.cloned()).collect();
        let missing = (schema.iter().zip(&columns)).filter(|(_, column)| column.is_none());
        let missing: Schema = missing
            .map(|((name, dtype), _)| (name.clone(), dtype.clone()))
            .collect();
        drop(window);
        if !missing.is_empty() {
            // Other threads can read in the meantime.
            let new = self
                .read_rows(window_rows.clone(), &missing)?
                .into_columns();
            let mut window = self.window.lock().unwrap();
            if window.rows == window_rows {
                let named = new
                    .iter()
                    .map(|column| (column.name().clone(), column.clone()));
                window.columns.extend(named);
            }
            let mut new = new.into_iter();
            for column in columns.iter_mut().filter(|column| column.is_none()) {
                *column = new.next();
            }
        }

        let start = rows.start - window_rows.start;
        let select = |column: Column| {
            let mut column = match copy {
                true => select_rows(column, start, rows.len()),
                false => column.slice((start, rows.len())),
            };
            set_flag(&mut column);
            column
        };
        DataFrame::new(
            rows.len(),
            columns.into_iter().flatten().map(select).collect(),
        )
    }

    /// Returns some rows, in one chunk as Polars gathers them.
    fn read_rows(&self, rows: Range<usize>, schema: &Schema) -> PolarsResult<DataFrame> {
        if let Some(n_jumps) = &self.n_jumps {
            if let Some((_, stored)) = derived_frame(&self.plan) {
                return stored.read_rows(rows, schema);
            }
            if n_jumps.load(Ordering::Relaxed) <= MAX_JUMPS {
                let columns = schema.iter_names().cloned().map(column);
                let mut df = LazyFrame::from(self.plan.clone())
                    .slice((rows.start as i64, rows.len()))
                    .select(columns.collect::<Vec<_>>())
                    .with_optimizations(deferred_opt_flags(false))
                    .collect()?;
                df.rechunk_mut_par();
                return Ok(df);
            }
        }
        let mut df = match self.select(schema)? {
            Collected::Plain(df) => df.slice((rows.start, rows.len())),
            Collected::Compressed(table) => table.read(rows, schema)?,
        };
        df.rechunk_mut_par();
        Ok(df)
    }

    /// See [`sorted_flag`]. This is about some of the rows if `rows` is set.
    fn sorted_flag(&self, name: &PlSmallStr, rows: Option<Slice>) -> Option<IsSorted> {
        if let Some(lengths) = &self.gathered {
            let Some(flag) = self.sorted.get(name) else {
                return Some(IsSorted::Not);
            };
            // Polars compares the values where one group ends and the next one starts.
            let is_one_group = lengths.len() <= 1
                || rows.is_some_and(|rows| slice_chunks(lengths, &rows).len() <= 1);
            return flag.get().copied().filter(|_| is_one_group);
        }
        let contents = self.contents.lock().unwrap();
        let known = (contents.table.as_ref()).and_then(|table| table.sorted_flag(name));
        drop(contents);
        if known.is_some() || self.is_table {
            return known;
        }
        let plan = self.optimized_plan()?;
        sorted_flag(plan.lp_top, name, &plan.lp_arena, &plan.expr_arena)
    }

    /// See [`is_scalar_column`].
    fn is_scalar_column(&self, name: &PlSmallStr) -> Option<bool> {
        let contents = self.contents.lock().unwrap();
        if let Some(table) = &contents.table
            && table.contains(name)
        {
            return Some(table.constant(name).is_some());
        }
        if let Some(column) = contents.columns.get(name) {
            return Some(matches!(column, Column::Scalar(_)));
        }
        drop(contents);
        if self.is_table {
            return Some(false);
        }
        let plan = self.optimized_plan()?;
        is_scalar_column(plan.lp_top, name, &plan.lp_arena, &plan.expr_arena)
    }

    /// See [`chunks`].
    fn chunks(&self) -> PlHashMap<PlSmallStr, Arc<[usize]>> {
        if let Some(lengths) = &self.gathered {
            let names = self.schema.iter_names_cloned();
            return names.map(|name| (name, lengths.clone())).collect();
        }
        let mut output = PlHashMap::new();
        let contents = self.contents.lock().unwrap();
        for name in self.schema.iter_names() {
            let lengths = match &contents.table {
                Some(table) => table.chunk_lengths(name).cloned(),
                None => contents.columns.get(name).and_then(chunk_lengths),
            };
            output.extend(lengths.map(|lengths| (name.clone(), lengths)));
        }
        let is_complete = self.schema.iter_names().all(|name| contents.contains(name));
        drop(contents);
        if !is_complete && let Ok(computed) = LazyFrame::from(self.plan.clone()).chunks() {
            for (name, lengths) in computed {
                output.entry(name).or_insert(lengths);
            }
        }
        output
    }

    /// Returns those of the columns that the plan takes from where they are stored, in the order of
    /// the plan, and removes them from `missing`.
    fn stored_columns(&self, missing: &mut Schema) -> PolarsResult<Vec<Collected>> {
        let plan = self.optimized_plan();
        let stored = plan.and_then(|p| stored_columns(p.lp_top, &p.lp_arena, &p.expr_arena));
        let mut output = Vec::new();
        // The columns to take from each derived DataFrame, by their names there and here.
        type Names = Vec<(PlSmallStr, PlSmallStr)>;
        let mut from_derived: Vec<(Arc<dyn AnonymousScan>, Names)> = Vec::new();
        for (name, stored) in stored.unwrap_or_default() {
            if !missing.contains(&name) {
                continue;
            }
            match stored {
                Some(Stored::InMemory(column)) => {
                    let column = column.with_name(name.clone());
                    output.push(Collected::Plain(column.into_frame()));
                },
                Some(Stored::InDerived(scan, stored_name)) => {
                    let names = (stored_name, name.clone());
                    let same = |(other, _): &&mut (_, _)| Arc::ptr_eq(other, &scan);
                    match from_derived.iter_mut().find(same) {
                        Some((_, others)) => others.push(names),
                        None => from_derived.push((scan, vec![names])),
                    }
                },
                Some(Stored::InFile(sources, stored_name)) => {
                    let Some(cache) = sources.file_cache() else {
                        continue;
                    };
                    match &ColumnCache::lock(cache).columns {
                        Some(table) if table.contains(&stored_name) => {
                            let column = table.select_as(&stored_name, name.clone());
                            output.push(Collected::Compressed(column));
                        },
                        _ => continue,
                    }
                },
                None => continue,
            }
            missing.shift_remove(&name);
        }
        for (scan, names) in from_derived {
            let derived: &DerivedFrame = scan.as_any().downcast_ref().unwrap();
            let needed = names.iter().map(|(name, _)| name);
            match derived.select(&derived.schema.try_project(needed)?)? {
                Collected::Plain(df) => {
                    let columns = names.into_iter().map(|(stored_name, name)| {
                        Ok(df.column(&stored_name)?.clone().with_name(name))
                    });
                    let columns = columns.collect::<PolarsResult<_>>()?;
                    output.push(Collected::Plain(DataFrame::new(df.height(), columns)?));
                },
                Collected::Compressed(table) => {
                    let columns = names.into_iter().map(|(stored_name, name)| {
                        Collected::Compressed(table.select_as(&stored_name, name))
                    });
                    output.extend(columns);
                },
            }
        }
        Ok(output)
    }

    /// Keeps the flags of columns that are not in the order of the groups yet.
    fn find_flags(&self, rows: &Collected) -> PolarsResult<()> {
        for (name, flag) in self.sorted.iter() {
            if flag.get().is_none()
                && let Some(found) = rows.sorted_flag(name)?
            {
                // Another thread can have found the same one.
                let _ = flag.set(found);
            }
        }
        Ok(())
    }

    fn select(&self, schema: &Schema) -> PolarsResult<Collected> {
        if let Some((whole, rows)) = &self.part_of {
            let whole: &DerivedFrame = whole.as_any().downcast_ref().unwrap();
            let df = whole.read_part(rows.clone(), rows.clone(), schema, false)?;
            return Ok(Collected::Plain(df));
        }
        let run = |exprs: Vec<Expr>| {
            LazyFrame::from(self.plan.clone())
                .select(exprs)
                .with_optimizations(deferred_opt_flags(false))
        };
        let mut contents = self.contents.lock().unwrap();
        let missing_in = |schema: &Schema, contents: &DerivedColumns| -> Schema {
            let missing = schema.iter().filter(|(name, _)| !contents.contains(name));
            missing
                .map(|(name, dtype)| (name.clone(), dtype.clone()))
                .collect()
        };
        let mut missing = missing_in(schema, &contents);
        if !missing.is_empty() {
            contents.n_runs += 1;
            let others = missing_in(&self.schema, &contents);
            let n_wanted = self.schema.len() - others.len() + missing.len();
            if contents.n_runs > MAX_RUNS_FOR_ANY_COLUMNS
                || (contents.n_runs > MAX_RUNS_FOR_MOST_COLUMNS && 4 * n_wanted > self.schema.len())
            {
                let plan = LazyFrame::from(self.plan.clone());
                if plan.height_if_cheap()?.is_none() {
                    // One more run for each of the other columns could take long.
                    missing = others;
                }
            }
            if let Some(order) = &self.order {
                for rows in self.stored_columns(&mut missing)? {
                    self.find_flags(&rows)?;
                    contents.insert(in_order(rows, order)?)?;
                }
            }
            let ldf = run(missing.iter_names().cloned().map(column).collect());
            let can_stream = matches!(engine_for(&ldf)?, Some((Engine::Streaming, _)));
            if !missing.is_empty() {
                let mut rows = collect_stored(ldf, &missing, can_stream, min_compressed_bytes())?;
                if let Some(order) = &self.order {
                    self.find_flags(&rows)?;
                    rows = in_order(rows, order)?;
                }
                contents.insert(rows)?;
            }
        }
        if contents.height.is_none() {
            contents.height = Some(LazyFrame::from(self.plan.clone()).count_rows()?);
        }
        contents.select(schema.iter_names())
    }
}

/// Puts rows in another order. The result needs hardly any memory if they are compressed.
fn in_order(rows: Collected, order: &Arc<RowOrder>) -> PolarsResult<Collected> {
    let table = match rows {
        Collected::Plain(df)
            if df.estimated_size(false) < min_compressed_bytes() || !can_compress(df.schema()) =>
        {
            let rows = IdxCa::from_vec(PlSmallStr::EMPTY, order.rows());
            return Ok(Collected::Plain(df.take(&rows)?));
        },
        rows => rows.compress(),
    };
    let (ordered, others): (Vec<_>, Vec<_>) =
        (table.names().cloned()).partition(|name| table.can_be_ordered(name));
    let mut output = table.select(ordered.iter()).in_order(order);
    if !others.is_empty() {
        // These have to be copied.
        let others = scan_table(table.select(others.iter()))?;
        let others = others.gather_rows(&order.rows(), table.height(), 0)?;
        output.extend(others.compress());
    }
    Ok(Collected::Compressed(output))
}

impl AnonymousScan for DerivedFrame {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn scan(&self, args: AnonymousScanArgs) -> PolarsResult<DataFrame> {
        let schema = args.output_schema.as_ref().unwrap_or(&self.schema);
        let n_rows = args.n_rows.unwrap_or(usize::MAX);
        self.select(schema)?.read(n_rows, schema)
    }

    fn contents(&self) -> Option<PolarsResult<DataFrame>> {
        let rows = self.select(&self.schema);
        Some(rows.and_then(|rows| rows.read(usize::MAX, &self.schema)))
    }

    fn allows_offset_pushdown(&self) -> bool {
        true
    }

    fn allows_projection_pushdown(&self) -> bool {
        true
    }

    fn is_stored(&self) -> bool {
        true
    }
}

/// The columns of pinned files that are kept in memory.
///
/// Reading a column for every operation would be slow. Without deferral, every column is decoded
/// once. So columns are read from the file until that much was decoded, and kept from then on if
/// most of what an operation needs was read before.
#[derive(Default)]
struct ColumnCache {
    disabled: bool,
    /// The bytes that were read of each column.
    bytes_read: PlHashMap<PlSmallStr, u64>,
    columns: Option<CompressedTable>,
    /// The number of rows of each record batch if this is an IPC file.
    #[cfg(feature = "ipc")]
    record_batches: Option<Arc<[usize]>>,
}

impl ColumnCache {
    fn lock(cache: &FileCache) -> MutexGuard<'_, Self> {
        cache
            .get_or_init(|| Box::new(Mutex::new(Self::default())))
            .downcast_ref::<Mutex<Self>>()
            .unwrap()
            .lock()
            .unwrap()
    }
}

/// Leaves out the rows of deferred DataFrames that are not needed. The optimizer does not push slices
/// down if an operation sees the order of the rows.
fn slice_derived_scans(plan: &mut IRPlan) {
    let nodes: Vec<Node> = plan
        .lp_arena
        .iter(plan.lp_top)
        .map(|(node, _)| node)
        .collect();
    for node in nodes {
        let IR::Slice { input, slice } = plan.lp_arena.get(node) else {
            continue;
        };
        if !matches!(derived_rows(*input, &plan.lp_arena), Some((_, None))) {
            continue;
        }
        let slice = *slice;
        // Other nodes can read the same scan.
        let mut scan = plan.lp_arena.get(*input).clone();
        if let IR::Scan {
            predicate: None,
            unified_scan_args,
            ..
        } = &mut scan
        {
            unified_scan_args.pre_slice = Some(slice);
            plan.lp_arena.replace(node, scan);
        }
    }
}

/// Replaces the scans of deferred DataFrames whose columns are in memory, and loads those that
/// it pays to keep.
pub(super) fn use_stored_columns(plan: &mut IRPlan) -> PolarsResult<()> {
    slice_derived_scans(plan);
    let scans: Vec<Node> = plan
        .lp_arena
        .iter(plan.lp_top)
        .filter(|(_, ir)| matches!(ir, IR::Scan { .. }))
        .map(|(node, _)| node)
        .collect();
    let rounds = (plan.lp_arena.iter(plan.lp_top)).any(|(_, node)| match node {
        IR::Select { expr: exprs, .. } | IR::HStack { exprs, .. } => {
            (exprs.iter()).any(|e| has_aexpr(e.node(), &plan.expr_arena, adds_floats))
        },
        IR::GroupBy { aggs, options, .. } if options.in_memory.is_some() => {
            (aggs.iter()).any(|e| has_aexpr(e.node(), &plan.expr_arena, adds_floats))
        },
        _ => false,
    });
    for node in scans {
        if rounds
            && let IR::Scan {
                sources,
                maintain_order,
                ..
            } = plan.lp_arena.get_mut(node)
            && sources.is_pinned()
        {
            // The rows of a DataFrame are always read in order. Otherwise the last digits would
            // differ from one run to the next.
            *maintain_order = true;
        }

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
            _ => {
                if let Some(cache) = sources.file_cache().cloned() {
                    use_cached_columns(node, &cache, plan)?;
                }
            },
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
    let IR::Scan {
        output_schema,
        unified_scan_args,
        ..
    } = plan.lp_arena.get(node)
    else {
        unreachable!()
    };
    let output_schema = output_schema.as_ref().unwrap_or(&derived.schema).clone();
    let mut rows = derived.select(&output_schema)?;
    for name in derived.sorted.keys() {
        // Other rows than these can have no flag.
        if let Some(flag) = derived.sorted_flag(name, unified_scan_args.pre_slice) {
            rows.set_sorted_flag(name, flag);
        }
    }
    replace_scan(node, rows, output_schema, plan);
    Ok(())
}

/// Replaces a scan by its rows in memory, which have the columns of the scan and those of its
/// predicate.
fn replace_scan(node: Node, rows: Collected, schema: SchemaRef, plan: &mut IRPlan) {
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
    let has_other_columns = schema.len() > output_schema.len();

    let height = match &rows {
        Collected::Plain(df) => df.height(),
        Collected::Compressed(table) => table.height(),
    };
    let slice = match &unified_scan_args.pre_slice {
        Some(slice) => slice.resolve(height),
        None => 0..height,
    };
    let mut ir = match rows {
        Collected::Compressed(table) if !slice.is_empty() => CompressedScan {
            table,
            rows: slice,
            schema,
        }
        .into_ir(),
        rows => {
            let df = match rows {
                Collected::Plain(df) => df.slice((slice.start, slice.len())),
                Collected::Compressed(_) => DataFrame::empty_with_schema(&schema),
            };
            IR::DataFrameScan {
                schema: df.schema().clone(),
                df: Arc::new(df),
                output_schema: None,
            }
        },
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

fn use_cached_columns(node: Node, cache: &FileCache, plan: &mut IRPlan) -> PolarsResult<()> {
    let IR::Scan {
        sources,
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
    let Some(chunks) = chunks_of_files(sources, scan_type) else {
        return Ok(());
    };
    let num_rows: usize = chunks.iter().sum();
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

    let mut cache = ColumnCache::lock(cache);
    if cache.disabled {
        return Ok(());
    }
    let is_stored = |name: &PlSmallStr| cache.columns.as_ref().is_some_and(|c| c.contains(name));
    let missing: Vec<PlSmallStr> = needed
        .iter()
        .filter(|name| !is_stored(name))
        .cloned()
        .collect();
    if !missing.is_empty() {
        let rows = match &unified_scan_args.pre_slice {
            Some(slice) => slice.resolve(num_rows),
            None => 0..num_rows,
        };
        let mut bytes_total = 0;
        let mut bytes_needed: PlHashMap<PlSmallStr, u64> = PlHashMap::new();
        let mut first_row = 0;
        let mut add_column = |name: &str, bytes: u64, n_rows: usize, first_row: usize| {
            let last_row = first_row + n_rows;
            let n_read = (rows.end.min(last_row)).saturating_sub(rows.start.max(first_row));
            bytes_total += bytes;
            if n_read > 0 && needed.contains(name) {
                *bytes_needed.entry(name.into()).or_default() +=
                    (bytes as f64 * n_read as f64 / n_rows as f64) as u64;
            }
        };
        match scan_type.as_ref() {
            #[cfg(feature = "parquet")]
            FileScanIR::Parquet {
                metadata_per_source,
                ..
            } => {
                let metadata = metadata_per_source.resolved_metadata().iter();
                for row_group in metadata.flat_map(|metadata| &metadata.row_groups) {
                    let n_rows = row_group.num_rows();
                    for column in row_group.parquet_columns() {
                        let bytes = column.uncompressed_size()?.max(0) as u64;
                        let name = column.descriptor().path_in_schema[0].as_str();
                        add_column(name, bytes, n_rows, first_row);
                    }
                    first_row += n_rows;
                }
            },
            _ => {
                for (name, dtype) in file_info.schema.iter() {
                    let bytes = (width(dtype) * num_rows as f64) as u64;
                    add_column(name, bytes, num_rows, first_row);
                }
            },
        }
        let bytes_read = |name: &PlSmallStr| cache.bytes_read.get(name).copied().unwrap_or(0);
        let n_bytes: u64 = bytes_needed.values().sum();
        let n_bytes_again: u64 = (bytes_needed.iter())
            .map(|(name, bytes)| bytes_read(name).min(*bytes))
            .sum();
        // A program that goes through the rows once can look at some of them before.
        let is_much = cache.bytes_read.values().sum::<u64>() + n_bytes > bytes_total / 8 * 9;
        if !is_much || 2 * n_bytes_again < n_bytes {
            for (name, bytes) in bytes_needed {
                *cache.bytes_read.entry(name).or_default() += bytes;
            }
            return Ok(());
        }
        let columns = read_columns(node, plan, missing)?;
        match &mut cache.columns {
            Some(stored) => stored.extend(columns),
            None => cache.columns = Some(columns),
        }
    }

    let schema = Arc::new(file_info.schema.try_project(&needed)?);
    let table = cache.columns.as_ref().unwrap().select(needed.iter());
    replace_scan(node, Collected::Compressed(table), schema, plan);
    Ok(())
}

/// Reads whole columns with the settings of a scan.
fn read_columns(
    scan: Node,
    plan: &IRPlan,
    names: Vec<PlSmallStr>,
) -> PolarsResult<CompressedTable> {
    let mut ir = plan.lp_arena.get(scan).clone();
    let IR::Scan {
        file_info,
        predicate,
        predicate_file_skip_applied,
        output_schema,
        unified_scan_args,
        maintain_order,
        hive_parts,
        ..
    } = &mut ir
    else {
        unreachable!()
    };
    *predicate = None;
    *predicate_file_skip_applied = None;
    *maintain_order = true;
    *output_schema = Some(Arc::new(file_info.schema.try_project(&names)?));
    let is_in_file = |name: &PlSmallStr| {
        !(hive_parts.as_ref()).is_some_and(|parts| parts.schema().contains(name))
    };
    unified_scan_args.projection = Some(names.into_iter().filter(is_in_file).collect());
    unified_scan_args.pre_slice = None;

    let builder = Arc::new(Mutex::new(CompressedTableBuilder::default()));
    let callback = {
        let builder = builder.clone();
        PlanCallback::new(move |df| {
            builder.lock().unwrap().push(df);
            Ok(false)
        })
    };
    let mut ir_arena = Arena::with_capacity(2);
    let input = ir_arena.add(ir);
    let sink = ir_arena.add(IR::Sink {
        input,
        payload: SinkTypeIR::Callback(CallbackSinkType {
            function: callback,
            maintain_order: true,
            chunk_size: NonZeroUsize::new(CompressedTable::BLOCK_ROWS),
        }),
    });
    polars_stream::run_query(sink, &mut ir_arena, &mut Arena::new(), None)?;
    let builder = std::mem::take(&mut *builder.lock().unwrap());
    Ok(builder.finish())
}
