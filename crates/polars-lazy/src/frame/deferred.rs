//! Plans that read deferred DataFrames.
//!
//! A deferred DataFrame stands for the result of a plan over pinned files (see
//! [`SourceFile`](polars_utils::source_file::SourceFile)) that has not been collected. This
//! module decides which operations can stay deferred, and keeps the columns in memory that are
//! read time and again: those of a file in a [`ColumnCache`], those of a result in a
//! [`DerivedFrame`].

use std::any::Any;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};

use polars_core::chunked_array::cast::CastOptions;
use polars_core::chunked_array::ops::sort::is_arg_sort_stable;
use polars_core::prelude::*;
use polars_core::series::IsSorted;
use polars_core::utils::accumulate_dataframes_vertical;
#[cfg(feature = "dynamic_group_by")]
use polars_defs::time::group_by::ClosedWindow;
use polars_plan::dsl::{FileScanIR, ScanSources};
use polars_plan::plans::expr_ir::ExprIR;
use polars_plan::prelude::*;
use polars_plan::utils::{aexpr_to_leaf_names_iter, has_aexpr};
use polars_stream::adds_floats;
use polars_stream::compressed_table::{CompressedScan, CompressedTable, CompressedTableBuilder};
use polars_utils::arena::{Arena, Node};
#[cfg(feature = "parquet")]
use polars_utils::source_file::{FileCache, SourceFile};
use polars_utils::unitvec;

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
        IR::Scan { scan_type, .. } => {
            let (options, function) = match scan_type.as_ref() {
                FileScanIR::Anonymous { options, function } => (options, function),
                // Files are read without flags, but single rows count as sorted.
                #[cfg(feature = "parquet")]
                FileScanIR::Parquet {
                    metadata_per_source,
                    ..
                } => {
                    let mut files = metadata_per_source.resolved_metadata().iter();
                    return files.all(|file| file.row_groups.iter().all(|rg| rg.num_rows() <= 1));
                },
                _ => return true,
            };
            let Some(derived) = derived(options, function) else {
                return true;
            };
            if let Some(table) = &derived.contents.lock().unwrap().table
                && table.contains(name)
            {
                return table.may_be_flagged_as_sorted(name);
            }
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

fn is_pinned_file(plan: &DslPlan) -> bool {
    matches!(plan, DslPlan::Scan { sources, .. } if sources.is_pinned())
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

/// The most plans that a deferred concatenation has.
const MAX_CONCATENATED: usize = 4096;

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
}

/// The result of [`LazyFrame::collect_compressed`].
pub enum Collected {
    Plain(DataFrame),
    /// A plan that reads the compressed result.
    Compressed {
        scan: LazyFrame,
        height: usize,
    },
}

#[cfg(feature = "parquet")]
impl LazyFrame {
    /// Opens the local files that this scan reads. Returns the scan of the open files, which keep
    /// their contents, and their total size.
    ///
    /// Returns `None` if the result would not be the same, or if the files have less than
    /// `min_bytes` bytes.
    pub fn pin_files(&self, min_bytes: u64) -> PolarsResult<Option<(LazyFrame, u64)>> {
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
        let IR::Scan { scan_type, .. } = plan.lp_arena.get(plan.lp_top) else {
            return Ok(None);
        };
        let FileScanIR::Parquet {
            metadata_per_source,
            ..
        } = scan_type.as_ref()
        else {
            return Ok(None);
        };
        // Reading files with other columns can fail.
        Ok((metadata_per_source.have_same_schema()?).then_some((scan, bytes)))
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
        Ok(Some(Deferral {
            height: height.flatten(),
            can_defer: height.is_some() && n_nodes <= MAX_DEFERRED_NODES,
            computed_columns: columns.map(|columns| {
                let computed = columns.into_iter().filter(|c| c.1.is_none());
                computed.map(|c| c.0).collect()
            }),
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
        let contents = DerivedColumns {
            height,
            ..Default::default()
        };
        DerivedFrame::new(self.logical_plan, schema, contents).into_scan()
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

    /// Runs this plan, and compresses the result while it arrives if it takes `min_bytes` bytes
    /// or more.
    pub fn collect_compressed(mut self, min_bytes: usize) -> PolarsResult<Collected> {
        let schema = self.collect_schema()?;
        let plan = self.deferred_ir()?;
        let can_stream = (plan.lp_arena.iter(plan.lp_top)).all(|(_, ir)| can_stream(ir, &plan));
        match collect_stored(self, &schema, can_stream, min_bytes)? {
            StoredRows::Plain(df) => Ok(Collected::Plain(df)),
            StoredRows::Compressed(table) => {
                let height = table.height();
                let contents = DerivedColumns {
                    height: Some(height),
                    table: Some(table),
                    ..Default::default()
                };
                // All columns are there, so that the plan never runs. It could hold large buffers.
                let plan = DataFrame::empty_with_schema(&schema).lazy().logical_plan;
                Ok(Collected::Compressed {
                    scan: DerivedFrame::new(plan, schema, contents).into_scan()?,
                    height,
                })
            },
        }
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
    // The streaming engine returns the values in another order each time, but values that are
    // computed in the same operation have to match.
    let nodes = node.exprs().flat_map(|e| exprs.iter(e.node()));
    if nodes.filter(|(_, ae)| has_unordered_values(ae)).count() > 1 {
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
            } if sources.is_pinned() => metadata_per_source.num_rows().map(Some),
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

#[derive(Default)]
struct DerivedColumns {
    height: Option<usize>,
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

/// Rows of some columns.
enum StoredRows {
    Plain(DataFrame),
    Compressed(CompressedTable),
}

impl StoredRows {
    /// Returns the first `n_rows` rows.
    fn read(self, n_rows: usize, schema: &Schema) -> PolarsResult<DataFrame> {
        match self {
            Self::Plain(df) => Ok(df.head(Some(n_rows))),
            Self::Compressed(table) => table.read(0..n_rows.min(table.height()), schema),
        }
    }

    fn compress(self) -> CompressedTable {
        match self {
            Self::Plain(df) => {
                let mut builder = CompressedTableBuilder::default();
                for start in (0..df.height()).step_by(CompressedTable::BLOCK_ROWS) {
                    builder.push(df.slice((start, CompressedTable::BLOCK_ROWS)));
                }
                builder.finish()
            },
            Self::Compressed(table) => table,
        }
    }
}

/// Results that take less memory than this are not compressed. `PEREGRINE_COMPRESS_MIN_MB`.
fn min_compressed_bytes() -> usize {
    let mb = match std::env::var("PEREGRINE_COMPRESS_MIN_MB") {
        Ok(mb) => mb
            .parse::<f64>()
            .unwrap_or_else(|_| panic!("invalid value for PEREGRINE_COMPRESS_MIN_MB: {mb}")),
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
) -> PolarsResult<StoredRows> {
    let has_objects = schema.iter_values().any(|dtype| dtype.contains_objects());
    if has_objects || !can_stream {
        let df = ldf.collect()?;
        let is_small = df.estimated_size(false) < min_compressed_bytes;
        let rows = StoredRows::Plain(df);
        return Ok(if has_objects || is_small {
            rows
        } else {
            StoredRows::Compressed(rows.compress())
        });
    }

    #[derive(Default)]
    struct Sink {
        /// The first frames, until they are large enough.
        frames: Vec<DataFrame>,
        bytes: usize,
        builder: Option<CompressedTableBuilder>,
    }

    let sink = Arc::new(Mutex::new(Sink::default()));
    let callback = {
        let sink = sink.clone();
        PlanCallback::new(move |df: DataFrame| {
            let mut sink = sink.lock().unwrap();
            if let Some(builder) = &mut sink.builder {
                builder.push(df);
                return Ok(false);
            }
            sink.bytes += df.estimated_size(false);
            sink.frames.push(df);
            if sink.bytes >= min_compressed_bytes {
                let mut builder = CompressedTableBuilder::default();
                sink.frames.drain(..).for_each(|df| builder.push(df));
                sink.builder = Some(builder);
            }
            Ok(false)
        })
    };
    ldf.sink_batches(
        callback,
        true,
        NonZeroUsize::new(CompressedTable::BLOCK_ROWS),
    )?
    .collect_with_engine(Engine::Streaming)?;
    let sink = std::mem::take(&mut *sink.lock().unwrap());
    Ok(match sink.builder {
        Some(builder) => StoredRows::Compressed(builder.finish()),
        None if sink.frames.is_empty() => StoredRows::Plain(DataFrame::empty_with_schema(schema)),
        None => StoredRows::Plain(accumulate_dataframes_vertical(sink.frames)?),
    })
}

impl DerivedColumns {
    fn contains(&self, name: &str) -> bool {
        match &self.table {
            Some(table) => table.contains(name),
            None => self.columns.contains_key(name),
        }
    }

    fn insert(&mut self, rows: StoredRows) -> PolarsResult<()> {
        match rows {
            StoredRows::Plain(df) if self.table.is_none() => {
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
                        StoredRows::Plain(DataFrame::new(table.height(), columns)?).compress(),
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

    fn select<'a>(&self, names: impl Iterator<Item = &'a PlSmallStr>) -> PolarsResult<StoredRows> {
        Ok(match &self.table {
            Some(table) => StoredRows::Compressed(table.select(names)),
            None => {
                let columns = names.map(|name| self.columns[name].clone());
                StoredRows::Plain(DataFrame::new(self.height.unwrap(), columns.collect())?)
            },
        })
    }
}

impl DerivedFrame {
    fn new(plan: DslPlan, schema: SchemaRef, contents: DerivedColumns) -> Self {
        Self {
            plan,
            schema,
            contents: Mutex::new(contents),
        }
    }

    fn into_scan(self) -> PolarsResult<LazyFrame> {
        let args = ScanArgsAnonymous {
            schema: Some(self.schema.clone()),
            name: DERIVED,
            ..Default::default()
        };
        LazyFrame::anonymous_scan(Arc::new(self), args)
    }

    fn select(&self, schema: &Schema) -> PolarsResult<StoredRows> {
        let run = |exprs: Vec<Expr>| {
            LazyFrame::from(self.plan.clone())
                .select(exprs)
                .with_optimizations(deferred_opt_flags(false))
        };
        let mut contents = self.contents.lock().unwrap();
        let missing: Schema = schema
            .iter()
            .filter(|(name, _)| !contents.contains(name))
            .map(|(name, dtype)| (name.clone(), dtype.clone()))
            .collect();
        if !missing.is_empty() {
            let ldf = run(missing.iter_names().map(|name| col(name.clone())).collect());
            let can_stream = matches!(engine_for(&ldf)?, Some((Engine::Streaming, _)));
            let rows = collect_stored(ldf, &missing, can_stream, min_compressed_bytes())?;
            contents.insert(rows)?;
        }
        if contents.height.is_none() {
            let height = run(vec![len().cast(DataType::UInt64)]).collect()?;
            contents.height = Some(height.columns()[0].get(0)?.extract::<usize>().unwrap());
        }
        contents.select(schema.iter_names())
    }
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

    fn allows_projection_pushdown(&self) -> bool {
        true
    }
}

/// The columns of pinned files that are kept in memory.
///
/// Reading a column for every operation would be slow. Without deferral, every column is decoded
/// once. So columns are read from the file until that much was decoded, and kept from then on.
#[cfg(feature = "parquet")]
#[derive(Default)]
struct ColumnCache {
    bytes_read: u64,
    columns: Option<CompressedTable>,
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
    let rounds = (plan.lp_arena.iter(plan.lp_top)).any(|(_, node)| match node {
        IR::Select { expr: exprs, .. } | IR::HStack { exprs, .. } => {
            (exprs.iter()).any(|e| has_aexpr(e.node(), &plan.expr_arena, adds_floats))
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
            #[cfg(feature = "parquet")]
            FileScanIR::Parquet { .. } => {
                if let Some(cache) = sources.file_cache().cloned() {
                    use_cached_columns(node, &cache, plan)?;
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
    let output_schema = output_schema.as_ref().unwrap_or(&derived.schema).clone();
    let rows = derived.select(&output_schema)?;
    replace_scan(node, rows, output_schema, plan);
    Ok(())
}

/// Replaces a scan by its rows in memory, which have the columns of the scan and those of its
/// predicate.
fn replace_scan(node: Node, rows: StoredRows, schema: SchemaRef, plan: &mut IRPlan) {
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
        StoredRows::Plain(df) => df.height(),
        StoredRows::Compressed(table) => table.height(),
    };
    let slice = match &unified_scan_args.pre_slice {
        Some(slice) => slice.resolve(height),
        None => 0..height,
    };
    let mut ir = match rows {
        StoredRows::Compressed(table) if !slice.is_empty() => CompressedScan {
            table,
            rows: slice,
            schema,
        }
        .into_ir(),
        rows => {
            let df = match rows {
                StoredRows::Plain(df) => df.slice((slice.start, slice.len())),
                StoredRows::Compressed(_) => DataFrame::empty_with_schema(&schema),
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

#[cfg(feature = "parquet")]
fn use_cached_columns(node: Node, cache: &FileCache, plan: &mut IRPlan) -> PolarsResult<()> {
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
    let Some(num_rows) = metadata_per_source.num_rows() else {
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

    let mut cache = cache
        .get_or_init(|| Box::new(Mutex::new(ColumnCache::default())))
        .downcast_ref::<Mutex<ColumnCache>>()
        .unwrap()
        .lock()
        .unwrap();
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
        let mut bytes_needed = 0;
        let mut first_row = 0;
        let metadata = metadata_per_source.resolved_metadata().iter();
        for row_group in metadata.flat_map(|metadata| &metadata.row_groups) {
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
        let columns = read_columns(node, plan, missing)?;
        match &mut cache.columns {
            Some(stored) => stored.extend(columns),
            None => cache.columns = Some(columns),
        }
    }

    let schema = Arc::new(file_info.schema.try_project(&needed)?);
    let table = cache.columns.as_ref().unwrap().select(needed.iter());
    replace_scan(node, StoredRows::Compressed(table), schema, plan);
    Ok(())
}

/// Reads whole columns with the settings of a scan.
#[cfg(feature = "parquet")]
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
