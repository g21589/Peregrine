//! Plans that read deferred DataFrames.
//!
//! A deferred DataFrame stands for the result of a plan over pinned files (see
//! [`SourceFile`](polars_utils::source_file::SourceFile)) that has not been collected. This
//! module decides which operations can stay deferred, and keeps the columns in memory that are
//! read time and again.

use std::sync::Arc;

use polars_core::chunked_array::cast::CastOptions;
use polars_core::prelude::*;
use polars_plan::dsl::{FileScanIR, ScanSources};
use polars_plan::plans::expr_ir::ExprIR;
use polars_plan::prelude::*;
use polars_plan::utils::{aexpr_to_leaf_names_iter, has_aexpr};
use polars_utils::arena::{Arena, Node};
use polars_utils::source_file::Pin;
use polars_utils::unitvec;

use super::run_in_memory_query;
use crate::prelude::*;

/// The flags to run an operation on a deferred DataFrame with. The operation has to raise the
/// same errors as on any other DataFrame (`EAGER`), but its plan is optimized as a lazy one.
pub(super) fn deferred_opt_flags() -> OptFlags {
    // Reordered joins return their rows in another order.
    (OptFlags::default() | OptFlags::EAGER | OptFlags::STREAMING) - OptFlags::JOIN_ORDER
}

pub(super) fn is_deferred(flags: OptFlags) -> bool {
    flags.contains(deferred_opt_flags())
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

/// Keeps rows with equal sort keys in their order. The in-memory engine does so for one key, even
/// if it was not asked to. The streaming engine would return them in any order.
pub(super) fn make_sorts_stable(top: Node, ir: &mut Arena<IR>) {
    let nodes: Vec<Node> = ir.iter(top).map(|(node, _)| node).collect();
    for node in nodes {
        if let IR::Sort { sort_options, .. } = ir.get_mut(node) {
            sort_options.maintain_order = true;
        }
    }
}

pub(super) fn reads_pinned_file(plan: &DslPlan) -> bool {
    plan.into_iter()
        .any(|plan| matches!(plan, DslPlan::Scan { sources, .. } if pin(sources).is_some()))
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
    /// Whether the streaming engine gives the same result as the in-memory engine, which runs
    /// operations on other DataFrames.
    pub can_stream: bool,
}

impl LazyFrame {
    /// Returns `None` if this plan does not read a deferred DataFrame. Fails if an eager
    /// operation with this plan fails before it runs.
    pub fn deferral(&self) -> PolarsResult<Option<Deferral>> {
        if !reads_pinned_file(&self.logical_plan) {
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
                can_stream: false,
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
            can_stream: ir
                .iter(plan.lp_top)
                .all(|(_, node)| can_stream(node, exprs)),
        }))
    }

    /// Replaces the computed columns of a plan, see [`Deferral`], by their contents.
    pub fn with_computed_columns(&self, computed: DataFrame) -> PolarsResult<LazyFrame> {
        let plan = self.deferred_ir()?;
        let columns = stored_columns(plan.lp_top, &plan.lp_arena, &plan.expr_arena)
            .ok_or_else(|| polars_err!(InvalidOperation: "the plan does not keep its rows"))?;

        let mut from_file = Vec::new();
        let mut in_memory = Vec::new();
        for (name, stored) in &columns {
            match stored {
                Some(Stored::InFile(source)) => {
                    from_file.push(col(source.clone()).alias(name.clone()))
                },
                Some(Stored::InMemory(column)) => {
                    in_memory.push(column.clone().with_name(name.clone()))
                },
                None => in_memory.push(computed.column(name)?.clone()),
            }
        }
        if from_file.is_empty() {
            return Ok(DataFrame::new_infer_height(in_memory)?.lazy());
        }
        let scan = self
            .logical_plan
            .into_iter()
            .find(|plan| matches!(plan, DslPlan::Scan { sources, .. } if pin(sources).is_some()))
            .unwrap();
        let file = LazyFrame::from(scan.clone()).select(from_file);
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

    fn deferred_ir(&self) -> PolarsResult<IRPlan> {
        self.clone()
            .with_optimizations(deferred_opt_flags())
            .to_alp()
    }
}

fn can_stream(node: &IR, exprs: &Arena<AExpr>) -> bool {
    // A user function has to get whole columns, and to be called as often as before.
    let is_user_function = |ae: &AExpr| {
        matches!(
            ae,
            AExpr::AnonymousFunction { .. } | AExpr::AnonymousAgg { .. }
        )
    };
    if node
        .exprs()
        .any(|e| has_aexpr(e.node(), exprs, is_user_function))
    {
        return false;
    }
    match node {
        // The streaming engine broadcasts a column of one row to a column without rows, which
        // is an error in the in-memory engine.
        IR::Select { expr, .. } => expr.len() == 1 || expr.iter().all(|e| e.is_known_length(exprs)),
        IR::HStack { exprs: new, .. } => new.iter().all(|e| e.is_known_length(exprs)),
        // The streaming engine does not check that the index is sorted.
        IR::GroupBy { options, .. } => !options.is_dynamic(),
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
    /// The name in the file.
    InFile(PlSmallStr),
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
            deferred_height(node, ir, exprs)??;
            let names = file_info.schema.iter_names_cloned();
            Some(
                names
                    .map(|n| (n.clone(), Some(Stored::InFile(n))))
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
            if deferred_height(*file, ir, exprs)?? != df.height() {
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
        } if pin(sources).is_some() && !unified_scan_args.has_row_index_or_slice() => {
            match scan_type.as_ref() {
                #[cfg(feature = "parquet")]
                FileScanIR::Parquet {
                    metadata_per_source,
                    ..
                } => metadata_per_source
                    .first_metadata()
                    .map(|metadata| Some(metadata.num_rows)),
                _ => None,
            }
        },
        IR::DataFrameScan { df, .. } => Some(Some(df.height())),
        IR::SimpleProjection { input, .. } => deferred_height(*input, ir, exprs),
        IR::HConcat { inputs, .. } if stored_columns(node, ir, exprs).is_some() => {
            deferred_height(*inputs.first()?, ir, exprs)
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

/// Replaces the scans of pinned files whose columns are in memory, and loads those that it pays
/// to keep.
#[cfg(feature = "parquet")]
pub(super) fn use_cached_columns(plan: &mut IRPlan) -> PolarsResult<()> {
    let scans: Vec<Node> = plan
        .lp_arena
        .iter(plan.lp_top)
        .filter(|(_, ir)| matches!(ir, IR::Scan { sources, .. } if pin(sources).is_some()))
        .map(|(node, _)| node)
        .collect();
    for node in scans {
        use_cached_columns_in_scan(node, plan)?;
    }
    Ok(())
}

#[cfg(feature = "parquet")]
fn use_cached_columns_in_scan(node: Node, plan: &mut IRPlan) -> PolarsResult<()> {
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
        // The same scan can be used twice, and is replaced by now.
        return Ok(());
    };
    let Some(pin) = pin(sources).cloned() else {
        return Ok(());
    };
    let FileScanIR::Parquet {
        metadata_per_source,
        ..
    } = scan_type.as_ref()
    else {
        return Ok(());
    };
    let Some(metadata) = metadata_per_source.first_metadata() else {
        return Ok(());
    };
    // These read few rows, or only parts of a column.
    if unified_scan_args.has_row_index_or_slice() || unified_scan_args.field_selection.is_some() {
        return Ok(());
    }

    let output_schema = output_schema.as_ref().unwrap_or(&file_info.schema).clone();
    let mut needed: PlIndexSet<PlSmallStr> = output_schema.iter_names_cloned().collect();
    let n_output = needed.len();
    let predicate = predicate.clone();
    if let Some(predicate) = &predicate {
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
        let mut bytes_total = 0;
        let mut bytes_needed = 0;
        for column in metadata
            .row_groups
            .iter()
            .flat_map(|rg| rg.parquet_columns())
        {
            let bytes = column.uncompressed_size()?.max(0) as u64;
            bytes_total += bytes;
            let name = column.descriptor().path_in_schema[0].as_str();
            bytes_needed += needed.contains(name) as u64 * bytes;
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
    let mut ir = IR::DataFrameScan {
        schema: df.schema().clone(),
        df: Arc::new(df),
        output_schema: None,
    };
    if let Some(predicate) = predicate {
        let input = plan.lp_arena.add(ir);
        ir = IR::Filter { input, predicate };
        if needed.len() > n_output {
            let input = plan.lp_arena.add(ir);
            ir = IR::SimpleProjection {
                input,
                columns: output_schema,
            };
        }
    }
    plan.lp_arena.replace(node, ir);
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
