//! Calls of Python functions on whole columns in the last operation of a plan. The caller can make
//! these itself, with values that are not in memory yet.

use std::sync::Arc;

use polars_core::utils::get_supertype;
use polars_plan::callback::PlanCallback;
use polars_plan::plans::expr_ir::ExprIR;
use polars_plan::prelude::python_dsl::PythonUdfExpression;
use polars_utils::python_function::{PythonFunction, PythonObject};
use polars_utils::unitvec;
use pyo3::prelude::*;

use super::deferred::{Operation, is_pinned_file, to_valid_expr};
use super::*;

/// How the arguments are given to a function.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CallKind {
    /// All at once, for a single result.
    Batches,
    /// The result for the first ones and the next one, again and again.
    Fold,
    /// The same, but the results are the fields of a struct.
    CumFold,
}

pub struct FunctionCall {
    pub kind: CallKind,
    pub function: Py<PyAny>,
    pub arguments: Vec<Expr>,
    /// The type of the result.
    pub dtype: DataType,
    /// The type that each result of a fold must have, if the user has given one.
    pub given_dtype: Option<DataType>,
    pub returns_scalar: bool,
    pub is_elementwise: bool,
    /// Whether the first argument is also a field of the struct.
    pub include_init: bool,
    /// The name of the output column, if this call is all that is computed for it.
    pub output_name: Option<PlSmallStr>,
    node: Node,
}

/// What such a call has returned.
pub enum CallResult {
    /// A column of the new input.
    Column(PlSmallStr),
    Scalar(Scalar),
}

/// The function calls in the last operation of a plan that do not depend on others.
pub struct FunctionCalls {
    pub calls: Vec<FunctionCall>,
    /// Whether the result only has the columns that are computed.
    pub is_select: bool,
    /// Whether all columns that are computed are results of these calls.
    pub is_complete: bool,
    plan: LazyFrame,
    operation: Operation,
}

impl LazyFrame {
    /// Returns `None` if the last operation of this plan calls no Python functions.
    pub fn function_calls(&self) -> PolarsResult<Option<FunctionCalls>> {
        // Finding out the types of the results can call the functions, so look at the plan first.
        let has_calls = match &self.logical_plan {
            DslPlan::Select { expr: exprs, .. } | DslPlan::HStack { exprs, .. } => {
                exprs.iter().flat_map(|e| e.into_iter()).any(is_python_call)
            },
            _ => false,
        };
        if !has_calls {
            return Ok(None);
        }
        let Some(operation) = self.last_operation()? else {
            return Ok(None);
        };
        let mut nodes = Vec::new();
        for e in &operation.exprs {
            find_calls(e.node(), &operation.arena, &mut nodes);
        }
        nodes.sort_unstable();
        nodes.dedup();
        let mut calls = Vec::with_capacity(nodes.len());
        for node in nodes {
            let Some(call) = operation.function_call(node)? else {
                return Ok(None);
            };
            calls.push(call);
        }
        // See `with_operation`.
        let mut exprs = operation.exprs.iter();
        let is_valid = exprs.all(|e| to_valid_expr(e.node(), &operation.arena).is_some());
        if calls.is_empty() || !is_valid {
            return Ok(None);
        }
        let n_complete = calls.iter().filter(|c| c.output_name.is_some()).count();
        Ok(Some(FunctionCalls {
            is_select: matches!(self.logical_plan, DslPlan::Select { .. }),
            is_complete: n_complete == operation.exprs.len(),
            calls,
            plan: self.clone(),
            operation,
        }))
    }
}

/// A Python function that gets the result of a plan as a whole.
pub struct FrameFunctionCall {
    pub input: LazyFrame,
    pub function: Py<PyAny>,
    /// The schema of the result, or `None` if that is the one of the input.
    pub schema: Option<SchemaRef>,
    pub validate_output: bool,
    /// Whether the input reads nothing but deferred DataFrames, so that it need not run yet.
    pub is_deferred: bool,
}

impl LazyFrame {
    /// Returns `None` if the last operation of this plan is not `map_batches`, or can run in
    /// batches.
    pub fn frame_function_call(&self) -> Option<FrameFunctionCall> {
        let DslPlan::MapFunction { input, function } = &self.logical_plan else {
            return None;
        };
        let DslFunction::OpaquePython(udf) = function else {
            return None;
        };
        if udf.streamable {
            return None;
        }
        let input = Self {
            logical_plan: input.as_ref().clone(),
            opt_state: self.opt_state,
            cached_arena: Default::default(),
        };
        let is_other_scan =
            |plan: &DslPlan| matches!(plan, DslPlan::Scan { .. }) && !is_pinned_file(plan);
        let is_deferred = !input.has_source(is_other_scan)
            && (input.deferral().ok().flatten()).is_some_and(|deferral| deferral.can_defer);
        Some(FrameFunctionCall {
            input,
            is_deferred,
            function: Python::attach(|py| udf.function.0.clone_ref(py)),
            schema: udf.schema.clone(),
            validate_output: udf.validate_output,
        })
    }

    /// Replaces the input and the function that [`LazyFrame::frame_function_call`] returns.
    pub fn with_frame_function(&self, input: LazyFrame, function: Py<PyAny>) -> LazyFrame {
        let mut ldf = self.clone();
        ldf.cached_arena = Default::default();
        if let DslPlan::MapFunction {
            input: old_input,
            function: DslFunction::OpaquePython(udf),
        } = &mut ldf.logical_plan
        {
            *old_input = Arc::new(input.logical_plan);
            udf.function = PythonObject(function);
        }
        ldf
    }
}

impl FunctionCalls {
    /// The columns of the input that the operation needs.
    pub fn input(&self) -> LazyFrame {
        let input = self.operation.input.clone();
        if !self.is_select {
            return input;
        }
        let needed: PlHashSet<_> = (self.operation.exprs.iter())
            .flat_map(|e| aexpr_to_leaf_names_iter(e.node(), &self.operation.arena))
            .collect();
        if needed.is_empty() || needed.len() == self.operation.schema.len() {
            return input;
        }
        let names = self.operation.schema.iter_names();
        let names = names.filter(|name| needed.contains(*name)).cloned();
        input.select([by_name(names, true, false).as_expr()])
    }

    /// Returns the plan with the results in place of the calls. `input` has the columns of the
    /// former input and those in `results`.
    pub fn with_results(&self, input: LazyFrame, results: Vec<CallResult>) -> Option<LazyFrame> {
        let mut operation = self.operation.clone();
        let mut added = Vec::new();
        for (call, result) in self.calls.iter().zip(results) {
            let ae = match result {
                CallResult::Column(name) => {
                    added.push(name.clone());
                    AExpr::Column(name)
                },
                CallResult::Scalar(scalar) => AExpr::Literal(LiteralValue::Scalar(scalar)),
            };
            operation.arena.replace(call.node, ae);
        }
        operation.input = input;
        let ldf = self.plan.with_operation(operation)?;
        Some(if self.is_select || added.is_empty() {
            ldf
        } else {
            ldf.drop(by_name(added, true, false))
        })
    }

    /// Returns the plan with other functions, in the order of the calls.
    pub fn with_functions(&self, functions: Vec<Py<PyAny>>) -> Option<LazyFrame> {
        let mut operation = self.operation.clone();
        for (call, new) in self.calls.iter().zip(functions) {
            let mut ae = operation.arena.get(call.node).clone();
            match &mut ae {
                AExpr::AnonymousFunction { function, .. } => {
                    *function = new_column_udf(PythonUdfExpression::new(
                        new,
                        Some(call.dtype.clone()),
                        call.is_elementwise,
                        call.returns_scalar,
                    ));
                },
                AExpr::Function { function, .. } => {
                    *fold_callback(function)?.0 =
                        PlanCallback::Python(SpecialEq::new(Arc::new(PythonObject(new))));
                },
                _ => unreachable!(),
            }
            operation.arena.replace(call.node, ae);
        }
        self.plan.with_operation(operation)
    }
}

type FoldCallback = PlanCallback<(Series, Series), Series>;

/// The function, whether it returns scalars, and the type that is given for its results.
fn fold_callback(
    function: &mut IRFunctionExpr,
) -> Option<(&mut FoldCallback, bool, Option<DataType>)> {
    match function {
        IRFunctionExpr::FoldHorizontal {
            callback,
            returns_scalar,
            return_dtype,
        }
        | IRFunctionExpr::ReduceHorizontal {
            callback,
            returns_scalar,
            return_dtype,
        } => Some((callback, *returns_scalar, return_dtype.clone())),
        #[cfg(feature = "dtype-struct")]
        IRFunctionExpr::CumReduceHorizontal {
            callback,
            returns_scalar,
            return_dtype,
        }
        | IRFunctionExpr::CumFoldHorizontal {
            callback,
            returns_scalar,
            return_dtype,
            ..
        } => Some((callback, *returns_scalar, return_dtype.clone())),
        _ => None,
    }
}

fn python_udf(function: &OpaqueColumnUdf) -> Option<&PythonUdfExpression> {
    let LazySerde::Deserialized(function) = function else {
        return None;
    };
    function.as_python()
}

fn is_python_call(expr: &Expr) -> bool {
    match expr {
        Expr::AnonymousFunction { function, .. } => python_udf(function).is_some(),
        Expr::Function { function, .. } => match function {
            FunctionExpr::FoldHorizontal { .. } | FunctionExpr::ReduceHorizontal { .. } => true,
            #[cfg(feature = "dtype-struct")]
            FunctionExpr::CumReduceHorizontal { .. } | FunctionExpr::CumFoldHorizontal { .. } => {
                true
            },
            _ => false,
        },
        _ => false,
    }
}

/// Finds the calls whose arguments do not depend on others. Returns whether there are any.
fn find_calls(node: Node, exprs: &Arena<AExpr>, calls: &mut Vec<Node>) -> bool {
    let ae = exprs.get(node);
    if matches!(
        ae,
        // These evaluate some of their inputs for each group or list.
        AExpr::Over { .. }
            | AExpr::Rolling { .. }
            | AExpr::Eval { .. }
            | AExpr::StructEval { .. }
            | AExpr::AnonymousAgg { .. }
    ) {
        return false;
    }
    let mut inputs = unitvec![];
    ae.children_rev(&mut inputs);
    let mut found = false;
    for input in inputs {
        found |= find_calls(input, exprs, calls);
    }
    let is_call = match ae {
        AExpr::AnonymousFunction { function, .. } => python_udf(function).is_some(),
        AExpr::Function { function, .. } => matches!(
            fold_callback(&mut function.clone()),
            Some((PlanCallback::Python(_), ..))
        ),
        _ => false,
    };
    if is_call && !found {
        calls.push(node);
    }
    found || is_call
}

/// The types in `dtype`, that of the result, that `reduce` and `cum_reduce` find out by themselves.
fn reduced_dtypes<'a>(
    function: &IRFunctionExpr,
    dtype: &'a mut DataType,
) -> Option<Vec<&'a mut DataType>> {
    match (function, dtype) {
        (
            IRFunctionExpr::ReduceHorizontal {
                return_dtype: None, ..
            },
            dtype,
        ) => Some(vec![dtype]),
        #[cfg(feature = "dtype-struct")]
        (
            IRFunctionExpr::CumReduceHorizontal {
                return_dtype: None, ..
            },
            DataType::Struct(fields),
        ) => {
            // The first field is the first argument.
            Some(fields.iter_mut().skip(1).map(|f| &mut f.dtype).collect())
        },
        _ => None,
    }
}

impl Operation {
    /// The type that the values of all `exprs` can be cast to, if there is one.
    fn supertype(&self, exprs: &[ExprIR]) -> PolarsResult<Option<DataType>> {
        let ctx = ToFieldContext::new(&self.arena, &self.schema);
        let mut supertype = None;
        for e in exprs {
            let dtype = self.arena.get(e.node()).to_field(&ctx)?.dtype;
            // Literals have a type of their own once they are computed.
            let Ok(dtype) = dtype.materialize_unknown(false) else {
                return Ok(None);
            };
            supertype = match supertype {
                None => Some(dtype),
                Some(other) => match get_supertype(&other, &dtype) {
                    None => return Ok(None),
                    supertype => supertype,
                },
            };
        }
        Ok(supertype)
    }

    fn function_call(&self, node: Node) -> PolarsResult<Option<FunctionCall>> {
        let ae = self.arena.get(node);
        let (AExpr::AnonymousFunction { input, .. } | AExpr::Function { input, .. }) = ae else {
            unreachable!()
        };
        let arguments = input.iter().map(|e| {
            let expr = to_valid_expr(e.node(), &self.arena)?;
            let name = e.output_name();
            let has_name =
                matches!(self.arena.get(e.node()), AExpr::Column(column) if column == name);
            Some(if has_name {
                expr
            } else {
                expr.alias(name.clone())
            })
        });
        let Some(arguments) = arguments.collect::<Option<Vec<_>>>() else {
            return Ok(None);
        };
        let mut dtype = ae
            .to_field(&ToFieldContext::new(&self.arena, &self.schema))?
            .dtype;
        if let AExpr::Function { function, .. } = ae
            && let Some(results) = reduced_dtypes(function, &mut dtype)
        {
            // All results of these have the type that the arguments have in common. The schema says
            // something else if the types differ, or if one of them is a literal without a type.
            let Some(supertype) = self.supertype(input)? else {
                return Ok(None);
            };
            for dtype in results {
                *dtype = supertype.clone();
            }
        }
        let output = self.exprs.iter().find(|e| e.node() == node);
        let mut call = FunctionCall {
            kind: CallKind::Batches,
            function: Python::attach(|py| py.None()),
            arguments,
            dtype,
            given_dtype: None,
            returns_scalar: false,
            is_elementwise: false,
            include_init: true,
            output_name: output.map(|e| e.output_name().clone()),
            node,
        };
        match ae {
            AExpr::AnonymousFunction { function, .. } => {
                let udf = python_udf(function).unwrap();
                call.function = Python::attach(|py| udf.function().clone_ref(py));
                call.returns_scalar = udf.returns_scalar();
                call.is_elementwise = udf.is_elementwise();
            },
            AExpr::Function { function, .. } => {
                let mut function = function.clone();
                #[cfg(feature = "dtype-struct")]
                if let IRFunctionExpr::CumFoldHorizontal { include_init, .. } = &function {
                    call.include_init = *include_init;
                }
                call.kind = match &function {
                    IRFunctionExpr::FoldHorizontal { .. }
                    | IRFunctionExpr::ReduceHorizontal { .. } => CallKind::Fold,
                    _ => CallKind::CumFold,
                };
                let (callback, returns_scalar, given_dtype) = fold_callback(&mut function).unwrap();
                let PlanCallback::Python(callback) = callback else {
                    return Ok(None);
                };
                let callback: &PythonFunction = callback;
                call.function = Python::attach(|py| callback.0.clone_ref(py));
                call.returns_scalar = returns_scalar;
                call.given_dtype = given_dtype;
            },
            _ => unreachable!(),
        }
        Ok(Some(call))
    }
}
