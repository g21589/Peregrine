//! Python functions in a plan that the Python side calls, so that these can get and return values
//! that are not in memory.

use polars::prelude::*;
use pyo3::prelude::*;

use super::PyLazyFrame;
use crate::PyExpr;
use crate::conversion::Wrap;
use crate::series::PySeries;
use crate::utils::EnterPolarsExt;

/// See [`FunctionCalls`].
#[pyclass(frozen)]
pub struct PyFunctionCalls {
    inner: FunctionCalls,
    #[pyo3(get)]
    is_select: bool,
    #[pyo3(get)]
    is_complete: bool,
}

/// See [`FunctionCall`].
#[pyclass(frozen, get_all)]
pub struct PyFunctionCall {
    kind: &'static str,
    function: Py<PyAny>,
    arguments: Vec<PyExpr>,
    dtype: Wrap<DataType>,
    given_dtype: Option<Wrap<DataType>>,
    returns_scalar: bool,
    is_elementwise: bool,
    include_init: bool,
    output_name: Option<String>,
}

#[derive(FromPyObject)]
enum PyCallResult {
    Column(String),
    Scalar(PySeries),
}

#[pymethods]
impl PyLazyFrame {
    /// See [`LazyFrame::function_calls`].
    fn function_calls(&self, py: Python<'_>) -> PyResult<Option<PyFunctionCalls>> {
        let calls = py.enter_polars(|| self.ldf.read().function_calls())?;
        Ok(calls.map(|calls| PyFunctionCalls {
            is_select: calls.is_select,
            is_complete: calls.is_complete,
            inner: calls,
        }))
    }

    /// Returns the input, the function, the schema of its result if that is given, and whether to
    /// check it, and whether the input can be deferred. See [`LazyFrame::frame_function_call`].
    #[allow(clippy::type_complexity)]
    fn frame_function_call(
        &self,
    ) -> Option<(PyLazyFrame, Py<PyAny>, Option<Wrap<Schema>>, bool, bool)> {
        let call = self.ldf.read().frame_function_call()?;
        Some((
            call.input.into(),
            call.function,
            call.schema.map(|schema| Wrap((*schema).clone())),
            call.validate_output,
            call.is_deferred,
        ))
    }

    fn with_frame_function(&self, input: PyLazyFrame, function: Py<PyAny>) -> Self {
        let input = input.ldf.into_inner();
        self.ldf.read().with_frame_function(input, function).into()
    }
}

#[pymethods]
impl PyFunctionCalls {
    fn input(&self) -> PyLazyFrame {
        self.inner.input().into()
    }

    fn calls(&self, py: Python<'_>) -> Vec<PyFunctionCall> {
        (self.inner.calls.iter())
            .map(|call| PyFunctionCall {
                kind: match call.kind {
                    CallKind::Batches => "batches",
                    CallKind::Fold => "fold",
                    CallKind::CumFold => "cum_fold",
                },
                function: call.function.clone_ref(py),
                arguments: call.arguments.iter().cloned().map(Into::into).collect(),
                dtype: Wrap(call.dtype.clone()),
                given_dtype: call.given_dtype.clone().map(Wrap),
                returns_scalar: call.returns_scalar,
                is_elementwise: call.is_elementwise,
                include_init: call.include_init,
                output_name: call.output_name.as_ref().map(|name| name.to_string()),
            })
            .collect()
    }

    /// Returns the plan with the results, which are columns of `input` or series of one value, in
    /// place of the calls.
    fn with_results(
        &self,
        input: PyLazyFrame,
        results: Vec<PyCallResult>,
    ) -> PyResult<Option<PyLazyFrame>> {
        let results = results.into_iter().map(|result| {
            Ok(match result {
                PyCallResult::Column(name) => CallResult::Column(name.into()),
                PyCallResult::Scalar(s) => {
                    let s = s.series.into_inner();
                    let value = s.get(0)?.into_static();
                    CallResult::Scalar(Scalar::new(s.dtype().clone(), value))
                },
            })
        });
        let results = results.collect::<PolarsResult<Vec<_>>>();
        let results = results.map_err(crate::error::PyPolarsErr::from)?;
        let plan = self.inner.with_results(input.ldf.into_inner(), results);
        Ok(plan.map(Into::into))
    }

    /// Returns the plan with other functions, in the order of the calls.
    fn with_functions(&self, functions: Vec<Py<PyAny>>) -> Option<PyLazyFrame> {
        self.inner.with_functions(functions).map(Into::into)
    }
}
