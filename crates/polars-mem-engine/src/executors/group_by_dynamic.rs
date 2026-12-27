#[cfg(feature = "dynamic_group_by")]
use polars_defs::time::group_by::DynamicGroupOptionsIR;

use super::*;

#[cfg_attr(not(feature = "dynamic_group_by"), allow(dead_code))]
pub(crate) struct GroupByDynamicExec {
    pub(crate) input: Box<dyn Executor>,
    // we will use this later
    #[allow(dead_code)]
    pub(crate) keys: Vec<Arc<dyn PhysicalExpr>>,
    pub(crate) aggs: Vec<Arc<dyn PhysicalExpr>>,
    #[cfg(feature = "dynamic_group_by")]
    pub(crate) options: DynamicGroupOptionsIR,
    pub(crate) output_schema: SchemaRef,
    pub(crate) slice: Option<Slice>,
    pub(crate) apply: Option<PlanCallback<DataFrame, DataFrame>>,
}

/// Aggregates the windows of every group of rows with equal keys, or of all rows if there are no
/// keys. The groups are returned in the order of their encoded keys.
#[cfg(feature = "dynamic_group_by")]
#[allow(clippy::too_many_arguments)]
pub fn group_by_dynamic_helper(
    mut df: DataFrame,
    mut keys: Vec<Column>,
    aggs: &[Arc<dyn PhysicalExpr>],
    options: &DynamicGroupOptionsIR,
    apply: Option<&PlanCallback<DataFrame, DataFrame>>,
    state: &ExecutionState,
    output_schema: &SchemaRef,
    slice: Option<Slice>,
) -> PolarsResult<DataFrame> {
    use crate::executors::group_by_rolling::sort_and_groups;

    let group_by = if !keys.is_empty() {
        Some(sort_and_groups(&mut df, &mut keys)?)
    } else {
        None
    };

    let (mut time_key, bounds, groups) = df.group_by_dynamic(group_by, options)?;
    RAYON.install(|| {
        keys.iter_mut().for_each(|key| {
            unsafe { *key = key.agg_first(&groups) };
        })
    });
    keys.extend(bounds);

    if let Some(f) = apply {
        let gb = GroupBy::new(&df, vec![], groups, None);
        return gb.apply_sliced(slice, move |df| f.call(df), Some(output_schema));
    }

    let mut groups = &groups;
    #[allow(unused_assignments)]
    // it is unused because we only use it to keep the lifetime of sliced_group valid
    let mut sliced_groups = None;

    if let Some(slice) = slice {
        sliced_groups = Some(groups.slice(slice));
        groups = sliced_groups.as_ref().unwrap();

        time_key = time_key.slice(slice);

        // todo! optimize this, we can prevent an agg_first aggregation upstream
        // the ordering has changed due to the group_by
        for key in keys.iter_mut() {
            *key = key.slice(slice)
        }
    }

    let agg_columns = evaluate_aggs(&df, aggs, groups, state)?;

    let mut columns = Vec::with_capacity(agg_columns.len() + 1 + keys.len());
    columns.extend_from_slice(&keys);
    columns.push(time_key);
    columns.extend(agg_columns);

    DataFrame::new_infer_height(columns)
}

impl GroupByDynamicExec {
    #[cfg(feature = "dynamic_group_by")]
    fn execute_impl(
        &mut self,
        state: &ExecutionState,
        mut df: DataFrame,
    ) -> PolarsResult<DataFrame> {
        df.rechunk_mut_par();

        let keys = self
            .keys
            .iter()
            .map(|e| e.evaluate(&df, state))
            .collect::<PolarsResult<Vec<_>>>()?;
        group_by_dynamic_helper(
            df,
            keys,
            &self.aggs,
            &self.options,
            self.apply.as_ref(),
            state,
            &self.output_schema,
            self.slice,
        )
    }
}

impl Executor for GroupByDynamicExec {
    #[cfg(not(feature = "dynamic_group_by"))]
    fn execute(&mut self, _state: &mut ExecutionState) -> PolarsResult<DataFrame> {
        panic!("activate feature dynamic_group_by")
    }

    #[cfg(feature = "dynamic_group_by")]
    fn execute(&mut self, state: &mut ExecutionState) -> PolarsResult<DataFrame> {
        state.should_stop()?;
        #[cfg(debug_assertions)]
        {
            if state.verbose() {
                eprintln!("run GroupbyDynamicExec")
            }
        }
        let df = self.input.execute(state)?;
        self.execute_impl(state, df)
    }
}
