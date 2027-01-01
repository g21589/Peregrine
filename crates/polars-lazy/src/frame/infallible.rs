//! Functions that can only fail because of their parameters or types, whatever the data is. A plan
//! with them can run later once this has been tried on a few rows, see [`works_on_few_rows`].

use polars_core::prelude::*;
use polars_plan::plans::expr_ir::ExprIR;
use polars_plan::prelude::*;
use polars_plan::utils::aexpr_to_leaf_names_iter;
use polars_utils::arena::{Arena, Node};
use polars_utils::format_pl_smallstr;

use super::deferred::{is_plain, is_simple_function, is_simple_node, to_valid_expr};
use crate::prelude::*;

/// Whether this is a list or array of numbers, booleans, strings, dates or times.
fn is_plain_list(dtype: &DataType) -> bool {
    dtype.inner_dtype().is_some_and(is_plain)
}

/// Gets the same as [`is_simple_function`]. The function computes each value from one row.
pub(super) fn fails_only_by_parameters(
    function: &IRFunctionExpr,
    inputs: &[DataType],
    literals: &[Option<&LiteralValue>],
) -> bool {
    let is_parameter = |value: &Option<&LiteralValue>| value.is_some_and(|v| v.is_single_value());
    // Most functions have one input of rows, and parameters.
    let has_parameters = literals.iter().skip(1).all(is_parameter);
    let is_like_first = |dtype: &DataType| *dtype == inputs[0];
    let has_numbers = || {
        let inner = inputs[0].inner_dtype();
        inner.is_some_and(|inner| inner.is_primitive_numeric())
    };
    match function {
        #[cfg(feature = "strings")]
        IRFunctionExpr::StringExpr(f) => {
            use IRStringFunction as F;
            match f {
                F::Format { .. } => inputs.iter().all(is_plain),
                _ if !inputs[0].is_string() || !has_parameters => false,
                F::Extract(_) | F::ExtractAll | F::Split(_) => true,
                #[cfg(feature = "extract_groups")]
                F::ExtractGroups { .. } => true,
                #[cfg(feature = "extract_jsonpath")]
                F::JsonPathMatch => true,
                #[cfg(feature = "string_pad")]
                F::PadStart { .. } | F::PadEnd { .. } | F::ZFill => true,
                #[cfg(feature = "dtype-struct")]
                F::SplitExact { .. } | F::SplitN(_) => true,
                #[cfg(feature = "regex")]
                F::SplitRegex { .. } => true,
                #[cfg(feature = "find_many")]
                F::ContainsAny { .. }
                | F::ReplaceMany { .. }
                | F::ExtractMany { .. }
                | F::FindMany { .. } => true,
                #[cfg(feature = "nightly")]
                F::Titlecase => true,
                #[cfg(feature = "dtype-decimal")]
                F::ToDecimal { .. } => true,
                #[cfg(feature = "string_to_integer")]
                F::ToInteger { strict, .. } => !strict,
                #[cfg(feature = "binary_encoding")]
                F::HexDecode(strict) | F::Base64Decode(strict) => !strict,
                _ => false,
            }
        },
        IRFunctionExpr::BinaryExpr(f) => {
            use IRBinaryFunction as F;
            if !inputs[0].is_binary() || !has_parameters {
                return false;
            }
            match f {
                F::Contains | F::StartsWith | F::EndsWith | F::Find => true,
                F::Size | F::Slice | F::Head | F::Tail => true,
                F::Get(null_on_oob) => *null_on_oob,
                #[cfg(feature = "find_many")]
                F::FindMany { .. } => true,
                #[cfg(feature = "binary_encoding")]
                F::HexEncode | F::Base64Encode => true,
                #[cfg(feature = "binary_encoding")]
                F::HexDecode(strict) | F::Base64Decode(strict) => !strict,
                #[cfg(feature = "binary_encoding")]
                F::Reinterpret(dtype, _) => is_plain(dtype),
                // Whether there are others depends on the features.
                #[allow(unreachable_patterns)]
                _ => false,
            }
        },
        IRFunctionExpr::ListExpr(f) => {
            use IRListFunction as F;
            if matches!(f, F::Concat) {
                // Values become lists of one value.
                let inner = |dtype: &DataType| dtype.inner_dtype().unwrap_or(dtype).clone();
                let first = inner(&inputs[0]);
                // Numbers become numbers of the same type.
                let is_number = |dtype| inner(dtype).is_primitive_numeric();
                return is_plain(&first) && inputs.iter().all(|dtype| inner(dtype) == first)
                    || inputs.iter().all(is_number);
            }
            if !inputs[0].is_list() || !is_plain_list(&inputs[0]) {
                return false;
            }
            match f {
                F::Length | F::ArgMin | F::ArgMax | F::Sort(_) => true,
                F::Sum | F::Min | F::Max | F::Mean | F::Median | F::Std(_) | F::Var(_) => {
                    has_numbers()
                },
                F::Slice | F::Shift | F::Join(_) => has_parameters,
                F::Get(null_on_oob) => *null_on_oob && has_parameters,
                #[cfg(feature = "is_in")]
                F::Contains { needle_cast, .. } => needle_cast.is_none() && has_parameters,
                #[cfg(feature = "list_drop_nulls")]
                F::DropNulls => true,
                #[cfg(feature = "list_gather")]
                F::Gather(null_on_oob) => *null_on_oob && has_parameters,
                #[cfg(feature = "list_gather")]
                F::GatherEvery => has_parameters,
                #[cfg(feature = "list_count")]
                F::CountMatches => has_parameters,
                #[cfg(feature = "diff")]
                F::Diff { .. } => has_numbers(),
                #[cfg(feature = "list_sets")]
                F::SetOperation(_) => inputs.iter().all(is_like_first),
                #[cfg(feature = "list_to_struct")]
                F::ToStruct(_) => true,
                _ => false,
            }
        },
        #[cfg(feature = "dtype-array")]
        IRFunctionExpr::ArrayExpr(f) => {
            use IRArrayFunction as F;
            if matches!(f, F::Concat) {
                // Values become arrays of one value.
                let inner = |dtype: &DataType| match dtype {
                    DataType::Array(inner, _) => inner.as_ref().clone(),
                    dtype => dtype.clone(),
                };
                let first = inner(&inputs[0]);
                return is_plain(&first) && inputs.iter().all(|dtype| inner(dtype) == first);
            }
            if !inputs[0].is_array() || !is_plain_list(&inputs[0]) {
                return false;
            }
            match f {
                F::Length | F::ToList | F::ArgMin | F::ArgMax | F::Sort(_) | F::Slice(..) => true,
                F::Sum | F::Min | F::Max | F::Mean | F::Median | F::Std(_) | F::Var(_) => {
                    has_numbers()
                },
                F::Dot => has_numbers() && inputs.iter().all(is_like_first),
                // All arrays have the same length, so that trying this finds a wrong index.
                F::Get(_) | F::Shift | F::Join(_) => has_parameters,
                #[cfg(feature = "is_in")]
                F::Contains { needle_cast, .. } => needle_cast.is_none() && has_parameters,
                #[cfg(feature = "array_count")]
                F::CountMatches => has_parameters,
                #[cfg(feature = "array_to_struct")]
                F::ToStruct { .. } => true,
                _ => false,
            }
        },
        #[cfg(feature = "dtype-struct")]
        IRFunctionExpr::AsStruct => inputs.iter().all(is_plain),
        #[cfg(feature = "dtype-struct")]
        IRFunctionExpr::StructExpr(f) => {
            use IRStructFunction as F;
            let DataType::Struct(fields) = &inputs[0] else {
                return false;
            };
            match f {
                F::FieldByName(_)
                | F::RenameFields(_)
                | F::DropFields(..)
                | F::PrefixFields(_)
                | F::SuffixFields(_) => true,
                #[cfg(feature = "json")]
                F::JsonEncode => fields.iter().all(|field| is_plain(field.dtype())),
                _ => false,
            }
        },
        #[cfg(all(feature = "dtype-categorical", feature = "strings"))]
        IRFunctionExpr::Categorical(f) => {
            use IRCategoricalFunction as F;
            (inputs[0].is_categorical() || inputs[0].is_enum())
                && matches!(
                    f,
                    F::LenBytes
                        | F::LenChars
                        | F::StartsWith(_)
                        | F::EndsWith(_)
                        | F::Slice(..)
                        | F::Physical
                )
        },
        #[cfg(all(
            feature = "temporal",
            feature = "dtype-datetime",
            feature = "dtype-date",
            feature = "dtype-duration",
            feature = "dtype-time"
        ))]
        IRFunctionExpr::TemporalExpr(f) => {
            use DataType as D;
            use IRTemporalFunction as F;
            match f {
                F::Time => matches!(inputs[0], D::Datetime(_, _)),
                F::DaysInMonth => matches!(inputs[0], D::Date | D::Datetime(_, None)),
                F::TimeStamp(_) => matches!(inputs[0], D::Date | D::Datetime(_, _)),
                F::CastTimeUnit(_) => matches!(inputs[0], D::Datetime(_, _) | D::Duration(_)),
                F::ToString(_) => {
                    matches!(
                        inputs[0],
                        D::Date | D::Datetime(_, _) | D::Time | D::Duration(_)
                    )
                },
                F::Combine(_) => matches!(inputs, [D::Date | D::Datetime(_, None), D::Time]),
                // Local times can be ambiguous or not exist.
                F::Truncate | F::Round => {
                    has_parameters
                        && matches!(inputs[0], D::Date | D::Datetime(_, None) | D::Duration(_))
                },
                #[cfg(feature = "offset_by")]
                F::OffsetBy => {
                    has_parameters && matches!(inputs[0], D::Date | D::Datetime(_, None))
                },
                #[cfg(feature = "month_start")]
                F::MonthStart => matches!(inputs[0], D::Date | D::Datetime(_, None)),
                #[cfg(feature = "month_end")]
                F::MonthEnd => matches!(inputs[0], D::Date | D::Datetime(_, None)),
                #[cfg(feature = "timezones")]
                F::ConvertTimeZone(_) => matches!(inputs[0], D::Datetime(_, _)),
                #[cfg(feature = "timezones")]
                F::BaseUtcOffset | F::DSTOffset => matches!(inputs[0], D::Datetime(_, Some(_))),
                #[cfg(feature = "timezones")]
                F::ReplaceTimeZone(time_zone, _) => {
                    let is_unambiguous = (time_zone.as_ref()).is_none_or(|tz| *tz == TimeZone::UTC);
                    has_parameters && is_unambiguous && matches!(inputs[0], D::Datetime(_, _))
                },
                F::Replace => {
                    // Not every month has all days, and not every year each February.
                    let is_null = |i: usize| literals[i].is_some_and(|value| value.is_null());
                    let day = literals[3].and_then(|value| value.extract_i64().ok());
                    has_parameters
                        && matches!(inputs[0], D::Date | D::Datetime(_, None))
                        && (day.is_some_and(|day| (1..=28).contains(&day)) || (1..=3).all(is_null))
                },
                _ => false,
            }
        },
        #[cfg(feature = "repeat_by")]
        IRFunctionExpr::RepeatBy => {
            // All lists together can have too many values.
            let n = literals[1].and_then(|n| n.extract_i64().ok());
            is_plain(&inputs[0]) && n.is_some_and(|n| (0..=16).contains(&n))
        },
        IRFunctionExpr::AsList => {
            is_plain(&inputs[0])
                && (inputs.iter().all(is_like_first)
                    || inputs.iter().all(DataType::is_primitive_numeric))
        },
        #[cfg(feature = "cutqcut")]
        IRFunctionExpr::Bin(options) => {
            // The other bins depend on all values.
            let has_breaks = matches!(
                options.method,
                IRBinMethod::Intervals {
                    spec: IntervalSpec::Breaks(_),
                    ..
                }
            );
            has_breaks && inputs[0].is_primitive_numeric()
        },
        #[cfg(feature = "range")]
        IRFunctionExpr::Range(f) => {
            use IRRangeFunction as F;
            // Lists of constants alone are repeated for each chunk.
            let has_rows = literals.iter().any(Option::is_none);
            let has_numbers = || inputs.iter().all(|dtype| dtype.is_primitive_numeric());
            // Some calendar dates do not exist, and local times can be ambiguous.
            #[cfg(any(
                feature = "dtype-date",
                feature = "dtype-datetime",
                feature = "dtype-time"
            ))]
            let is_constant = |interval: &Duration| interval.months() == 0;
            has_rows
                && match f {
                    F::IntRanges { dtype } => {
                        dtype.is_integer()
                            && inputs.iter().all(DataType::is_integer)
                            && is_parameter(&literals[2])
                    },
                    F::LinearSpaces { array_width, .. } => {
                        array_width.is_none() && has_numbers() && is_parameter(&literals[2])
                    },
                    #[cfg(feature = "dtype-date")]
                    F::DateRanges {
                        interval: Some(interval),
                        arg_type: DateRangeArgs::StartEndInterval,
                        ..
                    } => is_constant(interval) && inputs.iter().all(DataType::is_date),
                    #[cfg(feature = "dtype-datetime")]
                    F::DatetimeRanges {
                        interval: Some(interval),
                        arg_type: DateRangeArgs::StartEndInterval,
                        ..
                    } => {
                        is_constant(interval)
                            && inputs.iter().all(is_like_first)
                            && matches!(inputs[0], DataType::Datetime(_, None))
                    },
                    #[cfg(feature = "dtype-time")]
                    F::TimeRanges { interval, .. } => {
                        is_constant(interval) && inputs.iter().all(|dtype| *dtype == DataType::Time)
                    },
                    _ => false,
                }
        },
        #[cfg(feature = "reinterpret")]
        IRFunctionExpr::Reinterpret(_) => inputs[0].is_primitive_numeric(),
        #[cfg(feature = "replace")]
        IRFunctionExpr::Replace => is_plain(&inputs[0]) && has_parameters,
        #[cfg(feature = "replace")]
        IRFunctionExpr::ReplaceStrict { .. } => {
            // Without a default, a value that is not replaced is an error.
            inputs.len() == 4 && is_plain(&inputs[0]) && has_parameters
        },
        _ => false,
    }
}

/// How many values an expression has for a list of `n` values.
#[derive(Clone, Copy, PartialEq)]
enum NumValues {
    One,
    Same,
    Other,
}

/// Whether the evaluation of an [`AExpr::Eval`] can only fail because of its parameters or types.
/// The schema is that of the evaluation.
pub(super) fn is_simple_evaluation(
    evaluation: Node,
    variant: &EvalVariant,
    schema: &Schema,
    exprs: &Arena<AExpr>,
) -> bool {
    let Some(n) = num_values(evaluation, schema, exprs) else {
        return false;
    };
    match variant {
        EvalVariant::List => true,
        EvalVariant::ListAgg => n == NumValues::One,
        #[cfg(feature = "dtype-array")]
        EvalVariant::Array { as_list } => *as_list || n == NumValues::Same,
        #[cfg(feature = "dtype-array")]
        EvalVariant::ArrayAgg => n == NumValues::One,
        EvalVariant::Cumulative { .. } => false,
    }
}

/// Returns `None` if the expression can fail on some lists.
fn num_values(node: Node, schema: &Schema, exprs: &Arena<AExpr>) -> Option<NumValues> {
    use NumValues as N;

    let ctx = ToFieldContext::new(exprs, schema);
    let is_plain_node = |node: Node| exprs.get(node).to_dtype(&ctx).is_ok_and(|dt| is_plain(&dt));
    let of = |node: Node| {
        is_plain_node(node).then_some(())?;
        num_values(node, schema, exprs)
    };
    // Of several inputs, all have as many values, or only one.
    let of_all = |nodes: &mut dyn Iterator<Item = Node>| {
        let mut all = N::One;
        for node in nodes {
            all = match (all, of(node)?) {
                (n, N::One) | (N::One, n) => n,
                (N::Same, N::Same) => N::Same,
                _ => return None,
            };
        }
        Some(all)
    };
    let ae = exprs.get(node);
    match ae {
        AExpr::Element => Some(N::Same),
        AExpr::EvalColumn(_) => Some(N::One),
        AExpr::Literal(value) => value.is_scalar().then_some(N::One),
        AExpr::BinaryExpr { left, right, .. } => {
            is_simple_node(ae, schema, exprs, false).then_some(())?;
            of_all(&mut [*left, *right].into_iter())
        },
        AExpr::Ternary {
            truthy,
            falsy,
            predicate,
        } => of_all(&mut [*truthy, *falsy, *predicate].into_iter()),
        AExpr::Cast { expr, .. } => {
            is_simple_node(ae, schema, exprs, false).then_some(())?;
            of(*expr)
        },
        AExpr::Filter { input, by } => {
            (of(*input)? == N::Same && of(*by)? == N::Same).then_some(N::Other)
        },
        AExpr::Sort { expr, .. } => of(*expr),
        AExpr::Agg(agg) => {
            use IRAggExpr as A;
            let input = match agg {
                A::Min { input, .. }
                | A::Max { input, .. }
                | A::Sum { input, .. }
                | A::Median(input)
                | A::Mean(input)
                | A::Std(input, _)
                | A::Var(input, _) => {
                    let dtype = exprs.get(*input).to_dtype(&ctx).ok()?;
                    dtype.is_primitive_numeric().then_some(input)?
                },
                A::NUnique(input)
                | A::First(input)
                | A::FirstNonNull(input)
                | A::Last(input)
                | A::LastNonNull(input)
                | A::Count { input, .. } => input,
                A::Item { .. } | A::Implode { .. } => return None,
            };
            of(*input)?;
            Some(N::One)
        },
        AExpr::Function {
            input, function, ..
        } => {
            let n = of_all(&mut input.iter().map(|e| e.node()))?;
            match function {
                IRFunctionExpr::Reverse => Some(n),
                IRFunctionExpr::Unique(_)
                | IRFunctionExpr::DropNulls
                | IRFunctionExpr::DropNans => Some(N::Other),
                IRFunctionExpr::NullCount
                | IRFunctionExpr::Boolean(
                    IRBooleanFunction::Any { .. } | IRBooleanFunction::All { .. },
                ) => Some(N::One),
                _ => {
                    let dtypes = input
                        .iter()
                        .map(|e| exprs.get(e.node()).to_dtype(&ctx).ok());
                    let dtypes: Vec<_> = dtypes.collect::<Option<_>>()?;
                    let literals = vec![None; dtypes.len()];
                    is_simple_function(function, &dtypes, &literals).then_some(n)
                },
            }
        },
        _ => None,
    }
}

/// Whether an expression can have functions of [`fails_only_by_parameters`].
fn has_unchecked_parameters(node: Node, exprs: &Arena<AExpr>) -> bool {
    exprs.iter(node).any(|(_, ae)| match ae {
        #[cfg(feature = "dtype-struct")]
        AExpr::StructEval { .. } => true,
        AExpr::Eval { .. } => true,
        // Trying others too does no harm.
        AExpr::Function { function, .. } => !matches!(
            function,
            IRFunctionExpr::Boolean(_) | IRFunctionExpr::FillNull | IRFunctionExpr::Shift
        ),
        _ => false,
    })
}

/// Whether expressions that can only fail because of their parameters or types do not fail.
pub(super) fn works_on_few_rows(new: &[ExprIR], schema: &Schema, exprs: &Arena<AExpr>) -> bool {
    let nodes: Vec<_> = (new.iter().map(ExprIR::node))
        .filter(|node| has_unchecked_parameters(*node, exprs))
        .collect();
    if nodes.is_empty() {
        return true;
    }
    let mut columns = PlIndexSet::new();
    let mut tried = Vec::with_capacity(nodes.len());
    for node in nodes {
        columns.extend(aexpr_to_leaf_names_iter(node, exprs).cloned());
        let Some(expr) = to_valid_expr(node, exprs) else {
            return false;
        };
        tried.push(expr.alias(format_pl_smallstr!("{}", tried.len())));
    }
    let few_values = |name: &PlSmallStr| {
        let dtype = schema.get(name)?;
        let last = match dtype {
            DataType::String => AnyValue::String("1 a"),
            _ => AnyValue::default_value(dtype, true, 2),
        };
        let values = [
            AnyValue::Null,
            AnyValue::default_value(dtype, false, 0),
            last,
        ];
        Series::from_any_values_and_dtype(name.clone(), &values, dtype, false).ok()
    };
    let Some(columns) = (columns.iter())
        .map(|name| few_values(name).map(Column::from))
        .collect::<Option<Vec<_>>>()
    else {
        return false;
    };
    let df = DataFrame::new(3, columns).map(|df| df.lazy().select(tried));
    df.and_then(|ldf| ldf.collect_with_engine(Engine::InMemory))
        .is_ok()
}
