"""What `python -m acceptance group-by` runs with Polars and with the candidate.

Each case is Python code that both of them evaluate, with these names:

- `pl` and `cs`: the package and its selectors
- `df`: the data of `make_data`, and `other`: a smaller table to join with
- `by_key(df)`: sorts a result by its first columns, the keys
"""

from __future__ import annotations

import datetime as dt
import itertools
import math
import random
from decimal import Decimal
from typing import Any

ROWS = 4000

INTEGERS = ("i8", "i16", "i32", "i64", "i128", "u8", "u16", "u32", "u64", "u128")
FLOATS = ("f16", "f32", "f64", "dense")
NUMBERS = (*INTEGERS, *FLOATS)
# Sums of these have hardly any correct digits, or none, whatever the order is in which the values are
# added. Only the cases that are compared with exact statistics use them for sums.
ILL_CONDITIONED = ("f16", "f64", "big")
TEMPORAL = ("date", "datetime", "datetime_ms", "datetime_tz", "duration", "time")
TEXT = ("str", "bin", "cat", "enum")
NESTED = ("list", "list_str", "arr", "struct")
VALUES = (*NUMBERS, "special", "big", "dec", "bool", *TEMPORAL, *TEXT, *NESTED, "null")


def make_data(pl: Any) -> tuple[Any, Any]:
    """Groups of the key `k` that differ in what makes statistics go wrong.

    `u` has about 1,300 groups of three rows, `s` is a key of strings.
    """
    rng = random.Random(0)
    # The number of rows of each group.
    sizes = {1: 40, 2: 1, 3: 10, 4: 50, 5: 60, 6: 60, 7: 30, 8: 300, 9: 2, 10: 100, 11: 50, 12: 3}
    sizes[None] = 300  # type: ignore[index]
    keys: list[int | None] = [k for k, n in sizes.items() for _ in range(n)]
    keys += [0] * (ROWS - len(keys))
    rng.shuffle(keys)

    seen: dict[int | None, int] = {}
    columns: dict[str, list[Any]] = {name: [] for name in VALUES}
    epoch = dt.datetime(2020, 1, 1)
    words = ["", "a", "b", "ab", "Zebra", "a text that is longer than others", "ünïcödé"]
    limits = {
        name: (-(2 ** (int(name[1:]) - 1)), 2 ** (int(name[1:]) - 1) - 1)
        if name[0] == "i"
        else (0, 2 ** int(name[1:]) - 1)
        for name in INTEGERS
    }
    for key in keys:
        position = seen[key] = seen.get(key, -1) + 1
        n = 7 if key == 4 else rng.randrange(1000)
        is_null = key == 1 or (key == 3 and position != 6) or (key not in (2, 4, 9, 12) and n < 100)

        x = rng.gauss(10, 30)
        match key:
            case 4:
                x = 0.1
            case 5 if n % 5 == 0:
                x = math.nan
            case 6 if n % 5 == 0:
                x = rng.choice([math.inf, -math.inf])
            case 7 if n % 5 == 0:
                x = math.inf
            case 8:
                x = 1e9 + rng.random()
            case 10:
                x = rng.choice([0.0, -0.0, 1.0, 2.0])
            case 11:
                x = rng.choice([1e-300, 1e200, -1e200, 1.0])
        small = max(-60000.0, min(60000.0, x)) if math.isfinite(x) else x
        when = epoch + dt.timedelta(seconds=n * 86_399, microseconds=n)

        values = dict.fromkeys(VALUES)
        if not is_null:
            for name, (low, high) in limits.items():
                values[name] = max(low, min(high, n * 1000 - 400_000 if low else n * 1000))
            values |= {
                "i8": n % 200 - 100,
                "u8": n % 256,
                "i16": n * 50 - 25_000,
                "big": 2**62 + n if key == 8 else rng.randrange(-(2**63), 2**63),
                "f16": small,
                "f32": x if key != 11 else x / 1e180,
                "f64": x,
                "dec": Decimal(n * 7 - 3000).scaleb(-3),
                "bool": n % 3 == 0 if key != 4 else True,
                "date": when.date(),
                "datetime": when,
                "datetime_ms": when,
                "datetime_tz": when,
                "duration": dt.timedelta(microseconds=n * 1_234_567 - 500_000_000),
                "time": (epoch + dt.timedelta(microseconds=n * 80_000_001)).time(),
                "str": words[n % 7] + str(n % 11),
                "bin": (words[n % 7] + str(n % 11)).encode(),
                "cat": f"category {n % 13}",
                "enum": "xyzab"[n % 5],
                "list": [None if i == 2 else n + i for i in range(n % 4)],
                "list_str": [words[(n + i) % 7] for i in range(n % 3)],
                "arr": [n, n * 2],
                "struct": {"x": n % 10, "y": words[n % 3]},
            }
        # The offset of group 8 costs all but the first digits of its variance. Here it is smaller.
        values["dense"] = x if key in (0, 2, 4, 9, 12, None) else rng.random() + 1e4 * (key == 8)
        # Has groups with NaN and infinities, but sums of the others are not hard to compute.
        values["special"] = rng.random() if key in (8, 11) else x
        for name, value in values.items():
            columns[name].append(value)

    dtypes = {
        **{name: getattr(pl, f"Int{name[1:]}") for name in INTEGERS if name[0] == "i"},
        **{name: getattr(pl, f"UInt{name[1:]}") for name in INTEGERS if name[0] == "u"},
        "f16": pl.Float16,
        "f32": pl.Float32,
        "f64": pl.Float64,
        "dense": pl.Float64,
        "special": pl.Float64,
        "big": pl.Int64,
        "dec": pl.Decimal(20, 3),
        "bool": pl.Boolean,
        "date": pl.Date,
        "datetime": pl.Datetime("us"),
        "datetime_ms": pl.Datetime("ms"),
        "datetime_tz": pl.Datetime("ns", "Asia/Taipei"),
        "duration": pl.Duration("us"),
        "time": pl.Time,
        "str": pl.String,
        "bin": pl.Binary,
        "cat": pl.Categorical,
        "enum": pl.Enum(list("abxyz")),
        "list": pl.List(pl.Int64),
        "list_str": pl.List(pl.String),
        "arr": pl.Array(pl.Int64, 2),
        "struct": pl.Struct({"x": pl.Int64, "y": pl.String}),
        "null": pl.Null,
    }
    high = [rng.randrange(ROWS // 3) for _ in keys]
    df = pl.DataFrame(
        {
            "k": pl.Series(keys, dtype=pl.Int64),
            "u": pl.Series([None if u == 0 else u for u in high], dtype=pl.Int32),
            "s": pl.Series([None if u % 50 == 0 else f"key {u % 50}" for u in high]),
            "row": pl.Series(range(ROWS), dtype=pl.Int64),
            "flag": pl.Series([rng.random() < 0.6 for _ in keys]),
            "weight": pl.Series([rng.randrange(1, 9) for _ in keys], dtype=pl.Int64),
            # In order, for windows over time.
            "at": pl.Series([epoch + dt.timedelta(minutes=7 * i) for i in range(ROWS)]),
            **{
                name: pl.Series(values, dtype=pl.Datetime("ns")).dt.replace_time_zone("Asia/Taipei")
                if name == "datetime_tz"
                else pl.Series(values, dtype=dtypes[name], strict=False)
                for name, values in columns.items()
            },
        }
    )
    other = pl.DataFrame(
        {"k": pl.Series([0, 1, 2, 5, 99, None], dtype=pl.Int64), "label": list("abcdef")}
    )
    return df, other


QUANTILES = (0.0, 0.1, 0.25, 0.5, 0.75, 0.99, 1.0)
INTERPOLATIONS = ("nearest", "higher", "lower", "midpoint", "linear", "equiprobable")

WEIGHTED_MEAN = "(C * pl.col('weight')).sum() / pl.col('weight').filter(C.is_not_null()).sum()"
FILTERED_SUMS = [f"C.filter(pl.col('flag')).{f}()" for f in ("sum", "mean", "std")]

# Every aggregation of a column, for every type of column. `C` is the column.
AGGREGATIONS = [
    "C",
    "C.sum()",
    "C.mean()",
    "C.median()",
    "C.min()",
    "C.max()",
    "C.nan_min()",
    "C.nan_max()",
    "C.product()",
    *(f"C.std(ddof={ddof})" for ddof in range(3)),
    *(f"C.var(ddof={ddof})" for ddof in range(3)),
    *(f"C.quantile({q}, {how!r})" for q in QUANTILES for how in INTERPOLATIONS),
    "C.skew()",
    "C.skew(bias=False)",
    "C.kurtosis()",
    "C.kurtosis(bias=False)",
    "C.kurtosis(fisher=False)",
    "C.kurtosis(fisher=False, bias=False)",
    "C.entropy()",
    "C.entropy(base=2, normalize=False)",
    "C.approx_quantile(0.5)",
    "C.count()",
    "C.len()",
    "C.null_count()",
    "C.has_nulls()",
    "C.is_empty()",
    "C.is_empty(ignore_nulls=True)",
    "C.n_unique()",
    "C.approx_n_unique()",
    "C.mode().sort()",
    "C.mode(maintain_order=True)",
    "C.first()",
    "C.last()",
    "C.first(ignore_nulls=True)",
    "C.last(ignore_nulls=True)",
    "C.head(1).item(allow_empty=True)",
    "C.item()",
    "C.get(1, null_on_oob=True)",
    "C.get(-1)",
    "C.arg_min()",
    "C.arg_max()",
    "C.min_by('row')",
    "C.max_by('row')",
    "pl.col('row').min_by(C)",
    "pl.col('row').max_by(C)",
    "C.any()",
    "C.all()",
    "C.any(ignore_nulls=False)",
    "C.all(ignore_nulls=False)",
    "C.bitwise_and()",
    "C.bitwise_or()",
    "C.bitwise_xor()",
    "C.implode()",
    "C.unique().sort()",
    "C.unique(maintain_order=True)",
    "C.unique_counts()",
    "C.value_counts(sort=True).struct.field('count')",
    "C.is_sorted()",
    "pl.corr(C, 'weight')",
    "pl.corr(C, 'weight', method='spearman')",
    "pl.cov(C, 'weight')",
    "pl.cov(C, 'dense', ddof=0)",
    *FILTERED_SUMS,
    WEIGHTED_MEAN,
    "C.filter(pl.col('flag')).median()",
    "C.filter(pl.col('flag')).max()",
    "C.filter(pl.col('flag')).first()",
    "C.filter(pl.col('row') < 0).sum()",
    "C.filter(pl.col('row') < 0).mean()",
    "C.filter(pl.col('row') < 0).min()",
    "C.drop_nulls().len()",
    "C.drop_nulls().first()",
    "C.sort_by('row', descending=True).first()",
    "C.sort().head(3)",
    "C.sort(descending=True, nulls_last=True).first()",
    "C.top_k(3).sort()",
    "C.bottom_k(3).sort()",
    "C.head(2)",
    "C.tail(2)",
    "C.slice(1, 2)",
    "C.slice(-3, 2)",
    "C.slice(-2, 5)",
    "C.head(0)",
    "C.slice(3)",
    "C.head(2).implode().list.concat(C.tail(1).implode())",
    "C.tail(3).first()",
    "C.head(2).len() + C.last().is_null()",
    "C.reverse().first()",
    "C.shift(1).last()",
    "C.fill_null(strategy='forward').last()",
    "C.is_null().sum()",
    "C.is_not_null().mean()",
    "C.is_duplicated().sum()",
    "C.is_unique().sum()",
    "C.is_first_distinct().sum()",
    "C.rank().max()",
    "C.hash().first()",
]

# Statistics that other code computes too, from the definitions.
STATISTICS = {
    "sum": "C.sum()",
    "mean": "C.mean()",
    "min": "C.min()",
    "max": "C.max()",
    "median": "C.median()",
    **{f"std_{ddof}": f"C.std(ddof={ddof})" for ddof in range(3)},
    **{f"var_{ddof}": f"C.var(ddof={ddof})" for ddof in range(3)},
    **{
        f"quantile_{q}_{how}": f"C.quantile({q}, {how!r})"
        for q in QUANTILES
        for how in INTERPOLATIONS
    },
    "skew": "C.skew()",
    "skew_unbiased": "C.skew(bias=False)",
    "kurtosis": "C.kurtosis()",
    "kurtosis_unbiased": "C.kurtosis(bias=False)",
    "kurtosis_pearson": "C.kurtosis(fisher=False)",
    "kurtosis_pearson_unbiased": "C.kurtosis(fisher=False, bias=False)",
    "entropy": "C.entropy()",
    "entropy_2": "C.entropy(base=2, normalize=False)",
    "product": "C.product()",
    "count": "C.count()",
    "len": "C.len()",
    "null_count": "C.null_count()",
    "n_unique": "C.n_unique()",
    "arg_min": "C.arg_min()",
    "arg_max": "C.arg_max()",
    "mode": "C.mode(maintain_order=True)",
    "corr": "pl.corr(C, 'weight')",
    "cov": "pl.cov(C, 'weight')",
    "spearman": "pl.corr(C, 'weight', method='spearman')",
    "weighted_mean": WEIGHTED_MEAN,
}

# Every other method of an expression, on columns that it is for.
EXPRESSIONS = [
    # Arithmetic and functions of single values
    *(
        f"pl.col('f64').{f}()"
        for f in (
            *("abs", "arccos", "arccosh", "arcsin", "arcsinh", "arctan", "arctanh", "cbrt", "ceil"),
            *("cos", "cosh", "cot", "degrees", "erf", "erfc", "exp", "floor", "log", "log10"),
            *("log1p", "neg", "radians", "sign", "sin", "sinh", "sqrt", "tan", "tanh", "truncate"),
            *("is_nan", "is_not_nan", "is_finite", "is_infinite", "round", "drop_nans"),
        )
    ),
    *(
        f"pl.col('f64').{f}(pl.col('weight'))"
        for f in (
            *("add", "sub", "mul", "truediv", "floordiv", "truncdiv", "mod", "pow", "eq", "ne"),
            *("lt", "le", "gt", "ge", "eq_missing", "ne_missing", "x_log_y", "is_close"),
        )
    ),
    *(
        f"pl.col('i64').{f}(pl.col('weight'))"
        for f in (
            "add",
            "sub",
            "mul",
            "truediv",
            "floordiv",
            "truncdiv",
            "mod",
            "and_",
            "or_",
            "xor",
        )
    ),
    *(
        f"pl.col('i64').bitwise_{f}()"
        for f in (
            *("count_ones", "count_zeros", "leading_ones", "leading_zeros"),
            *("trailing_ones", "trailing_zeros"),
        )
    ),
    "pl.col('flag').and_(pl.col('bool'))",
    "pl.col('flag').or_(pl.col('bool')).not_()",
    "pl.col('f64').clip(-5, 5)",
    "pl.col('special').clip(pl.col('special').quantile(0.1), pl.col('special').quantile(0.9)).mean()",
    "pl.col('special').round(2).sum()",
    "pl.col('f64').round_sig_figs(2)",
    "pl.col('f64').is_between(0, 20).sum()",
    "pl.col('f64').is_in([0.0, 1.0]).sum()",
    "pl.col('i64').is_in(pl.col('i64').head(3).implode()).sum()",
    "pl.col('special').fill_nan(0).sum()",
    "pl.col('special').fill_nan(None).mean()",
    "pl.col('special').fill_null(0).mean()",
    "pl.col('special').fill_null(pl.col('special').mean()).std()",
    *(
        f"pl.col('i64').fill_null(strategy={how!r})"
        for how in ("forward", "backward", "min", "max", "mean", "zero", "one")
    ),
    "pl.col('i64').forward_fill(1)",
    "pl.col('i64').backward_fill()",
    "pl.col('i64').cast(pl.Float64).mean()",
    "pl.col('i64').cast(pl.String).max()",
    "pl.col('f64').interpolate()",
    "pl.col('f64').interpolate_by('row')",
    "pl.col('i64').reinterpret(signed=False)",
    "pl.col('cat').to_physical()",
    "pl.col('i8').upper_bound()",
    "pl.col('i8').lower_bound()",
    "pl.col('i64').replace({7000 - 400_000: 0}).sum()",
    "pl.col('enum').replace_strict({'x': 1, 'y': 2}, default=0).sum()",
    # Order
    "pl.col('i64').sort()",
    "pl.col('i64').sort(descending=True, nulls_last=True)",
    "pl.col('row').sort_by('i64', 'row')",
    "pl.col('row').sort_by(['str', 'i64', 'row'], descending=[True, False, False])",
    "pl.col('i64').arg_sort()",
    "pl.col('flag').arg_true()",
    "pl.col('i64').arg_unique()",
    "pl.col('i64').reverse()",
    "pl.col('row').top_k_by('i16', 1)",
    "pl.col('row').bottom_k_by(['weight', 'row'], 4)",
    "pl.col('i64').limit(3)",
    "pl.col('i64').gather([0, -1])",
    "pl.col('i64').gather(pl.col('i64').arg_max().fill_null(0))",
    "pl.col('i64').gather_every(3, 1)",
    "pl.col('i64').search_sorted(0)",
    "pl.col('row').index_of(pl.col('row').max())",
    "pl.col('row').set_sorted().max()",
    *(
        f"pl.col('i16').rank({how!r}, descending={descending})"
        for how in ("average", "min", "max", "dense", "ordinal")
        for descending in (False, True)
    ),
    "pl.col('i64').is_last_distinct().sum()",
    # Neighbours
    "pl.col('i64').shift(-1, fill_value=0)",
    "pl.col('i64').diff()",
    "pl.col('i64').diff(null_behavior='drop')",
    "pl.col('f64').pct_change()",
    "pl.col('i64').peak_max()",
    "pl.col('i64').peak_min()",
    "pl.col('bool').rle()",
    "pl.col('bool').rle_id()",
    *(
        f"pl.col({c!r}).cum_{f}(reverse={reverse})"
        for f in ("count", "max", "min", "prod", "sum")
        for c in ("f64", "i64")
        for reverse in (False, True)
    ),
    "pl.col('dense').cumulative_eval(pl.element().mean())",
    *(f"pl.col('f64').ewm_{f}(span=5)" for f in ("mean", "std", "var")),
    "pl.col('f64').ewm_mean(alpha=0.3, adjust=False, ignore_nulls=True)",
    "pl.col('f64').ewm_sum(alpha=0.3)",
    "pl.col('dense').ewm_mean_by('at', half_life='1d')",
    "pl.col('dense').ewm_sum_by('at', half_life='1d')",
    *(
        f"pl.col('dense').rolling_{f}(5, min_samples=2)"
        for f in (
            *("sum", "mean", "min", "max", "median", "std", "var", "skew", "kurtosis", "rank"),
        )
    ),
    "pl.col('dense').rolling_mean(3, weights=[1, 2, 1], center=True)",
    "pl.col('f64').rolling_quantile(0.3, 'linear', window_size=4)",
    "pl.col('dense').rolling_map(lambda s: s.max(), 3)",
    *(
        f"pl.col('dense').rolling_{f}_by('at', '2d')"
        for f in ("sum", "mean", "min", "max", "median", "std", "var", "rank")
    ),
    "pl.col('dense').rolling_quantile_by('at', '2d', quantile=0.3)",
    "pl.col('dense').sum().rolling('at', period='3d')",
    "pl.col('dense').mean().over('flag')",
    # Divide values into bins
    "pl.col('dense').cut([0, 10], labels=['a', 'b', 'c'])",
    "pl.col('dense').qcut(2, labels=['a', 'b'], allow_duplicates=True)",
    "pl.col('dense').bin_intervals([0, 10, 20], labels=list('abcd'))",
    "pl.col('dense').bin_quantiles([0.2, 0.5], labels=list('abc'))",
    "pl.col('dense').bin_ranks([0.2, 0.5], labels=list('abc'))",
    "pl.col('dense').hist([-100, 0, 10, 100])",
    "pl.col('dense').hist(bin_count=4)",
    "pl.col('cat').value_counts(sort=True).head(1).struct.field('count')",
    "pl.col('enum').value_counts(name='n', normalize=True).sort()",
    # Length
    "pl.col('i64').append(pl.col('weight'))",
    "pl.col('i64').extend_constant(1, 2).sum()",
    "pl.col('i64').repeat_by(pl.col('weight') % 3)",
    "pl.col('list').explode().sum()",
    "pl.col('list').explode(empty_as_null=True).len()",
    "pl.col('i64').dot('weight')",
    "pl.col('dense').dot('dense')",
    "pl.col('i64').reshape((-1, 1)).first()",
    # Random
    "pl.col('i64').sample(fraction=1.0, seed=1).sum()",
    "pl.col('i64').shuffle(seed=1).sum()",
    "pl.col('i64').sample(n=1, seed=1).is_in(pl.col('i64').implode(), nulls_equal=True)",
    # User functions
    "pl.col('dense').map_batches(lambda s: s * 2)",
    "pl.col('dense').map_batches(lambda s: s.sum(), returns_scalar=True)",
    "pl.col('dense').map_elements(lambda x: x + 1, return_dtype=pl.Float64)",
    "pl.map_groups(['dense', 'weight'], lambda s: (s[0] * s[1]).sum(), returns_scalar=True)",
    "pl.col('dense').pipe(lambda e: e.sum())",
    "pl.col('dense').pipe_with_dtype(lambda e, dtype: e.sum())",
    "pl.fold(pl.lit(0.0), lambda a, b: a + b, [pl.col('dense').sum(), pl.col('weight').sum()])",
    # Functions of several columns
    "pl.len()",
    "pl.len() + pl.col('f64').count()",
    "pl.lit(1)",
    "pl.first('i64')",
    "pl.last('i64')",
    "pl.sum('special') / pl.len()",
    "pl.sum_horizontal('special', 'weight').sum()",
    "pl.mean_horizontal('special', 'weight').mean()",
    "pl.max_horizontal(pl.max('f64'), pl.max('weight'))",
    "pl.min_horizontal('dense', 'weight').min()",
    "pl.any_horizontal('flag', 'bool').sum()",
    "pl.all_horizontal('flag', 'bool').sum()",
    "pl.coalesce('special', 'dense').sum()",
    "pl.concat_str(pl.col('str').first(), pl.lit('-'), pl.col('weight').sum())",
    "pl.col('str').str.join('|')",
    "pl.concat_list(pl.col('i64').first(), pl.col('i64').last())",
    "pl.struct('i64', 'str').first()",
    "pl.struct(a=pl.sum('i64'), b=pl.mean('special'))",
    "pl.struct('weight', 'flag').n_unique()",
    "pl.when(pl.col('flag')).then('special').otherwise('weight').sum()",
    "pl.when(pl.col('f64').mean() > 5).then(pl.col('f64').max()).otherwise(pl.col('f64').min())",
    "pl.when(pl.len() > 50).then(pl.col('dense').median())",
    "pl.arg_where(pl.col('flag'))",
    "pl.arg_sort_by('i64', 'row')",
    "pl.int_range(pl.len())",
    "pl.arctan2('dense', 'weight').sum()",
    "pl.linear_space(pl.col('dense').min(), pl.col('dense').max(), 3)",
    "pl.date_range(pl.lit('2020-01-01').str.to_date(), pl.lit('2020-01-03').str.to_date())",
    "pl.format('{}:{}', pl.col('str').first(), pl.len())",
    # Statistics that are put together from others
    "(pl.col('dense') - pl.col('dense').mean()).pow(2).sum()",
    "((pl.col('dense') - pl.col('dense').mean()) / pl.col('dense').std()).abs().max()",
    "pl.col('dense').std() / pl.col('dense').mean()",
    "pl.col('dense').std() / pl.len().sqrt()",
    "pl.col('dense').max() - pl.col('dense').min()",
    "pl.col('dense').quantile(0.75) - pl.col('dense').quantile(0.25)",
    "(pl.col('dense') - pl.col('dense').median()).abs().median()",
    *(
        f"{STATISTICS['weighted_mean'].replace('C', f'pl.col({column!r})')}"
        for column in ("i32", "f32", "f64", "dense")
    ),
    "pl.col('dense').filter(pl.col('dense') > pl.col('dense').mean()).count()",
    "pl.col('dense').filter(pl.col('dense').is_between(*[pl.col('dense').quantile(q) for q in (0.1, 0.9)])).mean()",
    "pl.col('dense').log().mean().exp()",
    "1 / (1 / pl.col('weight')).mean()",
    "pl.col('dense').sort().tail(3).mean()",
    "pl.col('dense').sort_by('row').diff().abs().mean()",
    "pl.col('dense').cum_sum().max()",
    "pl.rolling_corr('dense', 'weight', window_size=5).last()",
    "pl.rolling_cov('dense', 'weight', window_size=5).last()",
    # Text
    *(
        f"pl.col('str').str.{f}"
        for f in (
            *("contains('a').sum()", "len_bytes().sum()", "len_chars().max()", "to_uppercase()"),
            *("to_lowercase().n_unique()", "to_titlecase().first()", "slice(0, 2)", "head(1)"),
            *("starts_with('a').sum()", "ends_with('1').sum()", "count_matches('[a-z]').sum()"),
            *("extract('([0-9]+)').cast(pl.Int64).sum()", "extract_all('[0-9]')", "tail(1)"),
            *("replace('a', 'x')", "replace_all('[a-z]', '')", "split(' ').list.len().sum()"),
            *("strip_chars('a').max()", "zfill(20).min()", "pad_start(20).min()", "reverse()"),
            *("contains_any(['a', 'b']).any()", "find('1')", "strip_prefix('a')", "encode('hex')"),
            *("strip_suffix('1')", "strip_chars_start('a')", "strip_chars_end('1')", "pad_end(9)"),
            *("extract_groups('([a-z]+)')", "extract_many(['a', 'b'])", "find_many(['a', 'b'])"),
            *(
                "replace_many({'a': 'b'})",
                "split_exact('a', 1)",
                "splitn('a', 2)",
                "escape_regex()",
            ),
            "to_integer(strict=False).sum()",
        )
    ),
    "pl.col('bin').bin.size().sum()",
    "pl.col('bin').bin.contains(b'a').sum()",
    "pl.col('cat').cat.len_chars().sum()",
    "pl.col('cat').cat.physical().max()",
    # Time
    *(
        f"pl.col('datetime').dt.{f}"
        for f in (
            *("year().max()", "month().n_unique()", "day().sum()", "hour().mean()", "date().max()"),
            *("weekday().mode().sort()", "truncate('1mo').n_unique()", "round('1d').min()"),
            *("quarter().max()", "week().median()", "ordinal_day().sum()", "time().max()"),
            *("epoch('s').sum()", "timestamp('ms').mean()", "strftime('%Y-%m').max()"),
            *("month_start().min()", "month_end().max()", "offset_by('1mo').max()"),
            *("century().max()", "millennium().max()", "iso_year().max()", "is_leap_year().sum()"),
            *("days_in_month().sum()", "minute().sum()", "second().mean()", "millisecond().sum()"),
            *("microsecond().max()", "nanosecond().max()", "add_business_days(2, roll='forward')"),
            *("is_business_day().sum()", "cast_time_unit('ms').mean()", "to_string('%d').min()"),
            "replace_time_zone('Asia/Taipei').max()",
        )
    ),
    *(
        f"pl.col('duration').dt.total_{unit}().mean()"
        for unit in ("days", "hours", "milliseconds", "microseconds", "nanoseconds")
    ),
    "pl.col('datetime_tz').dt.base_utc_offset().max()",
    "pl.col('datetime_tz').dt.dst_offset().max()",
    "(pl.col('datetime').max() - pl.col('datetime').min()).dt.total_seconds()",
    "pl.col('datetime').sort().diff().mean()",
    "pl.col('duration').dt.total_minutes().sum()",
    "pl.col('datetime_tz').dt.hour().mean()",
    "pl.col('datetime_tz').dt.convert_time_zone('UTC').max()",
    # Nested values
    *(
        f"pl.col('list').list.{f}"
        for f in (
            *(
                "sum()",
                "mean()",
                "max()",
                "min()",
                "len().sum()",
                "first()",
                "last()",
                "get(0, null_on_oob=True)",
            ),
            *("std()", "var()", "median()", "n_unique()", "sort()", "contains(5).any()"),
            *("eval(pl.element() * 2)", "agg(pl.element().sum()).sum()", "head(1).explode().sum()"),
            *("set_union([1])", "set_intersection([5, 6])", "set_difference([5])"),
            "set_symmetric_difference([5])",
        )
    ),
    "pl.col('i64').implode().list.sum()",
    "pl.col('i64').implode().list.mean()",
    "pl.col('list').list.explode().median()",
    "pl.col('arr').arr.sum().sum()",
    "pl.col('arr').arr.max().mean()",
    "pl.col('arr').arr.get(1).std()",
    "pl.col('struct').struct.field('x').mean()",
    "pl.col('struct').struct.field('y').n_unique()",
    "pl.col('struct').struct.json_encode().max()",
    "pl.col('struct').struct.with_fields(z=pl.field('x') * 2).last()",
    "pl.col('struct').struct.rename_fields(['a', 'b']).first()",
]

# Several aggregations at once, which the engine divides in different ways.
COMBINATIONS = [
    "(cs.numeric() - cs.by_name('f16', 'f64', 'big')).sum(), cs.duration().sum(), cs.boolean().sum()",
    "pl.all().count()",
    "pl.all().n_unique()",
    "pl.all().first()",
    "pl.all().last()",
    "pl.all()",
    "(cs.numeric() - cs.by_name('f16', 'f64', 'big')).mean()",
    "(cs.numeric() - cs.by_name('f16', 'f64', 'big')).std()",
    "cs.numeric().median()",
    "(cs.numeric() - cs.by_name('f16', 'f64', 'big')).sum().name.suffix('_sum')",
    "pl.col('f32', 'dense', 'special').var(), cs.integer().max(), cs.string().min()",
    "cs.temporal().mean()",
    "cs.temporal().median(), cs.temporal().min().name.suffix('_min')",
    "pl.sum('special'), pl.mean('dense'), pl.len()",
    "pl.sum('special'), pl.median('dense'), pl.len()",
    "a=pl.sum('special'), b=pl.col('dense').sort(), c=pl.col('i64').cum_sum().last()",
    "a=pl.col('dense').mean(), b=pl.col('dense').mean() * 2, c=pl.col('dense').mean() + pl.len()",
    "**{f'{f}': getattr(pl.col('dense'), f)() for f in "
    "('sum', 'mean', 'median', 'std', 'var', 'min', 'max', 'skew', 'kurtosis', 'n_unique')}",
    "pl.col('f64', 'dense').quantile(0.9).name.prefix('q_')",
    "pl.col('special', 'dense').sum().name.map(str.upper)",
    "pl.all().exclude('list', 'arr', 'struct', 'list_str').max()",
    "[pl.col('dense').quantile(q).alias(str(q)) for q in (0.01, 0.05, 0.5, 0.95, 0.99)]",
    "",
]

# Keys of all types, and several at once.
KEYS = [
    *(repr(name) for name in ("k", "u", "s", *VALUES)),
    "'k', 's'",
    "'k', 'u'",
    "'s', 'cat', 'flag'",
    "['k', 'enum']",
    "'k', 'weight', 'flag', 's'",
    "pl.col('i64') % 10",
    "pl.col('dense').floor() // 20",
    "pl.col('datetime').dt.year()",
    "pl.col('datetime').dt.truncate('1mo')",
    "pl.col('str').str.slice(0, 1)",
    "x=pl.col('k') % 3, y='flag'",
    "pl.col('k').is_null()",
    "pl.col('k') > pl.col('k').mean()",
    "pl.col('dense').cut([0, 10])",
    "pl.struct('k', 'flag')",
    "pl.lit(1)",
    "pl.col('f64').round(0)",
    "'k', pl.col('row') % 2",
    "cs.by_name('k', 'flag')",
    "'missing'",
    "'k', 'k'",
]

# The other methods of a group-by.
METHODS = [
    *(
        f"df.group_by(KEY, maintain_order=True).{f}"
        for f in (
            *("all()", "len()", "len('n')", "first()", "last()", "head()", "head(2)", "tail(1)"),
            "tail()",
        )
    ),
    *(
        f"df.select(pl.col(KEY), 'row', *{NUMBERS}, 'dec', 'bool')"
        f".group_by(KEY, maintain_order=True).{f}"
        for f in (
            "median()",
            "min()",
            "max()",
            "n_unique()",
            "quantile(0.3)",
            "quantile(0.3, 'linear')",
        )
    ),
    *(
        f"df.select(pl.col(KEY), 'row', *{INTEGERS}, 'f32', 'dense', 'special', 'dec', 'bool')"
        f".group_by(KEY, maintain_order=True).{f}"
        for f in ("sum()", "mean()")
    ),
    "df.group_by(KEY, maintain_order=True).having(pl.len() > 2).agg(pl.sum('dense'))",
    "df.group_by(KEY, maintain_order=True).having(pl.mean('dense') > 5, pl.len() > 1).agg('row')",
    "df.group_by(KEY, maintain_order=True).having(pl.median('dense') > 5).agg(pl.std('dense'))",
    "df.group_by(KEY, maintain_order=True).having(pl.len() > 2).len()",
    "df.group_by(KEY, maintain_order=True).map_groups(lambda g: g.head(2))",
    "df.group_by(KEY, maintain_order=True).map_groups(lambda g: g.select(KEY, z='dense').sum())",
    "[(key, g) for key, g in df.group_by(KEY, maintain_order=True)]",
    "[(key, g['dense'].std()) for key, g in df.group_by(KEY, maintain_order=True)]",
    "sorted((str(key), g['row'].sum()) for key, g in df.group_by(KEY))",
    "df.partition_by(KEY)",
    "df.partition_by(KEY, as_dict=True)",
    "df.partition_by(KEY, include_key=False)",
    "[g for _, g in df.group_by(KEY, maintain_order=True).having(pl.len() > 50)]",
    "df.lazy().group_by(KEY, maintain_order=True).agg(pl.mean('dense')).collect()",
    "by_key(df.lazy().group_by(KEY).agg(pl.std('dense')).collect(engine='streaming'))",
    "df.lazy().group_by(KEY, maintain_order=True).agg(pl.median('dense')).head(5).collect()",
    "df.lazy().group_by(KEY).agg(pl.mean('dense')).select(pl.len()).collect()",
    "df.select(pl.col('dense').sum().over(KEY))",
    *(
        f"df.select('row', x=pl.col('dense').{f}.over(KEY))"
        for f in (
            *("mean()", "std()", "var()", "median()", "min()", "max()", "quantile(0.3)", "count()"),
            *("rank()", "cum_sum()", "first()", "last()", "skew()", "kurtosis()", "n_unique()"),
            *("shift(1)", "diff()", "rolling_mean(3)", "len()"),
        )
    ),
    "df.pivot('flag', index=KEY, values='dense', aggregate_function='mean')",
    "df.pivot('flag', index=KEY, values='dense', aggregate_function='median')",
    "df.pivot('enum', index=KEY, values='weight', aggregate_function=pl.element().std())",
    "df.unique(KEY, keep='first', maintain_order=True)",
    "df.unique(KEY, keep='last', maintain_order=True)",
    "df.unique(KEY, keep='none', maintain_order=True)",
]

_TIME_STATISTICS = (
    "pl.len(), sum=pl.sum('dense'), mean=pl.mean('dense'), std=pl.std('dense'), "
    "median=pl.median('dense'), q=pl.quantile('dense', 0.9), first=pl.first('row'), "
    "last=pl.last('row'), n=pl.col('str').n_unique(), min=pl.min('f64'), max=pl.max('f64')"
)
WINDOWS = [
    *(
        f"df.group_by_dynamic('at', every={every!r}{options}).agg({_TIME_STATISTICS})"
        for every in ("1h", "1d", "1w", "1mo")
        for options in (
            "",
            ", period='2d'",
            ", period='3d', offset='-1d', closed='right'",
            ", closed='both', include_boundaries=True",
            ", label='right', closed='none'",
            ", start_by='datapoint'",
            ", start_by='monday'",
            ", group_by='flag'",
            ", group_by=['flag', 'enum'], period='5d'",
        )
    ),
    *(
        f"df.rolling('at', period={period!r}{options}).agg({_TIME_STATISTICS})"
        for period in ("30m", "1d", "1w")
        for options in (
            "",
            ", closed='left'",
            ", closed='both'",
            ", closed='none'",
            ", offset='-3h'",
            ", offset='0h'",
            ", group_by='flag'",
            ", group_by=['flag', 'enum']",
        )
    ),
    *(
        f"df.set_sorted('row').{f}.agg({_TIME_STATISTICS.replace('pl.first', 'pl.max')})"
        for f in (
            "group_by_dynamic('row', every='100i')",
            "group_by_dynamic('row', every='100i', period='250i', group_by='flag')",
            "rolling('row', period='10i')",
        )
    ),
    "[(key, g) for key, g in df.group_by_dynamic('at', every='1w')]",
    "[(key, g) for key, g in df.head(50).rolling('at', period='1h')]",
    "df.group_by_dynamic('at', every='1w').having(pl.len() > 200).agg(pl.sum('dense'))",
    "df.group_by_dynamic('at', every='1w').map_groups(lambda g: g.head(1), schema=None)",
    "df.group_by_dynamic('at', every='1w').agg(pl.col('dense').skew(), k=pl.col('dense').kurtosis())",
]

# Functions that pick one of several rows with the same value of a column. Which one depends on the
# order of the rows, and on what Polars knows about the order of the column.
_PICKS = (
    "first=pl.first('row'), last=pl.last('row'), min_by=pl.col('row').min_by(C), "
    "max_by=pl.col('row').max_by(C), low=pl.col('row').sort_by(C).first(), "
    "high=pl.col('row').sort_by(C).last(), top=pl.col('row').sort_by(C, descending=True).first(), "
    "nulls=pl.col('row').sort_by(C, nulls_last=True).last(), "
    "two=pl.col('row').sort_by(C, 'weight').last(), sum=pl.sum('weight')"
)
_POSITIONS = "arg_min=C.arg_min(), arg_max=C.arg_max()"
_FRAMES = [
    "df",
    "df.sort(C, maintain_order=True)",
    "df.sort(C, descending=True, maintain_order=True)",
]
_SORTABLE = tuple(name for name in VALUES if name != "null")
PICKS = [
    *(
        code.replace("C", repr(column)).replace(f"{column!r}.", f"pl.col({column!r}).")
        for column in _SORTABLE
        for frame in _FRAMES
        for code in (
            f"[by_key({frame}.group_by('k').agg({_PICKS})), "
            f"{frame}.group_by('u', maintain_order=True).agg({_PICKS})]",
            f"{frame}.group_by('u', maintain_order=True).agg({_PICKS}, {_POSITIONS})",
            f"{frame}.select({_PICKS}, {_POSITIONS})",
            f"{frame}.select('row', 'k', "
            "low=pl.col('row').min_by(C).over('k'), high=pl.col('row').max_by(C).over('k'))",
        )
    ),
    # Sorted groups are aggregated by other code.
    *(
        f"{frame}.group_by('k', maintain_order=True).agg({_PICKS})".replace("C", repr(column))
        for column in ("i64", "f64", "str", "cat", "bool", "date", "struct")
        for frame in (
            "df.sort('k', maintain_order=True)",
            "df.sort('k', C, maintain_order=True)",
            "df.sort('k', descending=True).sort('row')",
        )
    ),
    # Other operations between the sort and the group-by
    *(
        code.replace("AGG", _PICKS.replace("C", "'date'"))
        for code in (
            "df.sort('date').filter(pl.col('weight') > 3).group_by('k', maintain_order=True).agg(AGG)",
            "df.sort('date').with_columns(z=pl.col('row') * 2).group_by('k', maintain_order=True).agg(AGG)",
            "df.sort('date').with_columns(pl.col('date').dt.offset_by('1d'))"
            ".group_by('k', maintain_order=True).agg(AGG)",
            "df.sort('date').head(2000).group_by('k', maintain_order=True).agg(AGG)",
            "df.sort('date')[100:3000].group_by('k', maintain_order=True).agg(AGG)",
            "df.sort('date').select('k', 'row', 'weight', day='date')"
            ".group_by('k', maintain_order=True).agg(AGG)".replace(
                "AGG", _PICKS.replace("C", "'day'")
            ),
            "df.sort('date').sort('flag', maintain_order=True)"
            ".group_by('k', maintain_order=True).agg(AGG)",
            "df.sort('date').reverse().group_by('k', maintain_order=True).agg(AGG)",
            "df.sort('date').join(other, on='k', how='left').group_by('k', maintain_order=True).agg(AGG)",
            "pl.concat([df.sort('date'), df]).group_by('k', maintain_order=True).agg(AGG)",
            "df.sort('date').lazy().group_by('k', maintain_order=True).agg(pl.sum('row')).collect()",
            "df.sort('at').group_by_dynamic('at', every='1w').agg(AGG)",
            "df.sort('at').group_by_dynamic('at', every='1w', period='2w').agg(AGG)",
            "df.sort('at').rolling('at', period='1d').agg(AGG)",
            "df.sort('at').group_by_dynamic('at', every='1w').agg(AGG)".replace(
                "AGG", _PICKS.replace("C", "'at'")
            ),
            "df.sort('date').group_by('k', maintain_order=True).agg("
            "n=pl.col('str').approx_n_unique(), q=pl.col('dense').approx_quantile(0.9), "
            "c=pl.corr('dense', 'weight'), b=pl.col('bool').bitwise_and(), AGG)",
            "df.group_by('k', maintain_order=True).agg("
            "x=pl.col('row').max_by(pl.col('weight') // 3), y=pl.col('row').min_by(-pl.col('i16')), "
            "z=pl.col('row').filter(pl.col('flag')).max_by(pl.col('weight').filter(pl.col('flag'))))",
        )
    ),
]

# Sorted by the key or by the values, one aggregation at a time. The sort is not needed for most of
# them, and removed then.
SORTED = [
    f"[by_key({frame}.agg(x={aggregation})) for by in ('k', {column!r})]".replace(
        "C", f"pl.col({column!r})"
    )
    for column in ("dense", "i64", "bool", "str")
    for aggregation in (*AGGREGATIONS, "pl.lit(pl.Series([1]))", "pl.len()")
    for frame in (
        "df.sort(by, maintain_order=True).group_by('k')",
        "df.sort('u', by, descending=True, maintain_order=True).group_by('u')",
    )
]

# Polars returns groups in any order, but always in that of their rows if the key is sorted. The same
# goes for distinct values, which are always in ascending order if they are not text. With nulls, the
# order of text is random.
_TEXT_KEYS = ("s", "str", "bin")
_ORDERED = (
    *("k", "u", "dense", "i8", "u16", "i64", "i128", "f16", "f32", "f64", "dec", "enum"),
    *("date", "datetime", "datetime_ms", "datetime_tz", "duration", "time"),
    *_TEXT_KEYS,
)
_SORTS = (
    "df.sort(C, maintain_order=True)",
    "df.sort(C, descending=True, maintain_order=True)",
    "df.sort(C, nulls_last=True, maintain_order=True)",
    "df.sort(C, 'flag', maintain_order=True)",
)
_FIRST = "pl.len(), pl.first('row')"


def _of_sorted(
    columns: tuple[str, ...], codes: tuple[str, ...], frames: tuple[str, ...]
) -> list[str]:
    return [
        code.replace(
            "SORTED", frame.replace("df", "df.drop_nulls(C)") if is_text else frame
        ).replace("C", repr(column))
        for column in columns
        for is_text in (column in _TEXT_KEYS,)
        for frame in frames
        for code in codes
    ]


ORDERED = [
    *_of_sorted(
        _ORDERED,
        (
            f"SORTED.group_by(C).agg({_FIRST})",
            "SORTED.group_by(C).agg('row')",
            "SORTED.group_by(C).agg(pl.median('weight'), pl.col('row').max() + 1)",
            "SORTED.group_by('u', maintain_order=True).agg(x=pl.col(C).unique())",
            "SORTED.group_by('u', maintain_order=True).agg(x=pl.col(C).unique().first())",
            "SORTED.group_by('u', maintain_order=True).agg(x=pl.col(C).value_counts(sort=True))",
            "SORTED.select(pl.col(C).value_counts(sort=True))",
            "SORTED[C].value_counts(sort=True)",
            "SORTED.select(pl.col('row').top_k_by(C, 20), low=pl.col('row').bottom_k_by(C, 20))",
        ),
        _SORTS,
    ),
    *_of_sorted(
        tuple(column for column in _ORDERED if column not in _TEXT_KEYS),
        ("SORTED.select(pl.col(C).unique())", "SORTED[C].unique()"),
        ("df", *_SORTS),
    ),
    *_of_sorted(
        tuple(column for column in _ORDERED if column not in _TEXT_KEYS),
        (
            "SORTED.group_by('u', maintain_order=True).agg(x=pl.col(C).unique())",
            "SORTED.group_by('u', maintain_order=True).agg(x=pl.col(C).unique().first())",
            "SORTED.group_by('u', maintain_order=True).agg(x=pl.col(C).value_counts(sort=True))",
            "SORTED.select(pl.col(C).value_counts(sort=True))",
            "SORTED[C].value_counts(sort=True)",
            "SORTED.select(pl.col('row').top_k_by(C, 20), low=pl.col('row').bottom_k_by(C, 20))",
        ),
        ("df",),
    ),
    *_of_sorted(
        ("k", "u", "s", "dense"),
        (
            "SORTED.group_by(C).len()",
            "SORTED.group_by(C).first()",
            "SORTED.group_by(C).head(2)",
            "SORTED.group_by(C).tail(1)",
            "SORTED.group_by(C).n_unique()",
            "[key for key, _ in SORTED.group_by(C)]",
            "SORTED.group_by(C).map_groups(lambda group: group.head(1))",
            "[part['row'][0] for part in SORTED.partition_by(C, maintain_order=False)]",
            "SORTED.unique(C).select(C)",
            f"SORTED.unique(C).group_by(C).agg({_FIRST})",
            f"SORTED.group_by(C).having(pl.len() > 2).agg({_FIRST})",
            f"SORTED.group_by(C).agg({_FIRST}).filter(pl.col('len') > 2)",
            f"SORTED.group_by(C).agg({_FIRST}).head(5)",
            f"SORTED.group_by(C).agg({_FIRST})[2:9]",
            f"SORTED.group_by(C).agg({_FIRST}).group_by(C).agg(pl.last('row'))",
            f"SORTED.group_by(C, 'flag', maintain_order=True).agg({_FIRST}).group_by(C).agg(pl.last('row'))",
            f"SORTED.group_by(C).agg({_FIRST})['len'].to_list()",
            f"SORTED.group_by(key=C).agg({_FIRST})",
            f"SORTED.lazy().group_by(C).agg({_FIRST}).collect()",
            f"SORTED.lazy().filter(pl.col('weight') > 3).group_by(C).agg({_FIRST}).collect()",
            f"SORTED.filter(pl.col('weight') > 3).group_by(C).agg({_FIRST})",
            f"SORTED.filter(pl.col('weight') > 3)[10:2000].group_by(C).agg({_FIRST})",
            f"SORTED.with_columns(row=pl.col('row') * 2).group_by(C).agg({_FIRST})",
            f"SORTED.select('row', key=C).group_by('key').agg({_FIRST})",
            f"SORTED.rename({{C: 'key'}}).group_by('key').agg({_FIRST})",
            f"SORTED.with_row_index().group_by(C).agg({_FIRST})",
            f"SORTED.with_columns(n=pl.len().over('flag')).group_by(C).agg({_FIRST})",
        ),
        _SORTS,
    ),
    *(
        f"df.sort('at', descending={descending}).group_by({key}).agg({_FIRST})"
        for descending in (False, True)
        for key in (
            "pl.col('at').dt.truncate('1d')",
            "pl.col('at').dt.truncate('1w')",
            "pl.col('at').dt.date()",
        )
    ),
    *(
        f"df.sort('k').join(other, on='k', how={how!r}).group_by('k').agg({_FIRST})"
        for how in ("inner", "left", "semi", "anti")
    ),
]

# What programs do with the result, here called `r`.
_GROUPED = (
    "(lambda r: STEP)(df.group_by('k', maintain_order=True).agg("
    "pl.len(), total=pl.sum('dense'), mean=pl.mean('dense'), std=pl.std('dense'), "
    "median=pl.median('dense'), rows=pl.col('row').head(3), name=pl.first('str')))"
)
_STEPS = [
    "r",
    "r.sort('mean')",
    "r.sort('total', descending=True, nulls_last=True).head(3)",
    "r.sort(['len', 'k'], descending=[True, False])",
    "r.top_k(3, by='median')",
    "r.bottom_k(3, by='median')",
    "r.filter(pl.col('len') > 50)",
    "r.filter(pl.col('mean') > pl.col('mean').mean())",
    "r.filter(k=0)",
    "r.with_columns(share=pl.col('total') / pl.col('total').sum())",
    "r.with_columns(rank=pl.col('total').rank(descending=True))",
    "r.with_columns(cum=pl.col('len').cum_sum(), diff=pl.col('mean').diff())",
    "r.with_columns(z=(pl.col('mean') - pl.col('mean').mean()) / pl.col('mean').std())",
    "r.with_columns(pl.col('mean', 'std').round(2).name.suffix('_2'))",
    "r.with_columns(pl.col('std').fill_null(0))",
    "r.select(cs.float())",
    "r.select(pl.all().max())",
    "r.select(pl.col('len').sum(), pl.col('total').sum(), pl.col('mean').median())",
    "r.drop('rows').rename({'k': 'key'})",
    "r.join(other, on='k')",
    "r.join(other, on='k', how='left')",
    "r.join(other, on='k', how='left', nulls_equal=True)",
    "r.join(other, on='k', how='anti')",
    "r.join(other, on='k', how='semi')",
    "r.join(other, on='k', how='full', coalesce=True).sort('k')",
    "df.select('row', 'k').join(r.drop('rows'), on='k', how='left').sort('row')",
    "df.select('row', 'k', 'dense').join(r, on='k').filter(pl.col('dense') > pl.col('mean')).sort('row')",
    "r.group_by(pl.col('len') > 50, maintain_order=True).agg(pl.sum('total'), pl.mean('mean'))",
    "r.explode('rows')",
    "r.explode('rows').group_by('k', maintain_order=True).agg(pl.sum('rows'))",
    "r.unpivot(['mean', 'std'], index='k')",
    "r.drop('rows').transpose(include_header=True)",
    "r.drop('rows', 'name').describe()",
    "r.drop_nulls()",
    "r.fill_null(0)",
    "r.fill_nan(None)",
    "r.head(2), r.tail(2), r[1:3], r[-1]",
    "r['mean'], r['len'].sum(), r['total'].mean(), r['median'].max()",
    "r['mean'].to_list(), r['len'].to_numpy().tolist()",
    "r.rows(), r.row(0), r.to_dicts()",
    "r.rows_by_key('k')",
    "r.iter_rows(named=True)",
    "r.to_dict(as_series=False)",
    "r.to_arrow().to_pylist()",
    "r.drop('rows').to_pandas().to_csv()",
    "r.drop('rows').write_csv()",
    "r.write_json()",
    "str(r)",
    "r.shape, r.schema, r.columns, r.n_unique('len'), r.is_empty()",
    "r.with_row_index()",
    "r.unique('len', keep='first', maintain_order=True)",
    "r.vstack(r), pl.concat([r, r])",
    "r.hstack([r['mean'].alias('again')])",
    "r.equals(r.clone()), r.null_count()",
    "r.with_columns(pl.col('total').sum().over(pl.col('len') > 50))",
    "r.pivot('name', index='k', values='mean')",
    "r.reverse()",
    "r.lazy().filter(pl.col('len') > 2).select('k', 'mean').sort('k').collect()",
    "r.select(pl.corr('mean', 'median'))",
    "r.group_by('name', maintain_order=True).len()",
    "r.sql('select k, mean from self where len > 50 order by k')",
]
RESULTS = [_GROUPED.replace("STEP", f"({step})") for step in _STEPS]


def cases() -> dict[str, str]:
    """The code of each case, by a name that is the same as long as the case is."""
    output = {}
    for column, aggregation in itertools.product(VALUES, AGGREGATIONS):
        if column in ILL_CONDITIONED and aggregation in (*FILTERED_SUMS, WEIGHTED_MEAN):
            continue
        output[f"{aggregation} [{column}]"] = _aggregate(
            aggregation.replace("C", f"pl.col({column!r})")
        )
    for expression in EXPRESSIONS:
        output[expression] = _aggregate(expression)
    for aggregation in COMBINATIONS:
        for key in ("'k'", "'u'"):
            code = f"by_key(df.group_by({key}).agg({aggregation}))"
            output[f"{key}: {aggregation}"] = code
    for key in KEYS:
        code = f"df.group_by({key}, maintain_order=True).agg({_TIME_STATISTICS})"
        output[code] = code
        code = f"by_key(df.group_by({key}).agg({_TIME_STATISTICS}))"
        output[code] = code
    for method in METHODS:
        for key in ("'k'", "'u'", "'s'", "['k', 'flag']"):
            code = method.replace("KEY", key)
            output[code] = code
    for code in [*WINDOWS, *PICKS, *SORTED, *ORDERED, *RESULTS]:
        output[code] = code
    return output


def _aggregate(expression: str) -> str:
    # Groups of all sizes and very many groups, each with and without a defined order.
    return (
        f"[by_key(df.group_by('k').agg(x={expression})), "
        f"df.group_by('u', maintain_order=True).agg(x={expression})]"
    )
