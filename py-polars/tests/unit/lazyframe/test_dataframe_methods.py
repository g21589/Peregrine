"""The methods and operators of a DataFrame give the same results for a LazyFrame."""

from __future__ import annotations

import inspect
import io
import operator
import os
import pickle
import sqlite3
import subprocess
import sys
import textwrap
import warnings
from contextlib import closing
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import pereg as pl
import pereg.selectors as cs
from pereg.exceptions import PerformanceWarning
from pereg.testing import assert_frame_equal, assert_series_equal

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from tests.conftest import PlMonkeyPatch

DF = pl.DataFrame(
    {
        "a": [3, 1, 2, 2, None, 5],
        "b": [0.5, None, 2.5, 2.5, 1.0, 4.0],
        "g": ["x", "y", "x", "x", None, "y"],
        "t": [date(2024, 1, d) for d in (1, 2, 4, 4, 9, 12)],
    }
)
NUMBERS = DF.select("a", "b", c=pl.col("a").cast(pl.UInt8))
FULL = pl.DataFrame({"x": [1, 2, 3, 4], "y": [1.5, 2.0, 0.0, 4.0]})
LONG = pl.DataFrame(
    {
        "i": ["one", "one", "two", "two", "one"],
        "k": ["p", "q", "p", "q", "q"],
        "l": [True, False, True, True, True],
        "v": [1, 2, 3, 4, 5],
        "w": [1.5, 2.5, 3.5, 4.5, 5.5],
    }
)
TIMES = pl.DataFrame(
    {
        "time": [datetime(2024, 1, 1, h) for h in (0, 2, 3, 6)],
        "key": ["a", "a", "b", "b"],
        "value": [1, 2, 3, 4],
    }
)
FRAMES = {
    "df": DF,
    "numbers": NUMBERS,
    "full": FULL,
    "long": LONG,
    "times": TIMES,
    "text": DF.select("g", h=pl.col("g") + "!"),
    "one": pl.DataFrame({"a": [7]}),
    "two": pl.DataFrame({"a": [7, 8]}),
    "empty": DF.clear(),
    "nothing": pl.DataFrame(),
}


def _plain(result: Any) -> Any:
    """Read everything that a result needs to be compared."""
    if isinstance(result, pl.LazyFrame):
        schema = result.collect_schema()
        df = result.collect()
        assert df.schema == schema
        return df
    if isinstance(result, dict):
        return {key: _plain(value) for key, value in result.items()}
    if isinstance(result, (list, tuple)):
        return type(result)(map(_plain, result))
    if inspect.isgenerator(result) or hasattr(result, "__next__"):
        return list(map(_plain, result))
    if isinstance(result, io.BytesIO):
        return result.getvalue()
    return result


def _run(code: str, frames: dict[str, Any], tmp_path: Path) -> Any:
    """Run code, and return the value of its last line, or the class of an error."""
    *statements, last = code.strip().split("\n")
    scope = {
        "pl": pl,
        "cs": cs,
        "np": np,
        "io": io,
        "timedelta": timedelta,
        "path": tmp_path,
        **{name: frame.clone() for name, frame in frames.items()},
    }
    try:
        exec("\n".join(statements), scope)
        return _plain(eval(last, scope))
    except Exception as error:
        return type(error)


def _assert_same(result: Any, expected: Any, *, ordered: bool = True) -> None:
    assert type(result) is type(expected), (result, expected)
    if isinstance(expected, pl.DataFrame):
        assert_frame_equal(result, expected, check_row_order=ordered)
    elif isinstance(expected, pl.Series):
        assert_series_equal(result, expected, check_order=ordered)
    elif isinstance(expected, dict):
        assert list(result) == list(expected)
        for key, value in expected.items():
            _assert_same(result[key], value)
    elif isinstance(expected, (list, tuple)):
        assert len(result) == len(expected)
        for a, b in zip(result, expected, strict=True):
            _assert_same(a, b)
    elif isinstance(expected, np.ndarray):
        assert result.dtype == expected.dtype
        np.testing.assert_array_equal(result, expected)
    elif type(expected).__module__.startswith(("pyarrow", "pandas")):
        assert result.equals(expected)
    else:
        assert result == expected


def _compare(code: str, tmp_path: Path, *, ordered: bool = True) -> None:
    expected = _run(code, FRAMES, tmp_path)
    lazy = {name: df.lazy() for name, df in FRAMES.items()}
    _assert_same(_run(code, lazy, tmp_path), expected, ordered=ordered)
    # The result of a query, instead of a DataFrame that is there.
    queries = {
        name: df.lazy().filter(pl.lit(value=True)).with_columns()
        for name, df in FRAMES.items()
    }
    _assert_same(_run(code, queries, tmp_path), expected, ordered=ordered)


def test_every_method_of_a_dataframe() -> None:
    missing = []
    for name, method in vars(pl.DataFrame).items():
        if name.startswith("_") and not name.startswith("__"):
            continue
        if not hasattr(pl.LazyFrame, name):
            missing.append(name)
            continue
        if not inspect.isfunction(method) or name == "__getitem__":
            continue
        lazy = inspect.signature(inspect.getattr_static(pl.LazyFrame, name)).parameters
        for key, parameter in inspect.signature(method).parameters.items():
            assert key in lazy, (name, key)
            # Here the default follows from the other arguments.
            if (name, key) != ("pivot", "maintain_order"):
                assert lazy[key].default == parameter.default, (name, key)
            assert lazy[key].kind == parameter.kind, (name, key)
    assert missing == []


@pytest.mark.filterwarnings("ignore::pereg.exceptions.PerformanceWarning")
@pytest.mark.parametrize(
    "code",
    [
        # Attributes
        "df.height",
        "df.shape",
        "df.width",
        "df.columns",
        "df.dtypes",
        "df.schema",
        "empty.shape",
        "nothing.shape",
        "len(df)",
        "full.sort('x').flags",
        "df.is_empty()",
        "empty.is_empty()",
        "nothing.is_empty()",
        "df.get_column_index('b')",
        "df.get_column_index('zz')",
        "df.columns = list('wxyz')\ndf",
        "df.columns = ['b', 'a', 'g', 't']\ndf",
        "df.columns = ['a']\ndf",
        "df.columns = ['a', 'a', 'b', 'c']\ndf",
        "df.columns = 'abcd'\ndf",
        "df._ipython_key_completions_()",
        "list(df)",
        "list(reversed(df))",
        "list(nothing)",
        "'a' in df",
        # Parts
        "df['a']",
        "df['zz']",
        "df[0]",
        "df[5]",
        "df[6]",
        "df[-6]",
        "df[-7]",
        "empty[0]",
        "empty[-1]",
        "df[0, 'a']",
        "df[-1, 'a']",
        "df[6, 'a']",
        "df[-7, 'a']",
        "df[0, 1]",
        "df[0, -1]",
        "df[0, 4]",
        "df[0, 'zz']",
        "empty[10, 'a']",
        "df[1, ['a', 'g']]",
        "df[6, ['a', 'g']]",
        "df[:, 1]",
        "df[:, 7]",
        "df[:, 'a']",
        "df[:, :]",
        "df[:, 1:]",
        "df[:, 'b':'t']",
        "df[:, 'b':]",
        "df['b':'t']",
        "df[:, [0, 2]]",
        "df[:, []]",
        "df[:, [True, False, True, False]]",
        "df[:, [True, False]]",
        "df[['g', 'a']]",
        "df[['g', 'zz']]",
        "df[['g', 'g']]",
        "df['a', 'b']",
        "df[True, False, True, False]",
        "df[pl.Series(['g', 'a'])]",
        "df[pl.Series([True, False, True, False])]",
        "df[np.array(['g', 'a'])]",
        "df[:2]",
        "df[2:]",
        "df[2:4]",
        "df[:]",
        "df[:-1]",
        "df[-2:]",
        "df[-3:-1]",
        "df[1:-1]",
        "df[-1:2]",
        "df[::2]",
        "df[::-1]",
        "df[1::2]",
        "df[-3::2]",
        "df[4:1:-1]",
        "df[4:1:-2]",
        "df[::0]",
        "df[1:3, 'a']",
        "df[:-1, 'a']",
        "df[1:3, ['a', 'b']]",
        "df[:-2, ['a', 'b']]",
        "df[:-2, 'b':]",
        "df[range(1, 3)]",
        "df[range(4, 0, -2)]",
        "df[range(1, 3), 'a']",
        "df[[0, 3, 3]]",
        "df[[0, -1]]",
        "df[[0, 6]]",
        "df[[]]",
        "df[[0, 3], 'a']",
        "df[[0, 3], ['b']]",
        "df[(0, 3)]",
        "df[pl.Series([1, 2])]",
        "df[pl.Series([1, 2]), 'b']",
        "df[np.array([1, 2])]",
        "df[np.array([1, 2], dtype=np.uint8)]",
        "df[np.array([0.5])]",
        "df[pl.col('a')]",
        "df[None]",
        "df[1.5]",
        "df[0, 1, 2]",
        "one.item()",
        "two.item()",
        "nothing.item()",
        "df.item()",
        "df.item(0, 'a')",
        "df.item(-1, 0)",
        "df.item(2, 1)",
        "df.item(6, 'a')",
        "df.item(-7, 'a')",
        "df.item(0)",
        "df.item(column='a')",
        "df.item(0, 'zz')",
        "df.item(0, 9)",
        "df.row(1)",
        "df.row(-1, named=True)",
        "df.row(6)",
        "df.row(-7)",
        "empty.row(0)",
        "df.row()",
        "df.row(1, by_predicate=pl.col('a') == 1)",
        "df.row(by_predicate=pl.col('a') == 1)",
        "df.row(by_predicate=pl.col('a') == 1, named=True)",
        "df.row(by_predicate=pl.col('a') == 2)",
        "df.row(by_predicate=pl.col('a') == 99)",
        "df.row(by_predicate=5)",
        "df.row(np.int64(-1))",
        "df.row(1.5)",
        "df.row(pl.col('a') == 1)",
        "df.get_column('g')",
        "df.get_column('zz')",
        "df.get_column('zz', default=None)",
        "df.get_column('zz', default=pl.Series('zz', [1]))",
        "df.get_columns()",
        "df.iter_columns()",
        "df.iter_rows()",
        "df.iter_rows(named=True, buffer_size=2)",
        "df.iter_slices(4)",
        "df.rows()",
        "df.rows(named=True)",
        "df.rows_by_key('g')",
        "df.rows_by_key(['g', 'a'], named=True, include_key=True)",
        "df.rows_by_key('t', unique=True)",
        "df.partition_by('g')",
        "df.partition_by('g', 'a', include_key=False)",
        "df.partition_by('g', as_dict=True)",
        "df.to_series()",
        "df.to_series(-1)",
        "df.to_series(7)",
        "df.gather([0, 2])",
        # Changes in place
        "df[0, 'a'] = 9\ndf",
        "df[[0, 1], 'b'] = 9.0\ndf",
        "df[0, 1] = 9.0\ndf",
        "df[:, 'a'] = pl.Series([1, 2, 3, 4, 5, 6])\ndf",
        "df[99, 'a'] = 9\ndf",
        "df['a'] = [1]\ndf",
        "df[[True, False], 'a'] = 1\ndf",
        "df[['a', 'b']] = np.ones((6, 2))\ndf",
        "full[['x', 'y']] = np.ones((4, 2))\nfull",
        "a = df.drop_in_place('a')\n[a, df]",
        "df.drop_in_place('zz')",
        "df.insert_column(0, pl.Series('n', [1, 2, 3, 4, 5, 6]))\ndf",
        "df.insert_column(-1, pl.Series('n', [1, 2, 3, 4, 5, 6]))",
        "df.insert_column(4, pl.col('a').alias('n'))\ndf",
        "df.insert_column(1, pl.Series('n', [1]))",
        "df.insert_column(5, pl.Series('n', [1, 2, 3, 4, 5, 6]))",
        "df.insert_column(0, pl.Series('a', [1, 2, 3, 4, 5, 6]))",
        "df.insert_column(0, 5)",
        "nothing.insert_column(0, pl.Series('n', [], pl.Int8))",
        "df.replace_column(0, pl.Series('n', [1, 2, 3, 4, 5, 6]))\ndf",
        "df.replace_column(-1, pl.Series('n', [1, 2, 3, 4, 5, 6]))\ndf",
        "df.replace_column(0, pl.Series('a', [1, 2, 3, 4, 5, 6]))\ndf",
        "df.replace_column(4, pl.Series('n', [1, 2, 3, 4, 5, 6]))",
        "df.replace_column(0, pl.Series('n', [1, 2]))",
        "df.hstack([pl.Series('n', [1, 2, 3, 4, 5, 6])])",
        "df.hstack([pl.Series('n', [1, 2, 3, 4, 5, 6])], in_place=True)\ndf",
        "df.hstack([])",
        "df.hstack([pl.Series('n', [1, 2])])",
        "df.hstack([pl.Series('a', [1, 2, 3, 4, 5, 6])])",
        "df.hstack(df.rename(str.upper))",
        "nothing.hstack([pl.Series('n', [], pl.Int8)])",
        "df.vstack(df)",
        "df.vstack(df, in_place=True)\ndf",
        "df.vstack(empty)",
        "nothing.vstack(df)",
        "df.vstack(nothing)",
        "df.vstack(numbers)",
        "df.vstack(df.rename({'a': 'z'}))",
        "df.vstack(df.cast({'a': pl.Int8}))",
        "df.vstack([1])",
        "df.extend(df)\ndf",
        "df.extend(df.select('b', 'a', 'g', 't'))",
        "df.rechunk()",
        "df.shrink_to_fit()",
        "df.shrink_to_fit(in_place=True) is df",
        # Other shapes
        "full.transpose()",
        "full.transpose(include_header=True, header_name='n')",
        "df.head(3).transpose(column_names='g')",
        "full.transpose(column_names=['p', 'q', 'r', 's'])",
        "full.transpose(column_names=(f'c{i}' for i in range(9)))",
        "full.transpose(column_names=['p'])",
        "full.unstack(step=2)",
        "full.unstack(step=3, how='horizontal')",
        "df.unstack(step=4, columns=['g', 'a'], fill_values=['-', 0])",
        "df.unstack(step=4, columns=cs.numeric())",
        "df.to_dummies()",
        "df.to_dummies('g', separator=':', drop_first=True)",
        "df.to_dummies(['g', 'a'], drop_nulls=True)",
        "df.to_dummies(cs.string())",
        "df.to_dummies('zz')",
        "df.map_columns('a', lambda s: s * 2)",
        "df.map_columns(['a', 'b'], lambda s, n: s + n, n=3)",
        "df.map_columns(cs.numeric(), lambda s: s.cast(pl.String))",
        "df.map_rows(lambda r: (r[0], r[2]))",
        "df.map_rows(lambda r: r[1], return_dtype=pl.Float32)",
        "df.map_rows(lambda r: 1 / 0)",
        "long.pivot('k', index='i', values='v', aggregate_function='sum')",
        "long.pivot('k', index='i', values='v')",
        "long.pivot('k', values='v', aggregate_function='first')",
        "long.pivot('k', index=['i', 'l'], aggregate_function='max')",
        "long.pivot(['k', 'l'], index='i', values=['w', 'v'], aggregate_function='len')",
        "long.pivot(cs.by_name('k'), index='i', values=cs.numeric(), "
        "aggregate_function=pl.element().max(), separator=':')",
        "long.reverse().pivot('k', index='i', values='v', aggregate_function='sum', "
        "sort_columns=True, column_naming='combine')",
        "long.pivot('k', ['q'], index='i', values='v', aggregate_function='sum', "
        "maintain_order=True)",
        "long.pivot('k', 'q', index='i', values='v')",
        "long.pivot('k')",
        "long.pivot('zz', index='i', values='v')",
        "long.pivot('k', index='i', values='v', aggregate_function='count')",
        "times.upsample('time', every='1h')",
        "times.upsample('time', every='1h', group_by='key', maintain_order=True)",
        "times.upsample('time', every='1h').fill_null(strategy='forward')",
        "times.upsample('time', every='1h').select('value')",
        "times.upsample('value', every='1h')",
        # Samples
        "df.sample(3, seed=1)",
        "df.sample(seed=1)",
        "df.sample(fraction=0.5, seed=2, shuffle=True)",
        "df.sample(9, seed=3, with_replacement=True)",
        "df.sample(9)",
        "df.sample(1, fraction=0.5)",
        "df.sample(pl.Series([2]), seed=4)",
        "df.sample(3, seed=1).select('b')",
        "df.sample(3, seed=1).filter(pl.col('a') > 1).select(pl.len())",
        # Statistics
        "full.corr()",
        "full.corr(label='n')",
        "df.select('a').drop_nulls().corr()",
        "df.corr()",
        "df.product()",
        "numbers.product()",
        "empty.product()",
        "numbers.max_horizontal()",
        "numbers.min_horizontal()",
        "numbers.sum_horizontal()",
        "numbers.sum_horizontal(ignore_nulls=False)",
        "numbers.mean_horizontal(ignore_nulls=False)",
        "df.mean_horizontal()",
        "nothing.sum_horizontal()",
        "nothing.max_horizontal()",
        "numbers.fold(lambda a, b: a + b)",
        "df.is_duplicated()",
        "df.is_unique()",
        "df.n_unique()",
        "df.n_unique('a')",
        "df.n_unique(['a', 'g'])",
        "df.n_unique([])",
        "df.n_unique(pl.col('a') % 2)",
        "df.n_unique('zz')",
        "df.hash_rows()",
        "df.hash_rows(7)",
        "df.is_sorted('t')",
        "df.is_sorted('a')",
        "df.is_sorted(['t', 'a'], descending=[False, True])",
        "df.is_sorted('t', 'b', nulls_last=True)",
        "df.is_sorted('zz')",
        "df.equals(df)",
        "df.equals(df, null_equal=False)",
        "df.equals(numbers)",
        "df.equals(df.head(2))",
        "df.n_chunks()",
        "full.n_chunks('all')",
        "full.estimated_size()",
        "full.estimated_size('kb')",
        "df.glimpse(return_type='string')",
        "df.glimpse(return_type='frame')",
        "df.glimpse(return_type='string', max_items_per_column=2)",
        "df.glimpse(return_type='string', max_items_per_column=0)",
        "df.glimpse(return_type='other')",
        "df.glimpse()",
        # Other formats
        "df.to_struct('s')",
        "df.to_dict()",
        "df.to_dict(as_series=False)",
        "df.to_dicts()",
        "df.to_init_repr()",
        "df.to_init_repr(2)",
        "full.to_numpy()",
        "full.to_numpy(order='c', writable=True)",
        "full.to_numpy(structured=True)",
        "df.to_numpy(allow_copy=False)",
        "np.asarray(full)",
        "np.array(full, dtype=np.float32)",
        "np.sum(full)",
        "df.to_arrow()",
        "df.to_arrow(compat_level=pl.CompatLevel.oldest())",
        "pl.DataFrame(df)",
        "df.to_pandas()",
        "df.to_pandas(use_pyarrow_extension_array=True)",
        # Files
        "df.write_csv()",
        "df.write_csv(separator=';', null_value='-', quote_style='always')",
        "df.write_csv(separator='ab')",
        "df.write_ndjson()",
        "df.write_json()",
        "df.write_json(path / 'x.json')\n(path / 'x.json').read_text()",
        "s = io.StringIO()\ndf.write_csv(s)\ns.getvalue()",
        "s = io.BytesIO()\ndf.write_avro(s, 'snappy')\ns.seek(0)\npl.read_avro(s)",
        "pl.read_ipc(df.write_ipc(None).getvalue())",
        "pl.read_ipc(df.write_ipc(None, compression='zstd').getvalue())",
        "pl.read_ipc_stream(df.write_ipc_stream(None).getvalue())",
        "df.write_parquet(path / 'x')\npl.read_parquet(path / 'x')",
        "df.write_parquet(path / 'x', use_pyarrow=True)\npl.read_parquet(path / 'x')",
        "df.write_parquet(path / 'x', statistics='full', use_pyarrow=True)",
        "df.write_parquet(str(path / 'parts'), partition_by='g')\n"
        "pl.read_parquet(path / 'parts').sort('t', 'b')",
        "s = io.BytesIO()\ndf.write_parquet(s, partition_by='g')",
        "df.write_excel(path / 'x.xlsx')\n"
        "pl.read_excel(path / 'x.xlsx', engine='openpyxl')",
        # Groups
        "[(n, d.sort('t')) for n, d in df.group_by('g', maintain_order=True)]",
        "list(df.group_by(['g', 'a'], maintain_order=True))",
        "list(df.group_by((c for c in ['g', 'a']), maintain_order=True))",
        "list(df.group_by(half=pl.col('b') > 1, maintain_order=True))",
        "list(df.group_by('g', maintain_order=True).having(pl.len() > 1))",
        "list(df.group_by('g', maintain_order=True).having(pl.len() > 1)"
        ".having(pl.col('a').sum() > 6))",
        "df.group_by('g', maintain_order=True).map_groups(lambda d: d.head(1))",
        "df.group_by('g', maintain_order=True)"
        ".map_groups(lambda d: d.select(n=pl.len()))",
        "df.group_by(pl.col('g')).map_groups(lambda d: d)",
        "df.group_by('g').having(pl.len() > 1).map_groups(lambda d: d)",
        "list(times.rolling('time', period='2h'))",
        "list(times.rolling('time', period='2h', group_by='key').having(pl.len() > 1))",
        "list(times.group_by_dynamic('time', every='3h', include_boundaries=True))",
        "times.group_by_dynamic('time', every='3h').map_groups(lambda d: d, None)",
        "times.group_by_dynamic('time', every='3h').map_groups(lambda d: d)",
        "times.rolling('time', period='2h').map_groups(lambda d: d)",
        "next(df.group_by('g'))",
    ],
)
def test_same_result(
    code: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _compare(code, tmp_path)


VALUES = {
    "u8": pl.Series([1, 2, None], dtype=pl.UInt8),
    "i16": pl.Series([-3, 0, 2], dtype=pl.Int16),
    "i64": pl.Series([5, None, -7]),
    "u64": pl.Series([5, 1, 9], dtype=pl.UInt64),
    "f32": pl.Series([0.5, 0.0, None], dtype=pl.Float32),
    "f64": pl.Series([0.1, float("nan"), -2.0]),
    "bool": pl.Series([True, False, None]),
    "str": pl.Series(["a", None, ""]),
    "date": pl.Series([date(2024, 1, 1), None, date(2024, 2, 1)]),
    "datetime": pl.Series([datetime(2024, 1, 1), None, datetime(2024, 2, 1)]),
    "duration": pl.Series([timedelta(1), None, timedelta(2)]),
    "decimal": pl.Series([Decimal("1.5"), None, Decimal("2.25")]),
    "null": pl.Series([None, None, None]),
}
OPERANDS: list[Any] = [
    2,
    0,
    -1,
    300,
    0.5,
    True,
    "x",
    Decimal("1.50"),
    timedelta(1),
    date(2024, 1, 1),
    pl.Series([1, 2, 3], dtype=pl.Int8),
    pl.Series([2]),
    pl.Series([0.5, None, 2.0]),
    pl.Series([1, 2]),
    VALUES["str"],
    VALUES["u64"],
]
ARITHMETIC = [
    operator.add,
    operator.sub,
    operator.mul,
    operator.truediv,
    operator.floordiv,
    operator.mod,
]
COMPARISONS = [
    operator.eq,
    operator.ne,
    operator.gt,
    operator.lt,
    operator.ge,
    operator.le,
]


def _result(function: Callable[[], Any]) -> Any:
    try:
        return _plain(function())
    except pl.exceptions.PolarsError:
        # Many combinations of data types have no result, with various errors.
        return pl.exceptions.PolarsError
    except Exception as error:
        return type(error)


def _assert_same_for(
    op: Callable[[Any, Any], Any], left: pl.DataFrame, right: Any
) -> None:
    expected = _result(lambda: op(left, right))
    if expected is pl.exceptions.PolarsError:
        # Expressions can combine some more data types.
        return
    others = [right]
    if isinstance(right, pl.DataFrame):
        others = [right, right.lazy()]
    for other in others:
        try:
            _assert_same(_result(lambda: op(left.lazy(), other)), expected)  # noqa: B023
        except AssertionError as error:
            msg = f"{op.__name__} of {left.schema} and {right!r}"
            raise AssertionError(msg) from error


@pytest.mark.parametrize("op", ARITHMETIC)
def test_arithmetic_with_a_value(op: Callable[[Any, Any], Any]) -> None:
    frames = [pl.DataFrame({name: s}) for name, s in VALUES.items()]
    # All columns are converted to one data type.
    frames += [
        pl.DataFrame({name: VALUES[name] for name in names})
        for names in [("u8", "f32"), ("i16", "u64"), ("u8", "str"), ("f32", "i64")]
    ]
    frames += [frames[0].clear(), pl.DataFrame()]
    for frame in frames:
        for operand in OPERANDS:
            _assert_same_for(op, frame, operand)


@pytest.mark.parametrize("op", ARITHMETIC)
def test_arithmetic_with_another_frame(op: Callable[[Any, Any], Any]) -> None:
    for a in VALUES.values():
        for b in VALUES.values():
            _assert_same_for(op, pl.DataFrame({"a": a}), pl.DataFrame({"b": b}))
    two = pl.DataFrame({"a": VALUES["i64"], "b": VALUES["f32"]})
    for other in [
        two.select("b", "a"),
        two.head(1),
        two.clear(),
        pl.concat([two, two]),
        two.select("a"),
        pl.DataFrame(),
    ]:
        _assert_same_for(op, two, other)
    with pytest.raises(pl.exceptions.InvalidOperationError, match="2 and 1 columns"):
        op(two.lazy(), two.lazy().select("a")).collect()


@pytest.mark.parametrize("op", COMPARISONS)
@pytest.mark.filterwarnings("ignore:Comparisons with None")
def test_comparisons(op: Callable[[Any, Any], Any]) -> None:
    for a in VALUES.values():
        frame = pl.DataFrame({"a": a})
        for operand in [*OPERANDS, None]:
            _assert_same_for(op, frame, operand)
        for b in VALUES.values():
            _assert_same_for(op, frame, pl.DataFrame({"a": b}))
    two = pl.DataFrame({"a": VALUES["i64"], "b": VALUES["f32"]})
    for other in [
        two,
        two.select("b", "a"),
        two.rename({"a": "c"}),
        two.select("a"),
        pl.DataFrame(),
    ]:
        _assert_same_for(op, two, other)
    with pytest.raises(pl.exceptions.ShapeError):
        op(two.lazy(), two.lazy().head(1)).collect()


@pytest.mark.parametrize(
    "code",
    [
        "3 + numbers",
        "0.5 * numbers",
        "'x' + text",
        "3 + text",
        "2 - numbers",
        "2 / numbers",
        "pl.Series([1, 2, 3, 4]) + full",
        "pl.Series([1, 2, 3, 4]) * full",
        "numbers += 1\nnumbers",
        "numbers * 2 + numbers / 3 - 1",
        "numbers == numbers * 1.0",
        "numbers + [1, 2]",
        "numbers == [1, 2]",
        "numbers > 'a'",
        "5 < numbers",
        "numbers.__eq__(None)",
        "np.int64(3) * full",
        "full * np.float32(3)",
    ],
)
@pytest.mark.filterwarnings("ignore:Comparisons with None")
def test_expressions_of_operators(code: str, tmp_path: Path) -> None:
    _compare(code, tmp_path)


def _counted(df: pl.DataFrame) -> tuple[pl.LazyFrame, list[int]]:
    """Return a query, and a list that grows each time that it runs."""
    runs: list[int] = []

    def count(df: pl.DataFrame) -> pl.DataFrame:
        runs.append(1)
        return df

    return df.lazy().map_batches(count, schema=df.schema), runs


LAZY_OPERATIONS: dict[str, Callable[[Any], Any]] = {
    "arithmetic": lambda lf: (lf + 1) * lf,
    "comparison": lambda lf: lf == lf,
    "columns": lambda lf: lf["x", "y"],
    "rows": lambda lf: lf[[0, 2]],
    "row": lambda lf: lf[-2],
    "slice": lambda lf: lf[:-1],
    "hstack": lambda lf: lf.hstack([pl.Series("n", [1, 2, 3, 4])]),
    "insert_column": lambda lf: lf.clone().insert_column(
        1, pl.Series("n", [1, 2, 3, 4])
    ),
    "vstack": lambda lf: lf.vstack(lf),
    "rechunk": lambda lf: lf.rechunk(),
    "product": lambda lf: lf.product(),
    "sample": lambda lf: lf.sample(2, seed=1),
    "corr": lambda lf: lf.corr(label="n"),
    "transpose": lambda lf: lf.transpose(),
    "unstack": lambda lf: lf.unstack(step=2),
    "to_dummies": lambda lf: lf.to_dummies("x"),
    "map_columns": lambda lf: lf.map_columns("x", lambda s: s + 1),
    "map_rows": lambda lf: lf.map_rows(lambda row: row[0]),
    "pivot": lambda lf: lf.pivot("x", values="y", index="y"),
    "map_groups": lambda lf: lf.group_by("x").map_groups(lambda df: df),
}
# The data has to be read to find out the columns.
SCHEMA_FROM_DATA = {
    "transpose",
    "unstack",
    "to_dummies",
    "map_columns",
    "map_rows",
    "pivot",
    "map_groups",
}


@pytest.mark.may_fail_lazy_schema  # It would run the queries another time.
@pytest.mark.parametrize("name", LAZY_OPERATIONS)
def test_nothing_runs_before_it_is_needed(name: str) -> None:
    lf, runs = _counted(FULL)
    result = LAZY_OPERATIONS[name](lf)
    assert isinstance(result, pl.LazyFrame)
    assert runs == []
    schema = result.collect_schema()
    assert len(runs) == (name in SCHEMA_FROM_DATA)
    # What was found out for the schema is not computed again.
    df = result.collect()
    assert df.schema == schema
    assert len(runs) <= 2 if name == "vstack" else len(runs) == 1
    # Like any other query, it runs again.
    runs.clear()
    assert result.collect().shape == df.shape
    assert runs


@pytest.mark.parametrize("name", LAZY_OPERATIONS)
def test_operations_within_a_longer_query(name: str) -> None:
    operation = LAZY_OPERATIONS[name]
    lf, _ = _counted(FULL)
    expected = operation(FULL)
    last = expected.columns[-1]

    def query(frame: Any) -> Any:
        return (
            frame.with_row_index("row")
            .select("row", pl.col(last))
            .filter(pl.col("row") < 3)
        )

    ordered = name != "map_groups"
    for engine in ("in-memory", "streaming"):
        result = operation(lf).collect(engine=engine)
        assert_frame_equal(result, expected, check_row_order=ordered)
        if ordered:
            part = query(operation(lf)).collect(engine=engine)
            assert_frame_equal(part, query(expected))
    first, second = pl.collect_all([operation(lf), operation(lf).select(pl.len())])
    assert_frame_equal(first, expected, check_row_order=ordered)
    assert second.item() == expected.height


@pytest.mark.may_fail_lazy_schema
def test_operations_read_only_the_columns_they_need() -> None:
    wanted: list[list[str] | None] = []

    def scan(
        with_columns: list[str] | None,
        predicate: pl.Expr | None,
        n_rows: int | None,
        batch_size: int | None,
    ) -> Iterator[pl.DataFrame]:
        wanted.append(with_columns)
        df = LONG if with_columns is None else LONG.select(with_columns)
        yield df if n_rows is None else df.head(n_rows)

    lf = pl.io.plugins.register_io_source(scan, schema=LONG.schema)
    lf.sample(2, seed=1).select("v").collect()
    lf[:-1].select("w").collect()
    lf.pivot("k", index="i", values="v", aggregate_function="sum").collect()
    lf.unstack(step=3, columns="l").collect()
    lf.get_column("i")
    lf["k"]
    lf[2, "v"]
    lf.is_sorted("i", "v")
    lf.n_unique("l")
    lf.item(0, 1)
    assert [sorted(names or ["all"]) for names in wanted] == [
        ["v"],
        ["w"],
        ["i", "k", "v"],
        ["l"],
        ["i"],
        ["k"],
        ["v"],
        ["i", "v"],
        ["l"],
        ["k"],
    ]


def test_sample_is_the_same_within_a_query() -> None:
    sample = pl.LazyFrame({"a": range(1000)}).sample(10)
    joined = sample.join(sample, on="a", how="full").collect()
    assert joined.shape == (10, 2)
    assert joined.null_count().row(0) == (0, 0)
    # Each run draws other rows.
    assert not sample.collect().sort("a").equals(sample.collect().sort("a"))


def test_changes_in_place_do_not_reach_other_queries() -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    copy = lf.clone()
    sample = lf.sample(3, seed=0)
    groups = lf.group_by("a", maintain_order=True)
    stacked = copy.vstack(lf)
    assert lf.extend(lf) is lf
    assert lf.drop_in_place("b").to_list() == [4, 5, 6, 4, 5, 6]
    lf[0, "a"] = 9
    assert lf.collect().to_dict(as_series=False) == {"a": [9, 2, 3, 1, 2, 3]}
    for other in (copy, sample):
        assert other.collect().shape == (3, 2)
    assert stacked.collect().shape == (6, 2)
    assert [df.shape for _, df in groups] == [(1, 2)] * 3
    # An operation on the whole frame, and then another change.
    changed = pl.LazyFrame({"a": [1, 2, 3]}).sample(3, seed=0)
    changed.insert_column(0, pl.Series("n", [1, 2, 3]))
    assert changed.collect().columns == ["n", "a"]


def test_changes_in_place_hold_nothing() -> None:
    column = pl.Series("n", [1, 2, 3])
    before = sys.getrefcount(column)
    lf = pl.LazyFrame({"a": [1, 2, 3]})
    lf.insert_column(0, column)
    lf.replace_column(0, column)
    lf[0, "n"] = 5
    lf.extend(lf)
    assert lf.collect().shape == (6, 2)
    del lf
    assert sys.getrefcount(column) == before


def test_replace_column_with_the_name_of_another_one() -> None:
    # A DataFrame has two columns of this name then, which breaks most operations.
    lf = pl.LazyFrame({"a": [1, 2], "b": [3, 4]})
    with pytest.raises(pl.exceptions.DuplicateError):
        lf.replace_column(0, pl.Series("b", [5, 6])).collect()


def test_lengths_give_a_warning() -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3]})
    for get, expected in [
        (lambda: lf.height, 3),
        (lambda: lf.shape, (3, 1)),
        (lambda: len(lf), 3),
    ]:
        with pytest.warns(PerformanceWarning, match="runs the query"):
            assert get() == expected
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(list(lf)) == 1
        assert not lf.is_empty()
        assert lf.item(1, "a") == 2
    with pytest.raises(TypeError, match="truth value of a LazyFrame is ambiguous"):
        bool(lf)


def test_glimpse_returns_the_lazyframe(capsys: pytest.CaptureFixture[str]) -> None:
    lf, runs = _counted(DF)
    assert lf.glimpse(return_type="self") is lf
    assert len(runs) == 1
    DF.glimpse()
    printed = capsys.readouterr().out
    assert printed[: len(printed) // 2] == printed[len(printed) // 2 :]


@pytest.mark.parametrize("name", LAZY_OPERATIONS)
def test_serialize(name: str) -> None:
    result = LAZY_OPERATIONS[name](FULL.lazy())
    copy = pickle.loads(pickle.dumps(result))
    assert_frame_equal(
        copy.collect(), result.collect(), check_row_order=name != "map_groups"
    )


def test_operations_on_files_and_large_results(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("PEREG_DEFER_MIN_MB", "0")
    plmonkeypatch.setenv("PEREG_COMPRESS_MIN_MB", "0")
    df = pl.DataFrame({"a": range(5000), "b": [i % 7 for i in range(5000)]})
    df.write_parquet(tmp_path / "x.parquet", row_group_size=500)
    scan = pl.scan_parquet(tmp_path / "x.parquet")
    for lf in (scan, scan.filter(pl.col("a") >= 0)):
        assert_frame_equal(lf[:-1].collect(), df[:-1])
        assert_frame_equal(lf.sample(9, seed=1).collect(), df.sample(9, seed=1))
        assert_frame_equal(
            lf.sample(4000, seed=1).filter(pl.col("b") == 1).collect(),
            df.sample(4000, seed=1).filter(pl.col("b") == 1),
        )
        assert_frame_equal(
            lf.unstack(step=2500).select("b_1", "a_0").tail(3).collect(),
            df.unstack(step=2500).select("b_1", "a_0").tail(3),
        )
        # No rows are left.
        for none in (lf.filter(pl.col("a") < 0)[:-1], lf.sample(0), lf[:-5000]):
            result = none.with_columns(c=pl.col("a") + 1).collect()
            assert_frame_equal(result, df.clear().with_columns(c=pl.col("a") + 1))
        assert lf[4999, "a"] == 4999
        assert lf.row(-5000) == (0, 0)
        assert lf.rows() == df.rows()
        assert_frame_equal(
            pl.concat(rows for _, rows in lf.group_by("b", maintain_order=True)),
            pl.concat(rows for _, rows in df.group_by("b", maintain_order=True)),
        )


@pytest.mark.parametrize(
    "use",
    [
        lambda lf: lf.select(lf),
        lambda lf: lf.with_columns(lf),
        lambda lf: lf.sort(lf),
        lambda lf: lf.group_by(lf),
        lambda lf: pl.struct(lf),
        lambda lf: pl.col("a").is_in(lf),
        lambda lf: pl.lit(lf),
    ],
)
def test_no_expression(use: Callable[[pl.LazyFrame], Any]) -> None:
    def fail(df: pl.DataFrame) -> pl.DataFrame:
        pytest.fail("the query runs")

    # This is probably a mistake, and should not run the query.
    with pytest.raises(TypeError, match="value of type LazyFrame"):
        use(pl.LazyFrame({"a": [1, 2]}).map_batches(fail))


def test_constructors() -> None:
    assert_frame_equal(pl.DataFrame(DF.lazy()), DF)
    assert_frame_equal(
        pl.DataFrame(DF.lazy(), schema_overrides={"a": pl.Float32}),
        pl.DataFrame(DF, schema_overrides={"a": pl.Float32}),
    )
    assert_frame_equal(pl.LazyFrame(DF.lazy()).collect(), DF)
    assert_series_equal(pl.Series(DF.lazy()), pl.Series(DF))
    assert_series_equal(pl.Series(DF.lazy().select("a")), pl.Series(DF.select("a")))
    assert_series_equal(
        pl.Series("x", DF.lazy().select("a"), dtype=pl.Int8),
        pl.Series("x", DF.select("a"), dtype=pl.Int8),
    )


def test_without_other_threads() -> None:
    # Operations run queries while another one is planned or runs.
    code = """
        import pereg as pl

        lf = pl.LazyFrame({"a": [1, 2, 3, 4], "b": list("xyxy")})
        part = lf[:-1].sample(3, seed=0)
        wide = part.pivot("b", index="a", values="a", aggregate_function="sum")
        query = wide.join(part, on="a").with_columns(pl.col("x").fill_null(0))
        for engine in ("in-memory", "streaming"):
            assert query.collect(engine=engine).shape == (3, 4)
        assert query.lazy().collect(background=True).fetch_blocking().shape == (3, 4)
        """
    subprocess.run(
        [sys.executable, "-W", "ignore", "-c", textwrap.dedent(code)],
        check=True,
        timeout=120,
        env={**os.environ, "PEREG_MAX_THREADS": "1"},
    )


def test_write_clipboard_and_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copied: list[str] = []
    monkeypatch.setattr("pereg.dataframe.frame._write_clipboard_string", copied.append)
    FULL.lazy().write_clipboard(separator=",")
    assert copied == [FULL.write_csv()]

    uri = f"sqlite:///{tmp_path / 'x.db'}"
    pytest.importorskip("sqlalchemy")
    assert FULL.lazy().write_database("t", uri, engine="sqlalchemy") == 4
    with closing(sqlite3.connect(tmp_path / "x.db")) as connection:
        assert_frame_equal(pl.read_database("SELECT * FROM t", connection), FULL)
