"""Every operation of the public API on its own, as one line of code.

`python -m acceptance bench --operations` compares the memory, speed and output of each, and
`python -m acceptance.tables` writes the results into the README. `test_operations.py` checks that
no public method or function of Polars is missing here, except for those in `NOT_MEASURED`.

The code of an operation is what the README shows. It runs in the directory with the files, and
uses the tables below, which it reads first:
"""

from __future__ import annotations

import datetime as dt
import os
import re
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from acceptance.queries import Lazy, Query

TABLES = {
    "df": "fact.parquet",
    "dim": "dim.parquet",
    "types": "types.parquet",
    "text": "text.parquet",
    "nested": "nested.parquet",
}


@dataclass(frozen=True)
class Section:
    title: str
    template: str
    """What surrounds the code of each operation, unless it starts with a table. `{}` stands for
    the code."""
    prefix: str
    """What the names of the operations start with, if they do not contain a dot."""
    operations: dict[str, str | tuple[str, ...]]
    """The code for each name of the API. Several pieces of code are measured one by one."""
    unordered: frozenset[str] = field(default_factory=frozenset)
    """Names whose results have no order that Polars documents. `*` stands for all."""

    def full(self, code: str) -> str:
        """The whole line of code."""
        return (
            code if code.startswith(tuple(f"{t}." for t in TABLES)) else self.template.format(code)
        )

    def __iter__(self) -> Iterator[tuple[str, str, bool]]:
        """The name, the code and whether the result is ordered, for each operation."""
        for key, codes in self.operations.items():
            name = key if "." in key else self.prefix + key
            for i, code in enumerate((codes,) if isinstance(codes, str) else codes):
                ordered = not self.unordered & {"*", key, code}
                yield name if i == 0 else f"{name}:{i + 1}", code, ordered


# Statistics of each group. Any of them can follow a `group_by`.
STATISTICS = (
    'pl.col("price").sum()',
    'pl.col("price").mean()',
    'pl.col("price").median()',
    'pl.col("price").min()',
    'pl.col("price").max()',
    'pl.col("price").std()',
    'pl.col("price").var()',
    'pl.col("price").quantile(0.9)',
    'pl.col("price").skew()',
    'pl.col("price").kurtosis()',
    'pl.col("price").product()',
    'pl.col("price").count()',
    'pl.col("price").null_count()',
    'pl.col("price").has_nulls()',
    'pl.col("price").n_unique()',
    'pl.col("price").approx_n_unique()',
    'pl.col("price").first()',
    'pl.col("price").last()',
    'pl.col("price").arg_min()',
    'pl.col("price").arg_max()',
    'pl.col("price").min_by("id")',
    'pl.col("price").max_by("id")',
    'pl.col("price").sort_by("ts").last()',
    'pl.col("price").top_k(3)',
    'pl.col("price").bottom_k(3)',
    'pl.col("price").head(3)',
    'pl.col("price").tail(3)',
    'pl.col("price").implode()',
    'pl.col("price").sort()',
    'pl.col("price").cum_sum()',
    'pl.col("price").rank()',
    'pl.col("price").filter(pl.col("qty") > 50).sum()',
    '(pl.col("price") * pl.col("qty")).sum()',
    '(pl.col("qty") > 98).any()',
    '(pl.col("qty") > 1).all()',
    'pl.col("qty").mode().min()',
    'pl.col("qty").entropy()',
    'pl.col("qty").bitwise_and()',
    'pl.col("qty").bitwise_or()',
    'pl.col("qty").bitwise_xor()',
    'pl.corr("price", "qty")',
    'pl.cov("price", "qty")',
    'pl.col("category").n_unique()',
    'pl.col("category").max()',
    'pl.col("category").first()',
    "pl.len()",
)

SECTIONS = (
    Section(
        "Reading files",
        "{}",
        "pl.",
        {
            "read_parquet": (
                'pl.read_parquet("fact.parquet")',
                'pl.read_parquet("fact.parquet", columns=["id", "price"])',
                'pl.read_parquet("fact_parts/*.parquet")',
            ),
            "read_csv": (
                'pl.read_csv("fact.csv")',
                'pl.read_csv("fact.csv", columns=["id", "price"])',
            ),
            "read_ipc": 'pl.read_ipc("fact.arrow")',
            "read_ipc_stream": 'pl.read_ipc_stream("fact.arrows")',
            "read_ndjson": 'pl.read_ndjson("fact.ndjson")',
            "read_json": 'pl.read_json("fact.json")',
            "read_lines": 'pl.read_lines("fact.csv")',
            "read_avro": 'pl.read_avro("fact.avro")',
            "read_database": 'pl.read_database("SELECT * FROM fact", sqlite3.connect("fact.sqlite"))',
        },
    ),
    Section(
        "Writing files, and converting to and from other formats",
        "{}",
        "DataFrame.",
        {
            "write_parquet": 'df.write_parquet("out.parquet")',
            "write_csv": 'df.write_csv("out.csv")',
            "write_ipc": 'df.write_ipc("out.arrow")',
            "write_ipc_stream": 'df.write_ipc_stream("out.arrows")',
            "write_ndjson": 'df.write_ndjson("out.ndjson")',
            "write_json": 'df.write_json("out.json")',
            "write_avro": 'df.write_avro("out.avro")',
            "serialize": "len(df.serialize())",
            "deserialize": "pl.DataFrame.deserialize(io.BytesIO(df.serialize()))",
            "to_arrow": "df.to_arrow()",
            "to_pandas": "df.to_pandas()",
            "to_numpy": 'df.select("id", "price", "qty").to_numpy()',
            "Series.to_numpy": 'df["price"].to_numpy()',
            "Series.to_pandas": 'df["price"].to_pandas()',
            "Series.to_arrow": 'df["price"].to_arrow()',
            "Series.to_list": 'df["price"].to_list()',
            "to_dict": "df.to_dict()",
            "to_dicts": "df.head(1_000_000).to_dicts()",
            "to_struct": "df.to_struct()",
            "to_series": "df.to_series(3)",
            "to_init_repr": "df.to_init_repr()",
            "rows": "df.head(1_000_000).rows()",
            "rows_by_key": 'df.head(1_000_000).rows_by_key("key_low")',
            "iter_rows": 'sum(qty for (qty,) in df.select("qty").iter_rows())',
            "iter_slices": 'sum(part["qty"].sum() for part in df.iter_slices(100_000))',
            "iter_columns": "[column.null_count() for column in df.iter_columns()]",
            "pl.from_arrow": "pl.from_arrow(df.to_arrow())",
            "pl.from_pandas": "pl.from_pandas(df.to_pandas())",
            "pl.from_numpy": 'pl.from_numpy(df.select("id", "qty").to_numpy(), schema=["id", "qty"])',
            "pl.from_dataframe": 'pl.from_dataframe(df.select("id", "price").to_arrow())',
            "pl.from_dict": "pl.from_dict(df.to_dict())",
            "pl.from_dicts": "pl.from_dicts(df.head(1_000_000).to_dicts())",
            "pl.from_records": 'pl.from_records(df.head(1_000_000).rows(), orient="row")',
            "pl.json_normalize": 'pl.json_normalize(df.select("id", "qty").head(1_000_000).to_dicts())',
        },
    ),
    Section(
        "DataFrames: rows and columns",
        "{}",
        "DataFrame.",
        {
            "filter": (
                'df.filter(pl.col("price") > 50)',
                'df.filter(pl.col("category") == "category_7")',
                'df.filter(pl.col("user").str.contains("99"))',
                'df.filter(pl.col("price") > pl.col("price").mean())',
                'df.filter(df["price"] > 50)',
            ),
            "remove": 'df.remove(pl.col("price") > 50)',
            "select": (
                'df.select("id", "price")',
                'df.select(total=pl.col("price") * pl.col("qty"))',
            ),
            "select_seq": 'df.select_seq(total=pl.col("price") * pl.col("qty"))',
            "with_columns": 'df.with_columns(total=pl.col("price") * pl.col("qty"))',
            "with_columns_seq": 'df.with_columns_seq(total=pl.col("price") * pl.col("qty"))',
            "with_row_index": "df.with_row_index()",
            "drop": 'df.drop("user", "category")',
            "drop_in_place": 'df.drop_in_place("user")',
            "get_column": 'df.get_column("price")',
            "get_columns": "df.get_columns()",
            "insert_column": 'df.insert_column(0, (pl.col("qty") * 2).alias("double"))',
            "replace_column": 'df.replace_column(4, df["qty"] * 2)',
            "hstack": 'df.hstack(df.select(double=pl.col("qty") * 2))',
            "cast": 'df.cast({"qty": pl.Float64, "id": pl.String})',
            "match_to_schema": "df.match_to_schema(df.schema)",
            "map_columns": 'df.map_columns("price", lambda column: column * 2)',
            "map_rows": "df.head(1_000_000).map_rows(lambda row: (row[0], row[4] * 2))",
            "sort": (
                'df.sort("price")',
                'df.sort("key_high")',
                'df.sort("user")',
                'df.sort("key_low", "price", descending=[False, True])',
                'df.select("price").sort("price")',
            ),
            "is_sorted": 'df.is_sorted("ts")',
            "top_k": 'df.top_k(100, by=["price", "id"])',
            "bottom_k": 'df.bottom_k(100, by=["price", "id"])',
            "reverse": "df.reverse()",
            "head": "df.head(1000)",
            "tail": "df.tail(1000)",
            "slice": "df.slice(df.height // 4, df.height // 2)",
            "gather": "df.gather(np.arange(0, df.height, 3)[::-1])",
            "gather_every": "df.gather_every(3)",
            "row": ("df.row(1000)", 'df.row(by_predicate=pl.col("id") == 1000)'),
            "item": 'df.item(1000, "price")',
            "sample": (
                "df.sample(fraction=0.1, seed=1)",
                "df.sample(fraction=1.0, shuffle=True, seed=1)",
            ),
            "shift": "df.shift(1)",
            "unique": (
                'df.unique("key_low")',
                'df.unique("user", keep="first", maintain_order=True)',
                "df.unique()",
            ),
            "n_unique": ('df.n_unique("user")', "df.n_unique()"),
            "is_duplicated": 'df.select("key_high", "qty").is_duplicated()',
            "is_unique": 'df.select("key_high", "qty").is_unique()',
            "drop_nulls": "df.drop_nulls()",
            "drop_nans": "df.drop_nans()",
            "fill_null": ("df.fill_null(0)", 'df.fill_null(strategy="forward")'),
            "fill_nan": "df.fill_nan(0)",
            "interpolate": 'df.select("id", "price").interpolate()',
            "null_count": "df.null_count()",
            "count": "df.count()",
            "sum": 'df.select("price", "qty").sum()',
            "mean": 'df.select("price", "qty").mean()',
            "median": 'df.select("price", "qty").median()',
            "min": "df.min()",
            "max": "df.max()",
            "std": 'df.select("price", "qty").std()',
            "var": 'df.select("price", "qty").var()',
            "quantile": 'df.select("price", "qty").quantile(0.9)',
            "product": 'df.select("price", "qty").product()',
            "corr": 'df.select("price", "qty", "key_low").drop_nulls().corr()',
            "describe": "df.describe()",
            "sum_horizontal": 'df.select("price", "qty", "key_low").sum_horizontal()',
            "mean_horizontal": 'df.select("price", "qty", "key_low").mean_horizontal()',
            "min_horizontal": 'df.select("price", "qty", "key_low").min_horizontal()',
            "max_horizontal": 'df.select("price", "qty", "key_low").max_horizontal()',
            "fold": 'df.select("price", "qty", "key_low").fold(lambda a, b: a + b)',
            "hash_rows": "df.hash_rows()",
            "equals": 'df.equals(pl.read_parquet("fact.parquet"))',
            "estimated_size": "df.estimated_size()",
            "rechunk": "df.rechunk()",
            "shrink_to_fit": "df.shrink_to_fit()",
            "glimpse": 'df.glimpse(return_type="string")',
            "pivot": (
                'df.pivot("key_low", index="category", values="price", aggregate_function="mean")'
            ),
            "unpivot": 'df.unpivot(on=["price", "qty"], index="id")',
            "unstack": 'df.select("price").unstack(step=df.height // 10)',
            "transpose": 'df.select("price", "qty").head(1000).transpose()',
            "to_dummies": 'df.select("category").to_dummies()',
            "explode": 'nested.select("id", "numbers").explode("numbers")',
            "unnest": 'nested.select("id", "point").unnest("point")',
            "upsample": (
                'df.select("ts", "price").unique("ts", keep="first", maintain_order=True)'
                '.upsample("ts", every="1s")'
            ),
            "partition_by": 'df.partition_by("category")',
            "sql": (
                'df.sql("SELECT category, MAX(price) FROM self GROUP BY category ORDER BY category")'
            ),
        },
        frozenset({"top_k", "bottom_k", "pivot", "unpivot", 'df.unique("key_low")', "df.unique()"}),
    ),
    Section(
        "Joins, and putting tables together",
        "{}",
        "DataFrame.",
        {
            "join": (
                'df.join(dim, on="key_high")',
                'df.join(dim, on="key_high", how="left")',
                'df.join(dim, on="key_high", how="right")',
                'df.join(dim, on="key_high", how="full")',
                'df.join(dim, on="key_high", how="semi")',
                'df.join(dim, on="key_high", how="anti")',
                'df.head(10_000).join(dim.head(1_000), how="cross")',
                'df.join(df.group_by("user").len(), on="user")',
            ),
            "join_asof": (
                'df.join_asof(df.gather_every(10).select("ts", last="price"), on="ts")',
                (
                    'df.join_asof(df.gather_every(10).select("ts", "key_low", last="price"), '
                    'on="ts", by="key_low")'
                ),
            ),
            "join_where": (
                'df.join_where(pl.DataFrame({"low": [0, 90], "high": [10, 100]}), '
                'pl.col("qty") >= pl.col("low"), pl.col("qty") < pl.col("high"))'
            ),
            "update": 'df.update(dim.select("key_high", price="weight"), on="key_high")',
            "merge_sorted": 'df.merge_sorted(df.gather_every(3), key="id")',
            "vstack": "df.vstack(df)",
            "extend": "df.head(df.height // 2).extend(df.tail(df.height // 2))",
            "pl.concat": (
                "pl.concat([df, df])",
                'pl.concat([df, dim], how="diagonal")',
                'pl.concat([df, dim], how="diagonal_relaxed")',
                'pl.concat([df, df.select(double=pl.col("qty") * 2)], how="horizontal")',
                (
                    'pl.concat([df.select("key_high", "price").unique("key_high", keep="first"), '
                    'dim], how="align")'
                ),
            ),
            "pl.union": "pl.union([df, df])",
            "pl.merge_sorted": 'pl.merge_sorted([df, df.gather_every(3)], key="id")',
            "pl.align_frames": (
                'pl.align_frames(df.select("id", "price"), df.gather_every(3).select("id", "qty"), '
                'on="id")'
            ),
        },
        frozenset({"join", "join_where", "pl.union"}),
    ),
    Section(
        "Groups: methods of `group_by`",
        "{}",
        "GroupBy.",
        {
            "agg": (
                'df.group_by("key_low").agg(pl.col("price").mean(), pl.col("qty").sum(), pl.len())',
                'df.group_by("category").agg(pl.col("price").mean(), pl.col("qty").sum(), pl.len())',
                'df.group_by("key_low", "category").agg(pl.col("price").mean(), pl.len())',
                'df.group_by("user").agg(pl.col("price").mean(), pl.len())',
            ),
            "all": 'df.group_by("key_low").all()',
            "first": 'df.group_by("key_low").first()',
            "last": 'df.group_by("key_low").last()',
            "head": 'df.group_by("key_low").head(2)',
            "tail": 'df.group_by("key_low").tail(2)',
            "len": 'df.group_by("key_low").len()',
            "sum": 'df.select("key_low", "price", "qty").group_by("key_low").sum()',
            "mean": 'df.select("key_low", "price", "qty").group_by("key_low").mean()',
            "median": 'df.select("key_low", "price", "qty").group_by("key_low").median()',
            "quantile": 'df.select("key_low", "price", "qty").group_by("key_low").quantile(0.9)',
            "min": 'df.group_by("key_low").min()',
            "max": 'df.group_by("key_low").max()',
            "n_unique": 'df.group_by("key_low").n_unique()',
            "having": 'df.group_by("key_high").having(pl.len() > 6).agg(pl.col("price").sum())',
            "map_groups": 'df.group_by("key_low").map_groups(lambda group: group.head(1))',
            "GroupBy.__iter__": (
                '[(key, group["qty"].sum()) for (key,), group in '
                'df.group_by("category", maintain_order=True)]'
            ),
            "DataFrame.group_by": (
                'df.group_by("key_low", maintain_order=True).agg(pl.col("price").max())'
            ),
            "DataFrame.group_by_dynamic": (
                'df.group_by_dynamic("ts", every="1h").agg(pl.col("price").max())',
                (
                    'df.group_by_dynamic("ts", every="1d", group_by="category")'
                    '.agg(pl.col("price").max())'
                ),
            ),
            "DataFrame.rolling": 'df.rolling("ts", period="1m").agg(pl.col("price").max())',
        },
        frozenset({"*"}),
    ),
    Section(
        "Statistics of 500 groups",
        'df.group_by("key_low").agg({})',
        "few.",
        {"agg": STATISTICS},
        frozenset({"*"}),
    ),
    Section(
        "Statistics of 5 million groups",
        'df.group_by("key_high").agg({})',
        "many.",
        {"agg": STATISTICS},
        frozenset({"*"}),
    ),
    Section(
        "Window functions",
        "df.select({})",
        "Expr.",
        {
            "over": (
                'pl.col("price").sum().over("key_low")',
                'pl.col("price").mean().over("key_low")',
                'pl.col("price").median().over("key_low")',
                'pl.col("price").max().over("key_low")',
                'pl.col("price").max().over("key_high")',
                'pl.col("price").max().over("user")',
                'pl.col("price").max().over("key_low", "category")',
                'pl.col("price").first().over("key_low", order_by="id")',
                'pl.col("price").rank().over("key_low")',
                'pl.col("price").cum_sum().over("key_low")',
                'pl.col("price").shift(1).over("key_low")',
                'pl.col("price").diff().over("key_high")',
                'pl.col("price").rolling_mean(10).over("key_low")',
                'pl.col("price").n_unique().over("key_low")',
                'pl.col("price").fill_null(strategy="forward").over("key_low")',
                'pl.col("price") / pl.col("price").sum().over("key_low")',
                'pl.len().over("key_low")',
            ),
        },
    ),
    Section(
        "Expressions: arithmetic",
        "df.select({})",
        "Expr.",
        {
            "add": 'pl.col("price") + pl.col("qty")',
            "sub": 'pl.col("price") - pl.col("qty")',
            "mul": 'pl.col("price") * pl.col("qty")',
            "truediv": 'pl.col("price") / pl.col("qty")',
            "floordiv": 'pl.col("price") // pl.col("qty")',
            "truncdiv": 'pl.col("price").truncdiv(pl.col("qty"))',
            "mod": 'pl.col("id") % pl.col("qty")',
            "pow": 'pl.col("price") ** 2',
            "neg": '-pl.col("price")',
            "abs": 'pl.col("price").abs()',
            "sign": 'pl.col("price").sign()',
            "sqrt": 'pl.col("price").sqrt()',
            "cbrt": 'pl.col("price").cbrt()',
            "exp": 'pl.col("qty").exp()',
            "log": 'pl.col("price").log()',
            "log10": 'pl.col("price").log10()',
            "log1p": 'pl.col("price").log1p()',
            "x_log_y": 'pl.col("qty").x_log_y(pl.col("price"))',
            "round": 'pl.col("price").round(1)',
            "round_sig_figs": 'pl.col("price").round_sig_figs(2)',
            "floor": 'pl.col("price").floor()',
            "ceil": 'pl.col("price").ceil()',
            "truncate": 'pl.col("price").truncate(1)',
            "clip": 'pl.col("price").clip(1, 50)',
            "sin": 'pl.col("price").sin()',
            "cos": 'pl.col("price").cos()',
            "tan": 'pl.col("price").tan()',
            "cot": 'pl.col("price").cot()',
            "arcsin": '(pl.col("qty") / 100).arcsin()',
            "arccos": '(pl.col("qty") / 100).arccos()',
            "arctan": 'pl.col("price").arctan()',
            "sinh": '(pl.col("qty") / 100).sinh()',
            "cosh": '(pl.col("qty") / 100).cosh()',
            "tanh": 'pl.col("price").tanh()',
            "arcsinh": 'pl.col("price").arcsinh()',
            "arccosh": 'pl.col("qty").arccosh()',
            "arctanh": '(pl.col("qty") / 100).arctanh()',
            "degrees": 'pl.col("price").degrees()',
            "radians": 'pl.col("price").radians()',
            "erf": '(pl.col("qty") / 100).erf()',
            "erfc": '(pl.col("qty") / 100).erfc()',
            "bitwise_count_ones": 'pl.col("id").bitwise_count_ones()',
            "bitwise_count_zeros": 'pl.col("id").bitwise_count_zeros()',
            "bitwise_leading_ones": 'pl.col("id").bitwise_leading_ones()',
            "bitwise_leading_zeros": 'pl.col("id").bitwise_leading_zeros()',
            "bitwise_trailing_ones": 'pl.col("id").bitwise_trailing_ones()',
            "bitwise_trailing_zeros": 'pl.col("id").bitwise_trailing_zeros()',
        },
    ),
    Section(
        "Expressions: comparisons and conditions",
        "df.select({})",
        "Expr.",
        {
            "eq": 'pl.col("qty") == 50',
            "ne": 'pl.col("qty") != 50',
            "lt": 'pl.col("price") < 50',
            "le": 'pl.col("price") <= 50',
            "gt": 'pl.col("price") > 50',
            "ge": 'pl.col("price") >= 50',
            "eq_missing": 'pl.col("price").eq_missing(pl.col("qty"))',
            "ne_missing": 'pl.col("price").ne_missing(pl.col("qty"))',
            "and_": '(pl.col("price") > 50) & (pl.col("qty") > 50)',
            "or_": '(pl.col("price") > 50) | (pl.col("qty") > 50)',
            "xor": '(pl.col("price") > 50) ^ (pl.col("qty") > 50)',
            "not_": '~(pl.col("price") > 50)',
            "is_between": 'pl.col("price").is_between(10, 50)',
            "is_close": 'pl.col("price").is_close(pl.col("qty"), abs_tol=0.5)',
            "is_in": (
                'pl.col("key_low").is_in([1, 2, 3])',
                'pl.col("category").is_in(["category_1", "category_2"])',
            ),
            "is_null": 'pl.col("price").is_null()',
            "is_not_null": 'pl.col("price").is_not_null()',
            "is_nan": 'pl.col("price").is_nan()',
            "is_not_nan": 'pl.col("price").is_not_nan()',
            "is_finite": 'pl.col("price").is_finite()',
            "is_infinite": 'pl.col("price").is_infinite()',
            "is_duplicated": 'pl.col("user").is_duplicated()',
            "is_unique": 'pl.col("user").is_unique()',
            "is_first_distinct": 'pl.col("user").is_first_distinct()',
            "is_last_distinct": 'pl.col("user").is_last_distinct()',
            "pl.when": 'pl.when(pl.col("price") > 50).then("price").otherwise("qty")',
        },
    ),
    Section(
        "Expressions: statistics of a column",
        "df.select({})",
        "Expr.",
        {
            "sum": 'pl.col("price").sum()',
            "mean": 'pl.col("price").mean()',
            "median": 'pl.col("price").median()',
            "min": ('pl.col("price").min()', 'pl.col("user").min()'),
            "max": ('pl.col("price").max()', 'pl.col("user").max()'),
            "std": 'pl.col("price").std()',
            "var": 'pl.col("price").var()',
            "quantile": 'pl.col("price").quantile(0.9)',
            "approx_quantile": 'pl.col("price").approx_quantile(0.9)',
            "skew": 'pl.col("price").skew()',
            "kurtosis": 'pl.col("price").kurtosis()',
            "product": 'pl.col("price").product()',
            "entropy": 'pl.col("qty").entropy()',
            "count": 'pl.col("price").count()',
            "len": 'pl.col("price").len()',
            "null_count": 'pl.col("price").null_count()',
            "has_nulls": 'pl.col("price").has_nulls()',
            "is_empty": 'pl.col("price").is_empty()',
            "is_sorted": 'pl.col("ts").is_sorted()',
            "n_unique": (
                'pl.col("price").n_unique()',
                'pl.col("key_high").n_unique()',
                'pl.col("user").n_unique()',
            ),
            "approx_n_unique": 'pl.col("user").approx_n_unique()',
            "nan_min": 'pl.col("price").nan_min()',
            "nan_max": 'pl.col("price").nan_max()',
            "min_by": 'pl.col("id").min_by("price")',
            "max_by": 'pl.col("id").max_by("price")',
            "arg_min": 'pl.col("price").arg_min()',
            "arg_max": 'pl.col("price").arg_max()',
            "first": 'pl.col("price").first()',
            "last": 'pl.col("price").last()',
            "item": 'pl.col("price").max().item()',
            "mode": 'pl.col("key_low").mode()',
            "any": '(pl.col("qty") > 98).any()',
            "all": '(pl.col("qty") > 0).all()',
            "bitwise_and": 'pl.col("qty").bitwise_and()',
            "bitwise_or": 'pl.col("qty").bitwise_or()',
            "bitwise_xor": 'pl.col("qty").bitwise_xor()',
            "dot": 'pl.col("price").dot(pl.col("qty"))',
            "index_of": 'pl.col("id").index_of(1000)',
            "search_sorted": 'pl.col("id").search_sorted(1000)',
            "hist": 'pl.col("price").hist(bin_count=20)',
            "implode": 'pl.col("price").implode()',
            "pl.corr": (
                'pl.corr("price", "qty")',
                'pl.corr("price", "qty", method="spearman")',
            ),
            "pl.cov": 'pl.cov("price", "qty")',
        },
        frozenset({"mode"}),
    ),
    Section(
        "Expressions: order and selection",
        "df.select({})",
        "Expr.",
        {
            "sort": ('pl.col("price").sort()', 'pl.col("user").sort()'),
            "sort_by": 'pl.col("price").sort_by("key_high", "id")',
            "arg_sort": 'pl.col("price").arg_sort()',
            "rank": ('pl.col("price").rank()', 'pl.col("price").rank("dense")'),
            "top_k": 'pl.col("price").top_k(100)',
            "bottom_k": 'pl.col("price").bottom_k(100)',
            "top_k_by": 'pl.col("id").top_k_by(["price", "id"], 100)',
            "bottom_k_by": 'pl.col("id").bottom_k_by(["price", "id"], 100)',
            "unique": (
                'pl.col("key_high").unique()',
                'pl.col("user").unique()',
                'pl.col("user").unique(maintain_order=True)',
            ),
            "arg_unique": 'pl.col("key_high").arg_unique()',
            "unique_counts": 'pl.col("key_high").unique_counts()',
            "value_counts": (
                'pl.col("category").value_counts()',
                'pl.col("key_high").value_counts()',
            ),
            "filter": 'pl.col("price").filter(pl.col("qty") > 50)',
            "arg_true": '(pl.col("price") > 50).arg_true()',
            "head": 'pl.col("price").head(1000)',
            "tail": 'pl.col("price").tail(1000)',
            "limit": 'pl.col("price").limit(1000)',
            "slice": 'pl.col("price").slice(1000, 1_000_000)',
            "get": 'pl.col("price").get(1000)',
            "gather": 'pl.col("price").gather(pl.col("key_high"))',
            "gather_every": 'pl.col("price").gather_every(3)',
            "reverse": 'pl.col("price").reverse()',
            "sample": 'pl.col("price").sample(fraction=0.1, seed=1)',
            "shuffle": 'pl.col("price").shuffle(seed=1)',
            "append": 'pl.col("price").append(pl.col("qty").cast(pl.Float64))',
            "extend_constant": 'pl.col("price").extend_constant(0.0, 1000)',
            "repeat_by": 'pl.col("qty").repeat_by(3)',
            "reshape": 'pl.col("id").reshape((-1, 4))',
            "rle": 'pl.col("qty").rle()',
            "rle_id": 'pl.col("qty").rle_id()',
            "peak_max": 'pl.col("price").peak_max()',
            "peak_min": 'pl.col("price").peak_min()',
            "explode": 'pl.col("qty").implode().explode()',
        },
        frozenset(
            {
                "top_k",
                "bottom_k",
                "top_k_by",
                "bottom_k_by",
                'pl.col("key_high").unique()',
                'pl.col("user").unique()',
                "value_counts",
            }
        ),
    ),
    Section(
        "Expressions: running and moving values",
        "df.select({})",
        "Expr.",
        {
            "cum_sum": 'pl.col("price").cum_sum()',
            "cum_min": 'pl.col("price").cum_min()',
            "cum_max": 'pl.col("price").cum_max()',
            "cum_count": 'pl.col("price").cum_count()',
            "cum_prod": 'pl.col("price").cum_prod()',
            "cumulative_eval": 'pl.col("qty").head(10_000).cumulative_eval(pl.element().max())',
            "diff": 'pl.col("price").diff()',
            "pct_change": 'pl.col("price").pct_change()',
            "shift": 'pl.col("price").shift(1)',
            "rolling": 'pl.col("price").max().rolling("ts", period="1m")',
            "rolling_sum": 'pl.col("price").rolling_sum(10, min_samples=1)',
            "rolling_mean": 'pl.col("price").rolling_mean(10, min_samples=1)',
            "rolling_median": 'pl.col("price").rolling_median(10, min_samples=1)',
            "rolling_min": 'pl.col("price").rolling_min(10, min_samples=1)',
            "rolling_max": 'pl.col("price").rolling_max(10, min_samples=1)',
            "rolling_std": 'pl.col("price").rolling_std(10, min_samples=1)',
            "rolling_var": 'pl.col("price").rolling_var(10, min_samples=1)',
            "rolling_quantile": (
                'pl.col("price").rolling_quantile(0.9, window_size=10, min_samples=1)'
            ),
            "rolling_skew": 'pl.col("price").rolling_skew(10, min_samples=1)',
            "rolling_kurtosis": 'pl.col("price").rolling_kurtosis(10, min_samples=1)',
            "rolling_rank": 'pl.col("price").rolling_rank(10, min_samples=1)',
            "rolling_map": 'pl.col("price").head(1_000_000).rolling_map(lambda s: s.max(), 10)',
            "rolling_sum_by": 'pl.col("price").rolling_sum_by("ts", "1m")',
            "rolling_mean_by": 'pl.col("price").rolling_mean_by("ts", "1m")',
            "rolling_median_by": 'pl.col("price").rolling_median_by("ts", "1m")',
            "rolling_min_by": 'pl.col("price").rolling_min_by("ts", "1m")',
            "rolling_max_by": 'pl.col("price").rolling_max_by("ts", "1m")',
            "rolling_std_by": 'pl.col("price").rolling_std_by("ts", "1m")',
            "rolling_var_by": 'pl.col("price").rolling_var_by("ts", "1m")',
            "rolling_quantile_by": 'pl.col("price").rolling_quantile_by("ts", "1m", quantile=0.9)',
            "rolling_rank_by": 'pl.col("price").rolling_rank_by("ts", "1m")',
            "ewm_mean": 'pl.col("price").ewm_mean(span=10)',
            "ewm_std": 'pl.col("price").ewm_std(span=10)',
            "ewm_var": 'pl.col("price").ewm_var(span=10)',
            "ewm_sum": 'pl.col("price").ewm_sum(span=10)',
            "ewm_mean_by": 'pl.col("price").ewm_mean_by("ts", half_life="1m")',
            "ewm_sum_by": 'pl.col("price").ewm_sum_by("ts", half_life="1m")',
            "pl.rolling_corr": 'pl.rolling_corr("price", "qty", window_size=10)',
            "pl.rolling_cov": 'pl.rolling_cov("price", "qty", window_size=10)',
        },
    ),
    Section(
        "Expressions: missing values, conversions and own functions",
        "df.select({})",
        "Expr.",
        {
            "fill_null": (
                'pl.col("price").fill_null(0)',
                'pl.col("price").fill_null(pl.col("price").mean())',
            ),
            "fill_nan": 'pl.col("price").fill_nan(0)',
            "forward_fill": 'pl.col("price").forward_fill()',
            "backward_fill": 'pl.col("price").backward_fill()',
            "interpolate": 'pl.col("price").interpolate()',
            "interpolate_by": 'pl.col("price").interpolate_by("ts")',
            "drop_nulls": 'pl.col("price").drop_nulls()',
            "drop_nans": 'pl.col("price").drop_nans()',
            "cast": (
                'pl.col("price").cast(pl.Float32)',
                'pl.col("id").cast(pl.String)',
                'pl.col("category").cast(pl.Categorical)',
            ),
            "to_physical": 'pl.col("ts").to_physical()',
            "reinterpret": 'pl.col("id").reinterpret(signed=False)',
            "replace": 'pl.col("key_low").replace({1: 1000, 2: 2000})',
            "replace_strict": 'pl.col("key_low").replace_strict({1: 10, 2: 20}, default=0)',
            "cut": 'pl.col("price").cut([10, 20, 50])',
            "qcut": 'pl.col("price").qcut([0.25, 0.5, 0.75])',
            "bin_intervals": 'pl.col("price").bin_intervals([10, 20, 50], labels=False)',
            "bin_quantiles": 'pl.col("price").bin_quantiles(4, labels=False)',
            "bin_ranks": 'pl.col("price").bin_ranks(4, labels=False)',
            "hash": 'pl.col("user").hash()',
            "map_batches": 'pl.col("price").map_batches(lambda s: s * 2, return_dtype=pl.Float64)',
            "map_elements": (
                'pl.col("qty").map_elements(lambda n: n * 2 + 1, return_dtype=pl.Int64)'
            ),
        },
    ),
    Section(
        "Text: `.str`",
        "text.select({})",
        "Expr.str.",
        {
            "contains": (
                'pl.col("words").str.contains("ab.c")',
                'pl.col("words").str.contains("lemon", literal=True)',
            ),
            "contains_any": 'pl.col("words").str.contains_any(["lemon", "olive"])',
            "starts_with": 'pl.col("words").str.starts_with("lemon")',
            "ends_with": 'pl.col("words").str.ends_with("lemon")',
            "find": 'pl.col("words").str.find("lemon")',
            "find_many": 'pl.col("words").str.find_many(["lemon", "olive"])',
            "count_matches": 'pl.col("words").str.count_matches("[aeiou]")',
            "extract": 'pl.col("words").str.extract("([a-z]+)$")',
            "extract_all": 'pl.col("words").str.extract_all("[a-z]+")',
            "extract_groups": 'pl.col("words").str.extract_groups("([a-z]+) ([a-z]+)")',
            "extract_many": 'pl.col("words").str.extract_many(["lemon", "olive"])',
            "replace": 'pl.col("words").str.replace("lemon", "lime")',
            "replace_all": 'pl.col("words").str.replace_all("[aeiou]", "_")',
            "replace_many": 'pl.col("words").str.replace_many({"lemon": "lime", "olive": "oil"})',
            "split": 'pl.col("words").str.split(" ")',
            "split_exact": 'pl.col("words").str.split_exact(" ", 2)',
            "splitn": 'pl.col("words").str.splitn(" ", 2)',
            "join": 'pl.col("code").str.join(",")',
            "head": 'pl.col("words").str.head(5)',
            "tail": 'pl.col("words").str.tail(5)',
            "slice": 'pl.col("words").str.slice(3, 10)',
            "len_bytes": 'pl.col("words").str.len_bytes()',
            "len_chars": 'pl.col("words").str.len_chars()',
            "to_lowercase": 'pl.col("words").str.to_lowercase()',
            "to_uppercase": 'pl.col("words").str.to_uppercase()',
            "to_titlecase": 'pl.col("words").str.to_titlecase()',
            "reverse": 'pl.col("words").str.reverse()',
            "normalize": 'pl.col("words").str.normalize()',
            "escape_regex": 'pl.col("json").str.escape_regex()',
            "pad_start": 'pl.col("code").str.pad_start(20)',
            "pad_end": 'pl.col("code").str.pad_end(20)',
            "zfill": 'pl.col("number").str.zfill(10)',
            "strip_chars": 'pl.col("words").str.strip_chars("aeiou")',
            "strip_chars_start": 'pl.col("words").str.strip_chars_start("aeiou")',
            "strip_chars_end": 'pl.col("words").str.strip_chars_end("aeiou")',
            "strip_prefix": 'pl.col("words").str.strip_prefix("lemon ")',
            "strip_suffix": 'pl.col("words").str.strip_suffix(" lemon")',
            "encode": 'pl.col("words").str.encode("base64")',
            "decode": 'pl.col("hex").str.decode("hex")',
            "to_integer": 'pl.col("number").str.to_integer()',
            "to_decimal": 'pl.col("amount").str.to_decimal(scale=2)',
            "to_date": 'pl.col("day").str.to_date()',
            "to_datetime": 'pl.col("stamp").str.to_datetime()',
            "to_time": 'pl.col("clock").str.to_time()',
            "strptime": 'pl.col("day").str.strptime(pl.Date, "%Y-%m-%d")',
            "json_decode": (
                'pl.col("json").str.json_decode(pl.Struct({"a": pl.Int64, "b": pl.String}))'
            ),
            "json_path_match": 'pl.col("json").str.json_path_match("$.b")',
            "from_code_point": 'pl.col("point").str.from_code_point()',
        },
    ),
    Section(
        "Dates and times: `.dt`",
        "types.select({})",
        "Expr.dt.",
        {
            "millennium": 'pl.col("ts").dt.millennium()',
            "century": 'pl.col("ts").dt.century()',
            "year": 'pl.col("ts").dt.year()',
            "iso_year": 'pl.col("ts").dt.iso_year()',
            "quarter": 'pl.col("ts").dt.quarter()',
            "month": 'pl.col("ts").dt.month()',
            "week": 'pl.col("ts").dt.week()',
            "weekday": 'pl.col("ts").dt.weekday()',
            "day": 'pl.col("ts").dt.day()',
            "ordinal_day": 'pl.col("ts").dt.ordinal_day()',
            "hour": 'pl.col("ts").dt.hour()',
            "minute": 'pl.col("ts").dt.minute()',
            "second": 'pl.col("ts").dt.second()',
            "millisecond": 'pl.col("ts").dt.millisecond()',
            "microsecond": 'pl.col("ts").dt.microsecond()',
            "nanosecond": 'pl.col("ts").dt.nanosecond()',
            "date": 'pl.col("ts").dt.date()',
            "time": 'pl.col("ts").dt.time()',
            "epoch": 'pl.col("ts").dt.epoch("s")',
            "timestamp": 'pl.col("ts").dt.timestamp("ms")',
            "truncate": 'pl.col("ts").dt.truncate("1h")',
            "round": 'pl.col("ts").dt.round("1h")',
            "offset_by": 'pl.col("ts").dt.offset_by("1mo")',
            "month_start": 'pl.col("ts").dt.month_start()',
            "month_end": 'pl.col("ts").dt.month_end()',
            "days_in_month": 'pl.col("ts").dt.days_in_month()',
            "is_leap_year": 'pl.col("ts").dt.is_leap_year()',
            "is_business_day": 'pl.col("day").dt.is_business_day()',
            "add_business_days": 'pl.col("day").dt.add_business_days(5, roll="forward")',
            "combine": 'pl.col("day").dt.combine(pl.col("clock"))',
            "replace": 'pl.col("ts").dt.replace(day=1)',
            "strftime": 'pl.col("ts").dt.strftime("%Y-%m")',
            "to_string": 'pl.col("ts").dt.to_string("%d.%m.%Y")',
            "cast_time_unit": 'pl.col("ts").dt.cast_time_unit("ms")',
            "replace_time_zone": 'pl.col("ts").dt.replace_time_zone("UTC")',
            "convert_time_zone": 'pl.col("zoned").dt.convert_time_zone("Asia/Taipei")',
            "base_utc_offset": 'pl.col("zoned").dt.base_utc_offset()',
            "dst_offset": 'pl.col("zoned").dt.dst_offset()',
            "total_days": 'pl.col("wait").dt.total_days()',
            "total_hours": 'pl.col("wait").dt.total_hours()',
            "total_minutes": 'pl.col("wait").dt.total_minutes()',
            "total_seconds": 'pl.col("wait").dt.total_seconds()',
            "total_milliseconds": 'pl.col("wait").dt.total_milliseconds()',
            "total_microseconds": 'pl.col("wait").dt.total_microseconds()',
            "total_nanoseconds": 'pl.col("wait").dt.total_nanoseconds()',
            "pl.date_diff": 'pl.date_diff("day", pl.date(2025, 1, 1), "day")',
            "pl.business_day_count": 'pl.business_day_count(pl.date(2025, 1, 1), "day")',
        },
    ),
    Section(
        "Lists: `.list`",
        "nested.select({})",
        "Expr.list.",
        {
            "len": 'pl.col("numbers").list.len()',
            "sum": 'pl.col("numbers").list.sum()',
            "mean": 'pl.col("numbers").list.mean()',
            "median": 'pl.col("numbers").list.median()',
            "min": 'pl.col("numbers").list.min()',
            "max": 'pl.col("numbers").list.max()',
            "std": 'pl.col("numbers").list.std()',
            "var": 'pl.col("numbers").list.var()',
            "arg_min": 'pl.col("numbers").list.arg_min()',
            "arg_max": 'pl.col("numbers").list.arg_max()',
            "n_unique": 'pl.col("numbers").list.n_unique()',
            "any": 'pl.col("flags").list.any()',
            "all": 'pl.col("flags").list.all()',
            "first": 'pl.col("numbers").list.first()',
            "last": 'pl.col("numbers").list.last()',
            "get": 'pl.col("numbers").list.get(0)',
            "item": 'pl.col("numbers").list.head(1).list.item()',
            "head": 'pl.col("numbers").list.head(2)',
            "tail": 'pl.col("numbers").list.tail(2)',
            "slice": 'pl.col("numbers").list.slice(1, 2)',
            "gather": 'pl.col("numbers").list.gather([0, -1])',
            "gather_every": 'pl.col("numbers").list.gather_every(2)',
            "sample": 'pl.col("numbers").list.sample(1, seed=1)',
            # Polars takes 30 microseconds for each list.
            "sort": 'nested.head(500_000).select(pl.col("numbers").list.sort())',
            "reverse": 'pl.col("numbers").list.reverse()',
            "unique": 'pl.col("numbers").list.unique(maintain_order=True)',
            "shift": 'pl.col("numbers").list.shift(1)',
            "diff": 'pl.col("numbers").list.diff()',
            "drop_nulls": 'pl.col("numbers").list.drop_nulls()',
            "contains": 'pl.col("numbers").list.contains(5)',
            "count_matches": 'pl.col("numbers").list.count_matches(5)',
            "concat": 'pl.col("numbers").list.concat(pl.col("numbers"))',
            "join": 'pl.col("names").list.join(",")',
            "set_union": 'pl.col("numbers").list.set_union([1, 2, 3])',
            "set_intersection": 'pl.col("numbers").list.set_intersection([1, 2, 3])',
            "set_difference": 'pl.col("numbers").list.set_difference([1, 2, 3])',
            "set_symmetric_difference": (
                'pl.col("numbers").list.set_symmetric_difference([1, 2, 3])'
            ),
            "eval": 'pl.col("numbers").list.eval(pl.element() * 2)',
            "agg": 'pl.col("numbers").list.agg(pl.element().max())',
            "filter": 'pl.col("numbers").list.filter(pl.element() > 50)',
            "explode": 'pl.col("numbers").list.explode()',
            "to_array": 'pl.col("numbers").list.gather([0, 0]).list.to_array(2)',
            "to_struct": 'pl.col("numbers").list.to_struct(["a", "b"])',
            "to_map": 'pl.col("pairs").list.to_map()',
        },
    ),
    Section(
        "Arrays: `.arr`",
        "nested.select({})",
        "Expr.arr.",
        {
            "len": 'pl.col("vector").arr.len()',
            "sum": 'pl.col("vector").arr.sum()',
            "mean": 'pl.col("vector").arr.mean()',
            "median": 'pl.col("vector").arr.median()',
            "min": 'pl.col("vector").arr.min()',
            "max": 'pl.col("vector").arr.max()',
            "std": 'pl.col("vector").arr.std()',
            "var": 'pl.col("vector").arr.var()',
            "arg_min": 'pl.col("vector").arr.arg_min()',
            "arg_max": 'pl.col("vector").arr.arg_max()',
            "n_unique": 'pl.col("vector").arr.n_unique()',
            "any": 'pl.col("bits").arr.any()',
            "all": 'pl.col("bits").arr.all()',
            "first": 'pl.col("vector").arr.first()',
            "last": 'pl.col("vector").arr.last()',
            "get": 'pl.col("vector").arr.get(0)',
            "head": 'pl.col("vector").arr.head(2)',
            "tail": 'pl.col("vector").arr.tail(2)',
            "slice": 'pl.col("vector").arr.slice(1, 2)',
            "sort": 'nested.head(500_000).select(pl.col("vector").arr.sort())',
            "reverse": 'pl.col("vector").arr.reverse()',
            "unique": 'pl.col("vector").arr.unique(maintain_order=True)',
            "shift": 'pl.col("vector").arr.shift(1)',
            "contains": 'pl.col("vector").arr.contains(5.0)',
            "count_matches": 'pl.col("vector").arr.count_matches(5.0)',
            "dot": 'pl.col("vector").arr.dot(pl.col("vector"))',
            "join": 'pl.col("letters").arr.join(",")',
            "eval": 'pl.col("vector").arr.eval(pl.element() * 2)',
            "agg": 'pl.col("vector").arr.agg(pl.element().max())',
            "explode": 'pl.col("vector").arr.explode()',
            "to_list": 'pl.col("vector").arr.to_list()',
            "to_struct": 'pl.col("vector").arr.to_struct()',
        },
    ),
    Section(
        "Structs, maps, categories and binary data: `.struct`, `.map`, `.cat`, `.bin`",
        "{}",
        "Expr.",
        {
            "Expr.struct.field": 'nested.select(pl.col("point").struct.field("x"))',
            "Expr.struct.unnest": 'nested.select(pl.col("point").struct.unnest())',
            "Expr.struct.drop": 'nested.select(pl.col("point").struct.drop(["x"]))',
            "Expr.struct.eval": 'nested.select(pl.col("point").struct.eval(pl.field("x") * 2))',
            "Expr.struct.with_fields": 'nested.select(pl.col("point").struct.with_fields(z=1))',
            "Expr.struct.rename_fields": (
                'nested.select(pl.col("point").struct.rename_fields(["a", "b", "c"]))'
            ),
            "Expr.struct.json_encode": 'nested.select(pl.col("point").struct.json_encode())',
            "Expr.map.get": 'nested.select(pl.col("pairs").list.to_map().map.get("a"))',
            "Expr.map.contains_key": (
                'nested.select(pl.col("pairs").list.to_map().map.contains_key("a"))'
            ),
            "Expr.map.keys": 'nested.select(pl.col("pairs").list.to_map().map.keys())',
            "Expr.map.values": 'nested.select(pl.col("pairs").list.to_map().map.values())',
            "Expr.map.entries": 'nested.select(pl.col("pairs").list.to_map().map.entries())',
            "Expr.map.len": 'nested.select(pl.col("pairs").list.to_map().map.len())',
            "Expr.cat.physical": 'types.select(pl.col("grade").cat.physical())',
            "Expr.cat.starts_with": 'types.select(pl.col("grade").cat.starts_with("grade 1"))',
            "Expr.cat.ends_with": 'types.select(pl.col("grade").cat.ends_with("1"))',
            "Expr.cat.slice": 'types.select(pl.col("grade").cat.slice(6))',
            "Expr.cat.len_bytes": 'types.select(pl.col("grade").cat.len_bytes())',
            "Expr.cat.len_chars": 'types.select(pl.col("grade").cat.len_chars())',
            "Expr.cat.to": 'types.select(pl.col("grade").cat.physical().cat.to(pl.Categorical))',
            "Expr.bin.size": 'types.select(pl.col("raw").bin.size())',
            "Expr.bin.get": 'types.select(pl.col("raw").bin.get(0))',
            "Expr.bin.head": 'types.select(pl.col("raw").bin.head(4))',
            "Expr.bin.tail": 'types.select(pl.col("raw").bin.tail(4))',
            "Expr.bin.slice": 'types.select(pl.col("raw").bin.slice(1, 4))',
            "Expr.bin.contains": 'types.select(pl.col("raw").bin.contains(b"\\x00"))',
            "Expr.bin.starts_with": 'types.select(pl.col("raw").bin.starts_with(b"\\x00"))',
            "Expr.bin.ends_with": 'types.select(pl.col("raw").bin.ends_with(b"\\x00"))',
            "Expr.bin.find": 'types.select(pl.col("raw").bin.find(b"\\x00"))',
            "Expr.bin.find_many": 'types.select(pl.col("raw").bin.find_many([b"\\x00", b"\\x01"]))',
            "Expr.bin.encode": 'types.select(pl.col("raw").bin.encode("hex"))',
            "Expr.bin.decode": (
                'types.select(pl.col("raw").bin.encode("hex").cast(pl.Binary).bin.decode("hex"))'
            ),
            "Expr.bin.reinterpret": 'types.select(pl.col("raw").bin.reinterpret(dtype=pl.Int64))',
        },
    ),
    Section(
        'Single columns: `df["price"]`',
        "{}",
        "Series.",
        {
            "mul": '(df["price"] * df["qty"]).sum()',
            "gt": 'df["price"] > 50',
            "sum": 'df["price"].sum()',
            "mean": 'df["price"].mean()',
            "median": 'df["price"].median()',
            "std": 'df["price"].std()',
            "max": 'df["price"].max()',
            "n_unique": 'df["user"].n_unique()',
            "unique": 'df["category"].unique()',
            "value_counts": 'df["category"].value_counts()',
            "sort": 'df["price"].sort()',
            "rank": 'df["price"].rank()',
            "filter": 'df["price"].filter(df["qty"] > 50)',
            "fill_null": 'df["price"].fill_null(0)',
            "shift": 'df["price"].shift(1)',
            "cum_sum": 'df["price"].cum_sum()',
            "rolling_mean": 'df["price"].rolling_mean(10, min_samples=1)',
            "cast": 'df["price"].cast(pl.Float32)',
            "Series.str.to_uppercase": 'df["category"].str.to_uppercase()',
            "Series.dt.month": 'df["ts"].dt.month()',
            "Series.dt.min": 'df["ts"].dt.min()',
            "Series.dt.max": 'df["ts"].dt.max()',
            "describe": 'df["price"].describe()',
            "equals": 'df["price"].equals(df["qty"])',
            "extend": 'df["price"].extend(df["price"])',
            "zip_with": 'df["price"].zip_with(df["qty"] > 50, df["price"] * 2)',
            "set": 'df["price"].set(df["qty"] > 50, 0.0)',
            "scatter": 'df["price"].scatter([1, 2, 3], 0.0)',
            "shrink_dtype": 'df["qty"].shrink_dtype()',
            "to_dummies": 'df["category"].to_dummies()',
            "to_frame": 'df["price"].to_frame()',
            "new_from_index": 'df["price"].new_from_index(7, 20_000_000)',
        },
        frozenset({"unique", "value_counts"}),
    ),
    Section(
        "Functions",
        "{}",
        "pl.",
        {
            "all_horizontal": 'df.select(pl.all_horizontal(pl.col("price", "qty") > 50))',
            "any_horizontal": 'df.select(pl.any_horizontal(pl.col("price", "qty") > 50))',
            "sum_horizontal": 'df.select(pl.sum_horizontal("price", "qty"))',
            "mean_horizontal": 'df.select(pl.mean_horizontal("price", "qty"))',
            "min_horizontal": 'df.select(pl.min_horizontal("price", "qty"))',
            "max_horizontal": 'df.select(pl.max_horizontal("price", "qty"))',
            "cum_sum_horizontal": 'df.select(pl.cum_sum_horizontal("price", "qty"))',
            "fold": (
                'df.select(pl.fold(pl.lit(0.0), lambda a, b: a + b, [pl.col("price", "qty")]))'
            ),
            "reduce": 'df.select(pl.reduce(lambda a, b: a + b, [pl.col("price", "qty")]))',
            "cum_fold": (
                'df.select(pl.cum_fold(pl.lit(0.0), lambda a, b: a + b, [pl.col("price", "qty")]))'
            ),
            "cum_reduce": 'df.select(pl.cum_reduce(lambda a, b: a + b, [pl.col("price", "qty")]))',
            "map_batches": (
                'df.select(pl.map_batches(["price", "qty"], lambda s: s[0] * s[1], '
                "return_dtype=pl.Float64))"
            ),
            "map_groups": (
                'df.group_by("key_low").agg(pl.map_groups(["price", "qty"], '
                "lambda s: (s[0] * s[1]).max(), return_dtype=pl.Float64, returns_scalar=True))"
            ),
            "coalesce": 'df.select(pl.coalesce("price", "qty"))',
            "arctan2": 'df.select(pl.arctan2("price", "qty"))',
            "arg_sort_by": 'df.select(pl.arg_sort_by("key_low", "id"))',
            "arg_where": 'df.select(pl.arg_where(pl.col("price") > 50))',
            "concat_str": 'df.select(pl.concat_str("category", "qty", separator="-"))',
            "format": 'df.select(pl.format("{}: {}", "category", "qty"))',
            "concat_list": 'df.select(pl.concat_list("price", "qty"))',
            "list": 'df.select(pl.list("price", "qty"))',
            "concat_arr": 'df.select(pl.concat_arr("key_low", "qty"))',
            "struct": 'df.select(pl.struct("price", "qty"))',
            "from_epoch": 'df.select(pl.from_epoch("id", time_unit="s"))',
            "date": 'types.select(pl.date(2025, pl.col("ts").dt.month(), 1))',
            "datetime": 'types.select(pl.datetime(2025, pl.col("ts").dt.month(), 1))',
            "time": 'types.select(pl.time(pl.col("ts").dt.hour(), 30))',
            "duration": 'df.select(pl.duration(hours="qty"))',
            "row_index": "df.select(pl.row_index())",
            "int_range": "df.select(pl.int_range(pl.len()))",
            "int_ranges": 'df.select(pl.int_ranges(0, pl.col("qty") % 5))',
            "linear_space": "df.select(pl.linear_space(0, 1, pl.len()))",
            "linear_spaces": 'df.select(pl.linear_spaces(0, "qty", 3))',
            "repeat": "df.select(pl.repeat(1, pl.len()))",
            "ones": "df.select(pl.ones(pl.len()))",
            "zeros": "df.select(pl.zeros(pl.len()))",
            "date_range": "pl.date_range(pl.date(1, 1, 1), pl.date(9999, 1, 1), eager=True)",
            "date_ranges": (
                'types.head(1_000_000).select(pl.date_ranges("day", pl.col("day") + '
                "pl.duration(days=3)))"
            ),
            "datetime_range": (
                "pl.datetime_range(pl.datetime(2025, 1, 1), pl.datetime(2025, 8, 1), "
                '"1s", eager=True)'
            ),
            "datetime_ranges": (
                'types.head(1_000_000).select(pl.datetime_ranges("ts", pl.col("ts") + '
                'pl.duration(hours=3), "1h"))'
            ),
            "time_range": 'pl.time_range(interval="10ms", eager=True)',
            "time_ranges": (
                'types.head(1_000_000).select(pl.time_ranges(pl.time(0), "clock", "1h"))'
            ),
            "select": 'pl.select(pl.int_range(20_000_000).alias("n"))',
            "sql": 'pl.sql("SELECT key_low, SUM(qty) FROM df GROUP BY key_low ORDER BY key_low", eager=True)',
            "sql_expr": 'df.select(pl.sql_expr("price * qty AS total"))',
        },
        frozenset({"map_groups"}),
    ),
    Section(
        "Lazy queries",
        "{}",
        "pl.",
        {
            "scan_parquet": (
                'pl.scan_parquet("fact.parquet").collect()',
                'pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50).collect()',
                'pl.scan_parquet("fact.parquet").sort("price", "id").collect()',
                (
                    'pl.scan_parquet("fact.parquet").group_by("key_high")'
                    '.agg(pl.col("price").max()).collect()'
                ),
                (
                    'pl.scan_parquet("fact.parquet").join(pl.scan_parquet("dim.parquet"), '
                    'on="key_high").collect()'
                ),
            ),
            "scan_csv": 'pl.scan_csv("fact.csv").filter(pl.col("price") > 50).collect()',
            "scan_ndjson": 'pl.scan_ndjson("fact.ndjson").filter(pl.col("price") > 50).collect()',
            "scan_ipc": 'pl.scan_ipc("fact.arrow").filter(pl.col("price") > 50).collect()',
            "scan_lines": 'pl.scan_lines("fact.csv").select(pl.len()).collect()',
            "collect_all": (
                'pl.collect_all([df.lazy().select(pl.col("price").max()), '
                'df.lazy().select(pl.col("qty").max())])'
            ),
            "DataFrame.lazy": 'df.lazy().filter(pl.col("price") > 50).collect()',
            "LazyFrame.collect_batches": (
                'sum(part.height for part in pl.scan_parquet("fact.parquet").collect_batches())'
            ),
            "LazyFrame.map_batches": (
                "df.lazy().map_batches(lambda part: part.head(1000)).collect()"
            ),
            "LazyFrame.cache": (
                'df.lazy().filter(pl.col("price") > 50).cache().select(pl.len()).collect()'
            ),
            "LazyFrame.sink_batches": (
                'pl.scan_parquet("fact.parquet").sink_batches(lambda part: None)'
            ),
            "LazyFrame.sink_parquet": (
                'pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50)'
                '.sink_parquet("out.parquet")'
            ),
            "LazyFrame.sink_csv": (
                'pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50).sink_csv("out.csv")'
            ),
            "LazyFrame.sink_ndjson": (
                'pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50)'
                '.sink_ndjson("out.ndjson")'
            ),
            "LazyFrame.sink_ipc": (
                'pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50).sink_ipc("out.arrow")'
            ),
        },
        frozenset(
            {
                (
                    'pl.scan_parquet("fact.parquet").group_by("key_high")'
                    '.agg(pl.col("price").max()).collect()'
                ),
                (
                    'pl.scan_parquet("fact.parquet").join(pl.scan_parquet("dim.parquet"), '
                    'on="key_high").collect()'
                ),
            }
        ),
    ),
)


# What is left out, and why. The names that a class shares with another one are only listed once.
_SHORT = """all any approx_n_unique count cum_count cum_sum first head implode last len max mean
    median min n_unique quantile std sum tail var"""
NOT_MEASURED = {
    "Looks at names, types or the plan, but not at the data": (
        """DataFrame: clear clone collect_schema columns dtypes flags get_column_index height is_empty
        n_chunks pipe plot rename schema set_sorted shape show style width""",
        """LazyFrame: explain first from_lazyframe_resolver inspect last pipe_with_schema
        show_graph""",
        """Series: chunk_lengths clear clone dtype flags get_chunks n_chunks plot rename shape
        struct.fields struct.schema""",
        """Expr: alias deserialize exclude ext inspect lower_bound meta name pipe pipe_with_dtype
        set_sorted upper_bound""",
        """pl: col defer dtype_of element escape_regex exclude explain_all field lit nth
        pipe_with_dtype read_ipc_schema read_parquet_metadata read_parquet_schema self_dtype
        struct_with_fields""",
    ),
    "The same as, or a part of, something that is measured": (
        "DataFrame: limit",
        "LazyFrame: collect collect_async execute",
        "Series: estimated_size rechunk shrink_to_fit sql to_init_repr",
        "Expr: arr bin cat dt list map str struct",
        f"pl: arange collect_all_async {_SHORT}",
    ),
    "Needs another package, program or service": (
        """DataFrame: to_jax to_torch write_clipboard write_database write_delta write_excel
        write_iceberg""",
        "LazyFrame: remote sink_delta sink_iceberg",
        "Series: to_jax to_torch",
        """pl: delete_iceberg from_torch read_clipboard read_database_uri read_delta read_excel
        read_ods scan_arrow_c_stream scan_database scan_delta scan_external_reader scan_iceberg
        scan_lance scan_pyarrow_dataset""",
    ),
    "Changes settings, or reads text that a person has written": (
        """pl: build_info disable_string_cache enable_string_cache from_repr get_extension_type
        get_index_type register_extension_type set_random_seed show_versions thread_pool_size
        unregister_extension_type using_string_cache""",
    ),
}


# What a LazyFrame has under another name or with other arguments.
LAZY_CODE = {
    'pl.read_parquet("fact.parquet", columns=["id", "price"])': (
        'pl.scan_parquet("fact.parquet").select("id", "price")'
    ),
    'pl.read_csv("fact.csv", columns=["id", "price"])': (
        'pl.scan_csv("fact.csv").select("id", "price")'
    ),
    "df.slice(df.height // 4, df.height // 2)": (
        "df.slice(*(df.select(pl.len() // 4, n=pl.len() // 2).collect().row(0)))"
    ),
    'df.group_by("key_low").map_groups(lambda group: group.head(1))': (
        'df.group_by("key_low").map_groups(lambda group: group.head(1), df.collect_schema())'
    ),
}

# Operations that a LazyFrame does not have. A program has to collect the data for them, and then
# takes as much memory as with a DataFrame. So do all operations of single columns, `df["price"]`.
# `serialize` writes the plan instead of the data, and `scan_database` needs another package.
EAGER_ONLY = frozenset(
    f"{owner}.{name}"
    for owner, names in {
        "DataFrame": """corr deserialize drop_in_place equals estimated_size extend filter:5 fold
            gather get_column get_columns glimpse hash_rows hstack insert_column is_duplicated
            is_sorted is_unique item iter_columns iter_rows iter_slices map_columns map_rows
            max_horizontal mean_horizontal min_horizontal n_unique n_unique:2 partition_by pivot
            product rechunk replace_column row row:2 rows rows_by_key sample sample:2 serialize
            shrink_to_fit sum_horizontal to_arrow to_dict to_dicts to_dummies to_init_repr to_numpy
            to_pandas to_series to_struct transpose unstack upsample vstack write_avro
            write_ipc_stream write_json""",
        "GroupBy": "__iter__",
        "pl": """from_arrow from_dataframe from_dict from_dicts from_numpy from_pandas from_records
            json_normalize read_avro read_database read_ipc_stream read_json""",
    }.items()
    for name in names.split()
)


def _table_names(code: str) -> set[str]:
    names = set(re.findall(r"\w+", re.sub(r'"[^"]*"', "", code)))
    if "sql(" in code and "FROM df" in code:
        names.add("df")
    return names & set(TABLES)


def _tables(pl: Any, code: str) -> dict[str, Any]:
    """Read the tables that the code uses."""
    return {name: pl.read_parquet(TABLES[name]) for name in sorted(_table_names(code))}


def _can_be_lazy(name: str, code: str) -> bool:
    reads = _table_names(code) or "read_" in code  # Others make their data themselves.
    return bool(reads) and name not in EAGER_ONLY and not re.search(r'\b(df|types)\["', code)


def _lazy(code: str) -> str:
    """The code of an operation for LazyFrames."""
    code = LAZY_CODE.get(code, code)
    code = code.replace("join_where(pl.DataFrame(", "join_where(pl.LazyFrame(")
    return re.sub(r"\bwrite_(?=(csv|ipc|ndjson|parquet)\()", "sink_", code)


def _runner(code: str) -> Any:
    def run(pl: Any, data: Path) -> Any:
        import io

        os.chdir(data)
        scope = {"pl": pl, "np": np, "io": io, "dt": dt, "sqlite3": sqlite3, **_tables(pl, code)}
        return eval(_lazy(code) if isinstance(pl, Lazy) else code, scope)

    return run


OPERATIONS: dict[str, Query] = {
    name: Query(
        name=name,
        run=_runner(section.full(code)),
        # Lazy Polars streams already.
        eager=section.title != "Lazy queries",
        ordered=ordered,
        # Whether a result depends on the order of additions is left to the report.
        float_sum=True,
        code=section.full(code),
        writes='"out.' in code,
        can_be_lazy=section.title != "Lazy queries" and _can_be_lazy(name, section.full(code)),
    )
    for section in SECTIONS
    for name, code, ordered in section
}
