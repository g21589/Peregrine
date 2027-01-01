"""Queries that use a DataFrame in between, rewritten as one lazy query.

All other queries with a LazyFrame run the same code, but scan the files instead of reading them.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

LAZY: dict[str, Callable[[Any, Path], Any]] = {}


def lazy(fn: Callable[[Any, Path], Any]) -> Callable[[Any, Path], Any]:
    LAZY[fn.__name__] = fn
    return fn


@lazy
def duplicates(pl, data):
    lf = pl.scan_parquet(data / "fact.parquet")
    first = lf.unique(subset="user", keep="first", maintain_order=True)
    expensive = first.filter(pl.col("price") > pl.col("price").mean())
    repeated = lf.select(n_repeated=pl.col("id").is_duplicated().sum())
    return (
        expensive.group_by("category", maintain_order=True)
        .agg(pl.len(), pl.col("price").sum())
        .join(repeated, how="cross", maintain_order="left")
    )


@lazy
def ipc_session(pl, data):
    lf = pl.scan_ipc(data / "fact.arrow")
    users = lf.filter(pl.col("price") > 50).select(users=pl.col("user").n_unique())
    by_category = lf.group_by("category").agg(pl.col("price").mean())
    return by_category.join(users, how="cross").sort("category")


@lazy
def session(pl, data):
    lf = pl.scan_parquet(data / "fact.parquet")
    by_category = lf.group_by("category")
    results = [
        by_category.agg(value=pl.col("price").mean()),
        by_category.agg(value=pl.col("price").max()),
        by_category.agg(value=pl.col("qty").mean()),
        lf.filter(pl.col("price") > 50).group_by("category").agg(value=pl.col("qty").mean()),
        lf.filter(pl.col("price") < 10).group_by("category").agg(value=pl.col("qty").mean()),
        by_category.agg(value=(pl.col("price") * pl.col("qty")).sum()),
        by_category.agg(value=pl.col("key_low").n_unique().cast(pl.Float64)),
        by_category.agg(value=pl.col("price").median()),
        lf.select(category=pl.lit("all"), value=pl.col("price").max()),
        lf.select(category=pl.lit("rows"), value=pl.len().cast(pl.Float64)),
    ]
    return pl.concat([r.with_columns(step=pl.lit(i)) for i, r in enumerate(results)])


@lazy
def session_derived(pl, data):
    clean = pl.scan_parquet(data / "fact.parquet").filter(pl.col("qty") < 50)
    clean = clean.with_columns(total=pl.col("price") * pl.col("qty"))
    results = [
        clean.group_by("category").agg(value=pl.col("total").sum()),
        clean.group_by("category").agg(value=pl.col("price").max()),
        clean.group_by("category").agg(value=pl.col("qty").mean()),
        clean.sort("price", "id").group_by("category").agg(value=pl.col("total").first()),
        clean.select(category=pl.lit("rows"), value=pl.len().cast(pl.Float64)),
    ]
    return pl.concat([r.with_columns(step=pl.lit(i)) for i, r in enumerate(results)])


@lazy
def cleanup(pl, data):
    lf = pl.scan_parquet(data / "fact.parquet")
    lf = lf.filter(
        pl.col("category") != pl.col("category").min(), pl.col("user").str.contains("[1-9]")
    )
    prices = lf.group_by("category").agg(value=pl.col("price").mean()).sort("category")
    quantities = lf.group_by("key_low").agg(value=pl.col("qty").mean()).sort("key_low")
    return pl.concat([prices.select("value"), quantities.select("value")])


@lazy
def first_rows(pl, data):
    lf = pl.scan_parquet(data / "fact.parquet")
    lf = lf.head(lf.select(pl.len()).collect().item() * 3 // 5)
    prices = lf.group_by("category").agg(value=pl.col("price").mean()).sort("category")
    quantities = lf.group_by("key_low").agg(value=pl.col("qty").mean()).sort("key_low")
    return pl.concat([prices.select("value"), quantities.select("value")])


@lazy
def series_filter(pl, data):
    lf = pl.scan_parquet(data / "fact.parquet")
    category, price = pl.col("category"), pl.col("price")
    cheap = lf.filter((price < 20) & (pl.col("qty") >= 10))
    few = lf.filter(category.is_in(["category_1", "category_2"]) | price.is_null())
    return pl.concat([cheap.select("id", "category"), few.select("id", "category")])


@lazy
def series_values(pl, data):
    lf = pl.scan_parquet(data / "fact.parquet")
    price = pl.col("price")
    total = (price * pl.col("qty")).fill_null(0)
    values = lf.select(
        pl.struct(
            total.sum().cast(pl.Float64).alias("revenue"),
            total.max().cast(pl.Float64).alias("largest"),
            price.median().alias("median"),
            ((price - price.mean()) / price.std() > 2).sum().cast(pl.Float64).alias("high scores"),
            pl.col("user").n_unique().cast(pl.Float64).alias("users"),
            (pl.col("ts").dt.month() == 3).sum().cast(pl.Float64).alias("in March"),
            (pl.col("key_low") != pl.col("key_low").shift(1))
            .sum()
            .cast(pl.Float64)
            .alias("changes"),
            pl.col("category").unique_counts().max().cast(pl.Float64).alias("most"),
        ).alias("values")
    ).unnest("values")
    return values.unpivot(variable_name="name")


@lazy
def tpch_5(pl, data):
    r, n, c, o, li, s = (
        pl.scan_parquet(data / f"{x}.parquet")
        for x in ("region", "nation", "customer", "orders", "lineitem", "supplier")
    )
    return (
        r.join(n, left_on="r_regionkey", right_on="n_regionkey")
        .join(c, left_on="n_nationkey", right_on="c_nationkey")
        .join(o, left_on="c_custkey", right_on="o_custkey")
        .join(li, left_on="o_orderkey", right_on="l_orderkey")
        .join(s, left_on=["l_suppkey", "n_nationkey"], right_on=["s_suppkey", "s_nationkey"])
        .filter(
            pl.col("r_name") == "ASIA",
            pl.col("o_orderdate").is_between(date(1994, 1, 1), date(1995, 1, 1), closed="left"),
        )
        .with_columns(revenue=pl.col("l_extendedprice") * (1 - pl.col("l_discount")))
        .group_by("n_name")
        .agg(pl.sum("revenue"))
        .sort("revenue", descending=True)
    )


@lazy
def tpch_6(pl, data):
    return (
        pl.scan_parquet(data / "lineitem.parquet")
        .filter(
            pl.col("l_shipdate").is_between(date(1994, 1, 1), date(1995, 1, 1), closed="left"),
            pl.col("l_discount").cast(pl.Float64).is_between(0.049, 0.071),
            pl.col("l_quantity") < 24,
        )
        .select(revenue=(pl.col("l_extendedprice") * pl.col("l_discount")).sum())
    )


@lazy
def tpch_11(pl, data):
    ps, s, n = (pl.scan_parquet(data / f"{x}.parquet") for x in ("partsupp", "supplier", "nation"))
    j = (
        ps.join(s, left_on="ps_suppkey", right_on="s_suppkey")
        .join(n, left_on="s_nationkey", right_on="n_nationkey")
        .filter(pl.col("n_name") == "GERMANY")
    )
    value = (pl.col("ps_supplycost") * pl.col("ps_availqty")).sum()
    return (
        j.group_by("ps_partkey")
        .agg(value.alias("value"))
        .join(j.select(value.cast(pl.Float64).alias("total")), how="cross")
        .filter(pl.col("value").cast(pl.Float64) > pl.col("total") * 0.0001 / 2)
        .drop("total")
        .sort("value", "ps_partkey", descending=[True, False])
    )


@lazy
def tpch_15(pl, data):
    li, s = (pl.scan_parquet(data / f"{x}.parquet") for x in ("lineitem", "supplier"))
    revenue = (
        li.filter(
            pl.col("l_shipdate").is_between(date(1996, 1, 1), date(1996, 4, 1), closed="left")
        )
        .group_by("l_suppkey")
        .agg((pl.col("l_extendedprice") * (1 - pl.col("l_discount"))).sum().alias("total_revenue"))
        .filter(pl.col("total_revenue") == pl.col("total_revenue").max())
    )
    return (
        s.join(revenue, left_on="s_suppkey", right_on="l_suppkey")
        .select("s_suppkey", "s_name", "s_address", "s_phone", "total_revenue")
        .sort("s_suppkey")
    )


@lazy
def tpch_16(pl, data):
    ps, p, s = (pl.scan_parquet(data / f"{x}.parquet") for x in ("partsupp", "part", "supplier"))
    bad = s.filter(pl.col("s_comment").str.contains(".*Customer.*Complaints.*"))
    return (
        p.join(ps, left_on="p_partkey", right_on="ps_partkey")
        .filter(
            pl.col("p_brand") != "Brand#45",
            ~pl.col("p_type").str.starts_with("MEDIUM POLISHED"),
            pl.col("p_size").is_in([49, 14, 23, 45, 19, 3, 36, 9]),
        )
        .join(bad, left_on="ps_suppkey", right_on="s_suppkey", how="anti")
        .group_by("p_brand", "p_type", "p_size")
        .agg(pl.col("ps_suppkey").n_unique().alias("supplier_cnt"))
        .sort("supplier_cnt", "p_brand", "p_type", "p_size", descending=[True, False, False, False])
    )


@lazy
def tpch_22(pl, data):
    c, o = (pl.scan_parquet(data / f"{x}.parquet") for x in ("customer", "orders"))
    balance = pl.col("c_acctbal")
    return (
        c.with_columns(cntrycode=pl.col("c_phone").str.slice(0, 2))
        .filter(pl.col("cntrycode").is_in(["13", "31", "23", "29", "30", "18", "17"]))
        .filter(balance.cast(pl.Float64) > balance.filter(balance > 0).mean().cast(pl.Float64))
        .join(o, left_on="c_custkey", right_on="o_custkey", how="anti")
        .group_by("cntrycode")
        .agg(pl.len().alias("numcust"), pl.sum("c_acctbal").alias("totacctbal"))
        .sort("cntrycode")
    )
