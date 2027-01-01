"""The 22 queries of the TPC-H benchmark, in the eager style of notebooks and scripts.

Joins come first and filters later, as people write them who do not plan for memory. The
data is not a part of this repository, see README.md.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

from acceptance.lazy_queries import LAZY
from acceptance.queries import Query

TPCH_QUERIES: dict[str, Query] = {}


def query(fn: Callable[[Any, Path], Any]) -> Callable[[Any, Path], Any]:
    name = fn.__name__
    TPCH_QUERIES[name] = Query(
        name, fn, eager=True, ordered=True, float_sum=False, lazy=LAZY.get(name)
    )
    return fn


def _reader(pl: Any, data: Path) -> Callable[[str], Any]:
    return lambda table: pl.read_parquet(data / f"{table}.parquet")


@query
def tpch_1(pl, data):
    read = _reader(pl, data)
    li = read("lineitem")
    return (
        li.filter(pl.col("l_shipdate") <= date(1998, 9, 2))
        .group_by("l_returnflag", "l_linestatus")
        .agg(
            pl.sum("l_quantity").alias("sum_qty"),
            pl.sum("l_extendedprice").alias("sum_base_price"),
            (pl.col("l_extendedprice") * (1 - pl.col("l_discount"))).sum().alias("sum_disc_price"),
            (pl.col("l_extendedprice") * (1 - pl.col("l_discount")) * (1 + pl.col("l_tax")))
            .sum()
            .alias("sum_charge"),
            pl.mean("l_quantity").alias("avg_qty"),
            pl.mean("l_extendedprice").alias("avg_price"),
            pl.mean("l_discount").alias("avg_disc"),
            pl.len().alias("count_order"),
        )
        .sort("l_returnflag", "l_linestatus")
    )


@query
def tpch_2(pl, data):
    read = _reader(pl, data)
    r, n, s, ps, p = (
        read("region"),
        read("nation"),
        read("supplier"),
        read("partsupp"),
        read("part"),
    )
    j = (
        p.filter(pl.col("p_size") == 15, pl.col("p_type").str.ends_with("BRASS"))
        .join(ps, left_on="p_partkey", right_on="ps_partkey")
        .join(s, left_on="ps_suppkey", right_on="s_suppkey")
        .join(n, left_on="s_nationkey", right_on="n_nationkey")
        .join(r, left_on="n_regionkey", right_on="r_regionkey")
        .filter(pl.col("r_name") == "EUROPE")
    )
    low = j.group_by("p_partkey").agg(pl.min("ps_supplycost"))
    return (
        j.join(low, on=["p_partkey", "ps_supplycost"])
        .select(
            "s_acctbal",
            "s_name",
            "n_name",
            "p_partkey",
            "p_mfgr",
            "s_address",
            "s_phone",
            "s_comment",
        )
        .sort("s_acctbal", "n_name", "s_name", "p_partkey", descending=[True, False, False, False])
        .head(100)
    )


@query
def tpch_3(pl, data):
    read = _reader(pl, data)
    c, o, li = read("customer"), read("orders"), read("lineitem")
    d = date(1995, 3, 15)
    return (
        c.filter(pl.col("c_mktsegment") == "BUILDING")
        .join(o, left_on="c_custkey", right_on="o_custkey")
        .join(li, left_on="o_orderkey", right_on="l_orderkey")
        .filter(pl.col("o_orderdate") < d, pl.col("l_shipdate") > d)
        .with_columns(revenue=pl.col("l_extendedprice") * (1 - pl.col("l_discount")))
        .group_by("o_orderkey", "o_orderdate", "o_shippriority")
        .agg(pl.sum("revenue"))
        .select(
            pl.col("o_orderkey").alias("l_orderkey"), "revenue", "o_orderdate", "o_shippriority"
        )
        .sort("revenue", "o_orderdate", "l_orderkey", descending=[True, False, False])
        .head(10)
    )


@query
def tpch_4(pl, data):
    read = _reader(pl, data)
    o, li = read("orders"), read("lineitem")
    late = li.filter(pl.col("l_commitdate") < pl.col("l_receiptdate"))
    return (
        o.filter(
            pl.col("o_orderdate").is_between(date(1993, 7, 1), date(1993, 10, 1), closed="left")
        )
        .join(late, left_on="o_orderkey", right_on="l_orderkey", how="semi")
        .group_by("o_orderpriority")
        .agg(pl.len().alias("order_count"))
        .sort("o_orderpriority")
    )


@query
def tpch_5(pl, data):
    read = _reader(pl, data)
    r, n, c, o, li, s = (
        read(x) for x in ("region", "nation", "customer", "orders", "lineitem", "supplier")
    )
    df = (
        r.join(n, left_on="r_regionkey", right_on="n_regionkey")
        .join(c, left_on="n_nationkey", right_on="c_nationkey")
        .join(o, left_on="c_custkey", right_on="o_custkey")
        .join(li, left_on="o_orderkey", right_on="l_orderkey")
        .join(s, left_on=["l_suppkey", "n_nationkey"], right_on=["s_suppkey", "s_nationkey"])
    )
    df = df.filter(df["r_name"] == "ASIA")
    df = df.filter(df["o_orderdate"].is_between(date(1994, 1, 1), date(1995, 1, 1), closed="left"))
    df = df.with_columns((df["l_extendedprice"] * (1 - df["l_discount"])).alias("revenue"))
    return df.group_by("n_name").agg(pl.sum("revenue")).sort("revenue", descending=True)


@query
def tpch_6(pl, data):
    read = _reader(pl, data)
    li = read("lineitem")
    li = li.filter((li["l_shipdate"] >= date(1994, 1, 1)) & (li["l_shipdate"] < date(1995, 1, 1)))
    li = li.filter(
        li["l_discount"].cast(pl.Float64).is_between(0.049, 0.071) & (li["l_quantity"] < 24)
    )
    return pl.DataFrame({"revenue": [(li["l_extendedprice"] * li["l_discount"]).sum()]})


@query
def tpch_7(pl, data):
    read = _reader(pl, data)
    n, s, c, o, li = (read(x) for x in ("nation", "supplier", "customer", "orders", "lineitem"))
    france = n.filter(pl.col("n_name") == "FRANCE")
    germany = n.filter(pl.col("n_name") == "GERMANY")

    def trade(a, b):
        return (
            c.join(a, left_on="c_nationkey", right_on="n_nationkey")
            .join(o, left_on="c_custkey", right_on="o_custkey")
            .rename({"n_name": "cust_nation"})
            .join(li, left_on="o_orderkey", right_on="l_orderkey")
            .join(s, left_on="l_suppkey", right_on="s_suppkey")
            .join(b, left_on="s_nationkey", right_on="n_nationkey")
            .rename({"n_name": "supp_nation"})
        )

    df = pl.concat([trade(france, germany), trade(germany, france)])
    return (
        df.filter(pl.col("l_shipdate").is_between(date(1995, 1, 1), date(1996, 12, 31)))
        .with_columns(
            volume=pl.col("l_extendedprice") * (1 - pl.col("l_discount")),
            l_year=pl.col("l_shipdate").dt.year(),
        )
        .group_by("supp_nation", "cust_nation", "l_year")
        .agg(pl.sum("volume").alias("revenue"))
        .sort("supp_nation", "cust_nation", "l_year")
    )


@query
def tpch_8(pl, data):
    read = _reader(pl, data)
    p, s, li, o, c, n, r = (
        read(x) for x in ("part", "supplier", "lineitem", "orders", "customer", "nation", "region")
    )
    n1 = n.select("n_nationkey", "n_regionkey")
    n2 = n.select("n_nationkey", "n_name")
    return (
        p.join(li, left_on="p_partkey", right_on="l_partkey")
        .join(s, left_on="l_suppkey", right_on="s_suppkey")
        .join(o, left_on="l_orderkey", right_on="o_orderkey")
        .join(c, left_on="o_custkey", right_on="c_custkey")
        .join(n1, left_on="c_nationkey", right_on="n_nationkey")
        .join(r, left_on="n_regionkey", right_on="r_regionkey")
        .filter(pl.col("r_name") == "AMERICA")
        .join(n2, left_on="s_nationkey", right_on="n_nationkey")
        .filter(pl.col("o_orderdate").is_between(date(1995, 1, 1), date(1996, 12, 31)))
        .filter(pl.col("p_type") == "ECONOMY ANODIZED STEEL")
        .select(
            pl.col("o_orderdate").dt.year().alias("o_year"),
            (pl.col("l_extendedprice") * (1 - pl.col("l_discount"))).alias("volume"),
            pl.col("n_name").alias("nation"),
        )
        .with_columns(
            pl.when(pl.col("nation") == "BRAZIL").then(pl.col("volume")).otherwise(0).alias("_tmp")
        )
        .group_by("o_year")
        .agg((pl.sum("_tmp") / pl.sum("volume")).alias("mkt_share"))
        .sort("o_year")
    )


@query
def tpch_9(pl, data):
    read = _reader(pl, data)
    p, ps, s, li, o, n = (
        read(x) for x in ("part", "partsupp", "supplier", "lineitem", "orders", "nation")
    )
    return (
        p.join(ps, left_on="p_partkey", right_on="ps_partkey")
        .join(s, left_on="ps_suppkey", right_on="s_suppkey")
        .join(li, left_on=["p_partkey", "ps_suppkey"], right_on=["l_partkey", "l_suppkey"])
        .join(o, left_on="l_orderkey", right_on="o_orderkey")
        .join(n, left_on="s_nationkey", right_on="n_nationkey")
        .filter(pl.col("p_name").str.contains("green"))
        .select(
            pl.col("n_name").alias("nation"),
            pl.col("o_orderdate").dt.year().alias("o_year"),
            (
                pl.col("l_extendedprice") * (1 - pl.col("l_discount"))
                - pl.col("ps_supplycost") * pl.col("l_quantity")
            ).alias("amount"),
        )
        .group_by("nation", "o_year")
        .agg(pl.sum("amount").alias("sum_profit"))
        .sort("nation", "o_year", descending=[False, True])
    )


@query
def tpch_10(pl, data):
    read = _reader(pl, data)
    c, o, li, n = (read(x) for x in ("customer", "orders", "lineitem", "nation"))
    return (
        c.join(o, left_on="c_custkey", right_on="o_custkey")
        .join(li, left_on="o_orderkey", right_on="l_orderkey")
        .join(n, left_on="c_nationkey", right_on="n_nationkey")
        .filter(
            pl.col("o_orderdate").is_between(date(1993, 10, 1), date(1994, 1, 1), closed="left")
        )
        .filter(pl.col("l_returnflag") == "R")
        .group_by("c_custkey", "c_name", "c_acctbal", "c_phone", "n_name", "c_address", "c_comment")
        .agg((pl.col("l_extendedprice") * (1 - pl.col("l_discount"))).sum().alias("revenue"))
        .sort("revenue", "c_custkey", descending=[True, False])
        .head(20)
    )


@query
def tpch_11(pl, data):
    read = _reader(pl, data)
    ps, s, n = read("partsupp"), read("supplier"), read("nation")
    j = (
        ps.join(s, left_on="ps_suppkey", right_on="s_suppkey")
        .join(n, left_on="s_nationkey", right_on="n_nationkey")
        .filter(pl.col("n_name") == "GERMANY")
    )
    total = (j["ps_supplycost"] * j["ps_availqty"]).sum()
    g = j.group_by("ps_partkey").agg(
        (pl.col("ps_supplycost") * pl.col("ps_availqty")).sum().alias("value")
    )
    return g.filter(pl.col("value").cast(pl.Float64) > float(total) * 0.0001 / 2).sort(
        "value", "ps_partkey", descending=[True, False]
    )


@query
def tpch_12(pl, data):
    read = _reader(pl, data)
    o, li = read("orders"), read("lineitem")
    return (
        o.join(li, left_on="o_orderkey", right_on="l_orderkey")
        .filter(
            pl.col("l_shipmode").is_in(["MAIL", "SHIP"]),
            pl.col("l_commitdate") < pl.col("l_receiptdate"),
            pl.col("l_shipdate") < pl.col("l_commitdate"),
            pl.col("l_receiptdate").is_between(date(1994, 1, 1), date(1995, 1, 1), closed="left"),
        )
        .with_columns(
            high=pl.when(pl.col("o_orderpriority").is_in(["1-URGENT", "2-HIGH"]))
            .then(1)
            .otherwise(0)
        )
        .group_by("l_shipmode")
        .agg(pl.sum("high"), (1 - pl.col("high")).sum().alias("low"))
        .sort("l_shipmode")
    )


@query
def tpch_13(pl, data):
    read = _reader(pl, data)
    c, o = read("customer"), read("orders")
    o = o.filter(~pl.col("o_comment").str.contains("special.*requests"))
    return (
        c.join(o, left_on="c_custkey", right_on="o_custkey", how="left")
        .group_by("c_custkey")
        .agg(pl.col("o_orderkey").count().alias("c_count"))
        .group_by("c_count")
        .agg(pl.len().alias("custdist"))
        .sort("custdist", "c_count", descending=[True, True])
    )


@query
def tpch_14(pl, data):
    read = _reader(pl, data)
    li, p = read("lineitem"), read("part")
    df = li.join(p, left_on="l_partkey", right_on="p_partkey").filter(
        pl.col("l_shipdate").is_between(date(1995, 9, 1), date(1995, 10, 1), closed="left")
    )
    rev = pl.col("l_extendedprice") * (1 - pl.col("l_discount"))
    return df.select(
        (
            100.0
            * pl.when(pl.col("p_type").str.starts_with("PROMO")).then(rev).otherwise(0).sum()
            / rev.sum()
        )
        .round(2)
        .alias("promo_revenue")
    )


@query
def tpch_15(pl, data):
    read = _reader(pl, data)
    li, s = read("lineitem"), read("supplier")
    rev = (
        li.filter(
            pl.col("l_shipdate").is_between(date(1996, 1, 1), date(1996, 4, 1), closed="left")
        )
        .group_by("l_suppkey")
        .agg((pl.col("l_extendedprice") * (1 - pl.col("l_discount"))).sum().alias("total_revenue"))
    )
    return (
        s.join(rev, left_on="s_suppkey", right_on="l_suppkey")
        .filter(pl.col("total_revenue") == rev["total_revenue"].max())
        .select("s_suppkey", "s_name", "s_address", "s_phone", "total_revenue")
        .sort("s_suppkey")
    )


@query
def tpch_16(pl, data):
    read = _reader(pl, data)
    ps, p, s = read("partsupp"), read("part"), read("supplier")
    bad = s.filter(pl.col("s_comment").str.contains(".*Customer.*Complaints.*"))["s_suppkey"]
    return (
        p.join(ps, left_on="p_partkey", right_on="ps_partkey")
        .filter(
            pl.col("p_brand") != "Brand#45",
            ~pl.col("p_type").str.starts_with("MEDIUM POLISHED"),
            pl.col("p_size").is_in([49, 14, 23, 45, 19, 3, 36, 9]),
            ~pl.col("ps_suppkey").is_in(bad.implode()),
        )
        .group_by("p_brand", "p_type", "p_size")
        .agg(pl.col("ps_suppkey").n_unique().alias("supplier_cnt"))
        .sort("supplier_cnt", "p_brand", "p_type", "p_size", descending=[True, False, False, False])
    )


@query
def tpch_17(pl, data):
    read = _reader(pl, data)
    li, p = read("lineitem"), read("part")
    p = p.filter(pl.col("p_brand") == "Brand#23", pl.col("p_container") == "MED BOX")
    j = p.join(li, left_on="p_partkey", right_on="l_partkey", how="left")
    avg = j.group_by("p_partkey").agg((0.2 * pl.col("l_quantity").mean()).alias("avg_quantity"))
    return (
        avg.join(j, on="p_partkey")
        .filter(pl.col("l_quantity").cast(pl.Float64) < pl.col("avg_quantity").cast(pl.Float64))
        .select(
            (pl.col("l_extendedprice").sum().cast(pl.Float64) / 7.0).round(2).alias("avg_yearly")
        )
    )


@query
def tpch_18(pl, data):
    read = _reader(pl, data)
    c, o, li = read("customer"), read("orders"), read("lineitem")
    big = (
        li.group_by("l_orderkey")
        .agg(pl.sum("l_quantity").alias("sum_quantity"))
        .filter(pl.col("sum_quantity") > 300)
    )
    return (
        o.join(big, left_on="o_orderkey", right_on="l_orderkey", how="semi")
        .join(li, left_on="o_orderkey", right_on="l_orderkey")
        .join(c, left_on="o_custkey", right_on="c_custkey")
        .group_by("c_name", "o_custkey", "o_orderkey", "o_orderdate", "o_totalprice")
        .agg(pl.sum("l_quantity").alias("q"))
        .sort("o_totalprice", "o_orderdate", "o_orderkey", descending=[True, False, False])
        .head(100)
    )


@query
def tpch_19(pl, data):
    read = _reader(pl, data)
    li, p = read("lineitem"), read("part")
    quantity, brand = pl.col("l_quantity"), pl.col("p_brand")
    container, size = pl.col("p_container"), pl.col("p_size")
    return (
        p.join(li, left_on="p_partkey", right_on="l_partkey")
        .filter(
            pl.col("l_shipmode").is_in(["AIR", "AIR REG"]),
            pl.col("l_shipinstruct") == "DELIVER IN PERSON",
        )
        .filter(
            (
                (brand == "Brand#12")
                & container.is_in(["SM CASE", "SM BOX", "SM PACK", "SM PKG"])
                & quantity.is_between(1, 11)
                & size.is_between(1, 5)
            )
            | (
                (brand == "Brand#23")
                & container.is_in(["MED BAG", "MED BOX", "MED PKG", "MED PACK"])
                & quantity.is_between(10, 20)
                & size.is_between(1, 10)
            )
            | (
                (brand == "Brand#34")
                & container.is_in(["LG CASE", "LG BOX", "LG PACK", "LG PKG"])
                & quantity.is_between(20, 30)
                & size.is_between(1, 15)
            )
        )
        .select((pl.col("l_extendedprice") * (1 - pl.col("l_discount"))).sum().alias("revenue"))
    )


@query
def tpch_20(pl, data):
    read = _reader(pl, data)
    s, n, ps, p, li = (read(x) for x in ("supplier", "nation", "partsupp", "part", "lineitem"))
    half = (
        li.filter(
            pl.col("l_shipdate").is_between(date(1994, 1, 1), date(1995, 1, 1), closed="left")
        )
        .group_by("l_partkey", "l_suppkey")
        .agg((pl.col("l_quantity").sum() * 0.5).alias("sum_quantity"))
    )
    sup = s.join(
        n.filter(pl.col("n_name") == "CANADA"), left_on="s_nationkey", right_on="n_nationkey"
    )
    return (
        p.filter(pl.col("p_name").str.starts_with("forest"))
        .select("p_partkey")
        .unique()
        .join(ps, left_on="p_partkey", right_on="ps_partkey")
        .join(half, left_on=["ps_suppkey", "p_partkey"], right_on=["l_suppkey", "l_partkey"])
        .filter(pl.col("ps_availqty") > pl.col("sum_quantity"))
        .select("ps_suppkey")
        .unique()
        .join(sup, left_on="ps_suppkey", right_on="s_suppkey")
        .select("s_name", "s_address")
        .sort("s_name")
    )


@query
def tpch_21(pl, data):
    read = _reader(pl, data)
    s, li, o, n = (read(x) for x in ("supplier", "lineitem", "orders", "nation"))
    late = li.filter(pl.col("l_receiptdate") > pl.col("l_commitdate"))
    many = (
        li.group_by("l_orderkey")
        .agg(pl.col("l_suppkey").len().alias("n_supp"))
        .filter(pl.col("n_supp") > 1)
    )
    j = many.join(late, on="l_orderkey")
    one = j.group_by("l_orderkey").agg(pl.len().alias("n_late"))
    return (
        one.join(j, on="l_orderkey")
        .join(s, left_on="l_suppkey", right_on="s_suppkey")
        .join(n, left_on="s_nationkey", right_on="n_nationkey")
        .join(o, left_on="l_orderkey", right_on="o_orderkey")
        .filter(
            pl.col("n_late") == 1,
            pl.col("n_name") == "SAUDI ARABIA",
            pl.col("o_orderstatus") == "F",
        )
        .group_by("s_name")
        .agg(pl.len().alias("numwait"))
        .sort("numwait", "s_name", descending=[True, False])
        .head(100)
    )


@query
def tpch_22(pl, data):
    read = _reader(pl, data)
    c, o = read("customer"), read("orders")
    c = c.with_columns(pl.col("c_phone").str.slice(0, 2).alias("cntrycode")).filter(
        pl.col("cntrycode").is_in(["13", "31", "23", "29", "30", "18", "17"])
    )
    avg = c.filter(pl.col("c_acctbal") > 0)["c_acctbal"].mean()
    return (
        c.join(
            o.select("o_custkey").unique(),
            left_on="c_custkey",
            right_on="o_custkey",
            how="left",
            coalesce=False,
        )
        .filter(pl.col("o_custkey").is_null())
        .filter(pl.col("c_acctbal").cast(pl.Float64) > float(avg))
        .group_by("cntrycode")
        .agg(pl.len().alias("numcust"), pl.sum("c_acctbal").alias("totacctbal"))
        .sort("cntrycode")
    )
