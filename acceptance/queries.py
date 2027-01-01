"""Benchmark queries, written the way users write Polars code.

Every query takes the module under test as ``pl`` and must not import Polars itself.
Eager queries carry the 80% memory target. Lazy queries already run on the Polars
streaming engine, so they only guard against regressions.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from acceptance.lazy_queries import LAZY


@dataclass(frozen=True)
class Query:
    name: str
    run: Callable[[Any, Path], Any]
    eager: bool
    ordered: bool
    """Whether Polars documents the row order of the result."""
    float_sum: bool
    """Whether the result adds up floats. Polars does so in parallel, and the rounding
    depends on scheduling: two runs of Polars itself can differ in the last bits."""
    code: str = ""
    """What a single operation runs, see `operations.py`."""
    writes: bool = False
    """Whether the query writes files itself, called `out.*`."""
    can_be_lazy: bool = True
    """Whether the query also runs if it scans the files instead of reading them."""
    lazy: Callable[[Any, Path], Any] | None = None
    """How to write the query with a LazyFrame, if it is not enough to scan the files."""

    def run_lazy(self, pl: Any, data: Path) -> Any:
        """Run the query with LazyFrames, and collect the result once at the end."""
        result = (self.lazy or self.run)(Lazy(pl), data)
        if isinstance(result, pl.LazyFrame):
            return result.collect()
        if isinstance(result, list) and result and isinstance(result[0], pl.LazyFrame):
            return pl.collect_all(result)
        return result


class Lazy:
    """Polars, or the module under test, with functions that scan files instead of reading them."""

    def __init__(self, pl: Any) -> None:
        self._pl = pl

    def __getattr__(self, name: str) -> Any:
        return getattr(self._pl, name.replace("read_", "scan_"))


QUERIES: dict[str, Query] = {}

# They make their own data, go through parts of a DataFrame, or do what a LazyFrame cannot do
# without knowing the values, such as making a column of each.
EAGER_ONLY = {"chunks", "groups", "in_memory", "pivot", "reshape"}


def query(*, eager: bool = True, ordered: bool = True, float_sum: bool = False):
    def register(fn: Callable[[Any, Path], Any]) -> Callable[[Any, Path], Any]:
        name = fn.__name__
        can_be_lazy = eager and name not in EAGER_ONLY
        QUERIES[name] = Query(
            name, fn, eager, ordered, float_sum, can_be_lazy=can_be_lazy, lazy=LAZY.get(name)
        )
        return fn

    return register


def _fact(pl: Any, data: Path) -> Any:
    return pl.read_parquet(data / "fact.parquet")


def _dim(pl: Any, data: Path) -> Any:
    return pl.read_parquet(data / "dim.parquet")


@query()
def read_all(pl, data):
    return _fact(pl, data)


@query(float_sum=True)
def filter_sum(pl, data):
    df = _fact(pl, data)
    return df.filter(pl.col("qty") < 50).select(pl.col("price").sum(), pl.len())


@query()
def filter_rows(pl, data):
    df = _fact(pl, data)
    return df.filter((pl.col("price") > 50) & (pl.col("key_low") < 100))


@query()
def with_columns(pl, data):
    df = _fact(pl, data)
    return df.with_columns(
        total=pl.col("price") * pl.col("qty"),
        month=pl.col("ts").dt.month(),
        upper=pl.col("category").str.to_uppercase(),
    ).select("id", "total", "month", "upper")


@query(ordered=False, float_sum=True)
def group_low(pl, data):
    df = _fact(pl, data)
    return df.group_by("category").agg(
        pl.col("price").mean(),
        pl.col("qty").sum(),
        pl.col("price").max().alias("top"),
        pl.len(),
    )


@query(ordered=False, float_sum=True)
def group_high(pl, data):
    df = _fact(pl, data)
    return df.group_by("key_high").agg(pl.col("price").sum(), pl.col("qty").max())


@query(ordered=False)
def group_high_string(pl, data):
    df = _fact(pl, data)
    return df.group_by("user").agg(pl.col("qty").sum(), pl.col("ts").max())


@query()
def group_median(pl, data):
    df = _fact(pl, data)
    return df.group_by("key_low").agg(pl.col("price").median()).sort("key_low")


@query()
def sort_float(pl, data):
    df = _fact(pl, data)
    return df.sort("price", "id")


@query()
def sort_string(pl, data):
    df = _fact(pl, data)
    return df.sort("user", "id", descending=[True, False])


@query()
def top_k(pl, data):
    df = _fact(pl, data)
    return df.sort("price", "id", descending=[True, False], nulls_last=True).head(100)


@query()
def join_group(pl, data):
    joined = _fact(pl, data).join(_dim(pl, data), on="key_high", how="inner")
    return joined.group_by("segment").agg(pl.col("qty").sum(), pl.len()).sort("segment")


@query(ordered=False)
def join_left(pl, data):
    return _fact(pl, data).join(_dim(pl, data), on="key_high", how="left")


@query()
def window_mean(pl, data):
    df = _fact(pl, data)
    return df.select("id", pl.col("qty").mean().over("key_low").alias("mean_qty"))


@query(ordered=False)
def unique(pl, data):
    df = _fact(pl, data)
    return df.select("key_low", "category").unique()


@query(float_sum=True)
def duplicates(pl, data):
    """The first row of each user, and those that cost more than the average."""
    df = _fact(pl, data)
    first = df.unique(subset="user", keep="first", maintain_order=True)
    expensive = first.filter(pl.col("price") > pl.col("price").mean())
    n_repeated = df.select(pl.col("id").is_duplicated().sum()).item()
    return expensive.group_by("category", maintain_order=True).agg(
        pl.len(), pl.col("price").sum(), n_repeated=n_repeated
    )


@query()
def by_day(pl, data):
    df = _fact(pl, data)
    return df.group_by_dynamic("ts", every="1d").agg(pl.col("qty").sum(), pl.col("price").max())


@query()
def files_filter(pl, data):
    """A table in several files."""
    df = pl.read_parquet(data / "fact_parts" / "*.parquet")
    return df.filter(pl.col("qty") < 5)


@query()
def files_concat(pl, data):
    """Several files that are read and changed in a loop."""
    dfs = []
    for file in sorted((data / "fact_parts").glob("*.parquet")):
        df = pl.read_parquet(file).filter(pl.col("qty") < 50)
        dfs.append(df.with_columns(part=pl.lit(file.stem)))
    df = pl.concat(dfs)
    return df.group_by("part", "category").agg(pl.len(), pl.max("price")).sort("part", "category")


@query()
def lazy_from_eager(pl, data):
    """A lazy query on a table that is derived from the one that is read."""
    df = _fact(pl, data).filter(pl.col("qty") < 50)
    by_user = df.lazy().group_by("key_low").agg(pl.col("price").max(), pl.col("ts").min())
    return by_user.sort("key_low").collect()


@query()
def csv_group(pl, data):
    df = pl.read_csv(data / "fact.csv")
    return df.group_by("key_low").agg(pl.col("qty").sum(), pl.len()).sort("key_low")


@query(float_sum=True)
def csv_session(pl, data):
    """Read text, clean it up, and use the result a few times."""
    df = pl.read_csv(data / "fact.csv", try_parse_dates=True)
    df = df.filter(pl.col("qty") > 10).with_columns(total=pl.col("price") * pl.col("qty"))
    by_day = df.group_by(pl.col("ts").dt.date().alias("day")).agg(pl.col("total").sum())
    largest = df.sort("total", descending=True).head(1000)
    return largest.select("id", day=pl.col("ts").dt.date()).join(
        by_day, on="day", how="left", maintain_order="left"
    )


@query(float_sum=True)
def ipc_session(pl, data):
    """Read an Arrow file, and use it a few times."""
    df = pl.read_ipc(data / "fact.arrow")
    users = df.filter(pl.col("price") > 50).select(pl.col("user").n_unique()).item()
    by_category = df.group_by("category").agg(pl.col("price").mean()).sort("category")
    return by_category.with_columns(users=pl.lit(users))


@query(ordered=False, float_sum=True)
def session(pl, data):
    """Many operations on a table that is read once, as in a report or a notebook."""
    df = _fact(pl, data)
    results = [
        df.group_by("category").agg(pl.col("price").mean().alias("value")),
        df.group_by("category").agg(pl.col("price").max().alias("value")),
        df.group_by("category").agg(pl.col("qty").mean().alias("value")),
        df.filter(pl.col("price") > 50).group_by("category").agg(value=pl.col("qty").mean()),
        df.filter(pl.col("price") < 10).group_by("category").agg(value=pl.col("qty").mean()),
        df.with_columns(value=pl.col("price") * pl.col("qty"))
        .group_by("category")
        .agg(pl.col("value").sum()),
        df.group_by("category").agg(pl.col("key_low").n_unique().cast(pl.Float64).alias("value")),
        df.select("category", value=pl.col("price")).group_by("category").agg(pl.median("value")),
        pl.DataFrame({"category": ["all"], "value": [df["price"].max()]}),
        pl.DataFrame({"category": ["rows"], "value": [float(df.height)]}),
    ]
    return pl.concat([r.with_columns(step=pl.lit(i)) for i, r in enumerate(results)])


@query(ordered=False, float_sum=True)
def session_derived(pl, data):
    """Many operations on a table that is derived from the one that is read."""
    clean = _fact(pl, data).filter(pl.col("qty") < 50)
    clean = clean.with_columns(total=pl.col("price") * pl.col("qty"))
    results = [
        clean.group_by("category").agg(value=pl.col("total").sum()),
        clean.group_by("category").agg(value=pl.col("price").max()),
        clean.group_by("category").agg(value=pl.col("qty").mean()),
        clean.sort("price", "id").group_by("category").agg(value=pl.col("total").first()),
        pl.DataFrame({"category": ["rows"], "value": [float(clean.height)]}),
    ]
    return pl.concat([r.with_columns(step=pl.lit(i)) for i, r in enumerate(results)])


@query(float_sum=True)
def in_memory(pl, data):
    """Many operations on data that the program has made itself, instead of reading it."""
    n = pl.scan_parquet(data / "fact.parquet").select(pl.len()).collect().item()
    rng = np.random.default_rng(0)
    df = pl.DataFrame(
        {
            "id": np.arange(n),
            "key_low": rng.integers(0, 500, n),
            "key_high": rng.integers(0, n // 4, n),
            "price": rng.random(n) * 100,
            "qty": rng.integers(1, 100, n).astype(np.int32),
        }
    )
    by_price = df.sort("price", "id")
    large = df.filter(pl.col("qty") > 10)
    per_key = df.group_by("key_high").agg(total=pl.col("price").sum())
    joined = df.join(per_key, on="key_high", how="left")
    results = [
        by_price.group_by("key_low").agg(value=pl.col("price").first()),
        large.group_by("key_low").agg(value=pl.col("price").mean()),
        joined.group_by("key_low").agg(value=pl.col("total").mean()),
    ]
    return pl.concat([r.sort("key_low") for r in results])


@query(float_sum=True)
def cleanup(pl, data):
    """Select rows by text, which has to run at once, and use the result twice."""
    df = _fact(pl, data)
    categories = df["category"].unique().sort().to_list()
    df = df.filter(pl.col("category").is_in(categories[1:]) & pl.col("user").str.contains("[1-9]"))
    prices = df.group_by("category").agg(value=pl.col("price").mean()).sort("category")
    quantities = df.group_by("key_low").agg(value=pl.col("qty").mean()).sort("key_low")
    return pl.concat([prices.select("value"), quantities.select("value")])


@query(float_sum=True)
def features(pl, data):
    """Add and change columns step by step, in ways that need the whole column."""
    df = _fact(pl, data)
    df = df.with_columns(
        pl.col("price").fill_null(0.0),
        pl.col("qty").cast(pl.Int32),
        total=(pl.col("price") * pl.col("qty")).round(2),
    )
    df = df.with_columns(
        rank=pl.col("total").rank(),
        share=pl.col("total") / pl.col("total").max().over("category"),
        previous=pl.col("price").shift(1),
        running=pl.col("qty").cum_sum(),
        large=pl.col("total") > pl.col("total").mean(),
    )
    by_category = df.group_by("category").agg(
        pl.col("share").mean(), pl.col("rank").min(), pl.col("running").max()
    )
    large = df.filter("large").group_by("category").agg(pl.col("previous").mean())
    return by_category.join(large, on="category").sort("category")


@query(float_sum=True)
def first_rows(pl, data):
    """Work on a large part of the rows."""
    df = _fact(pl, data)
    df = df.head(df.height * 3 // 5)
    prices = df.group_by("category").agg(value=pl.col("price").mean()).sort("category")
    quantities = df.group_by("key_low").agg(value=pl.col("qty").mean()).sort("key_low")
    return pl.concat([prices.select("value"), quantities.select("value")])


@query(float_sum=True)
def describe(pl, data):
    # The mean of a time is rounded to microseconds, after additions in any order.
    return _fact(pl, data).drop("ts").describe()


@query(ordered=False, float_sum=True)
def pivot(pl, data):
    """Create hundreds of columns."""
    return _fact(pl, data).pivot(
        "key_low", index="category", values="price", aggregate_function="mean"
    )


@query(ordered=False, float_sum=True)
def reshape(pl, data):
    """Turn columns into rows, and the values of a column into columns."""
    df = _fact(pl, data)
    long = df.unpivot(on=["price", "qty"], index="category")
    wide = df.select("qty", "category").to_dummies("category")
    return pl.concat(
        [
            long.group_by("variable").agg(pl.col("value").sum()),
            wide.sum().unpivot().select("variable", value=pl.col("value").cast(pl.Float64)),
        ]
    )


@query(float_sum=True)
def groups(pl, data):
    """Go through the groups of a sample one by one."""
    df = _fact(pl, data).sample(fraction=0.5, seed=1)
    rows = [
        (key, group.height, group["price"].max(), group["id"].sum())
        for (key,), group in df.group_by("category")
    ]
    return pl.DataFrame(rows, schema=["category", "n", "price", "id"], orient="row").sort(
        "category"
    )


@query()
def chunks(pl, data):
    """Go through the rows in small pieces."""
    df = _fact(pl, data)
    df.insert_column(
        0, pl.Series("row", range(100)).sample(df.height, with_replacement=True, seed=1)
    )
    rows = [
        (i, rows["row"].sum(), rows["qty"].sum()) for i, rows in enumerate(df.iter_slices(50_000))
    ]
    return pl.DataFrame(rows, schema=["i", "row", "qty"], orient="row")


@query()
def series_filter(pl, data):
    """Select rows with `df["column"]`, as in pandas."""
    df = _fact(pl, data)
    cheap = df.filter((df["price"] < 20) & (df["qty"] >= 10))
    few = df.filter(df["category"].is_in(["category_1", "category_2"]) | df["price"].is_null())
    return pl.concat([cheap.select("id", "category"), few.select("id", "category")])


@query(float_sum=True)
def series_values(pl, data):
    """Compute with columns on their own."""
    df = _fact(pl, data)
    total = (df["price"] * df["qty"]).fill_null(0)
    score = (df["price"] - df["price"].mean()) / df["price"].std()
    categories = df["category"].str.to_uppercase().value_counts(sort=True, name="n")
    values = {
        "revenue": total.sum(),
        "largest": total.max(),
        "median": df["price"].median(),
        "high scores": (score > 2).sum(),
        "users": df["user"].n_unique(),
        "in March": (df["ts"].dt.month() == 3).sum(),
        "changes": (df["key_low"] != df["key_low"].shift(1)).sum(),
        "most": categories["n"][0],
    }
    return pl.DataFrame({"name": list(values), "value": [float(v) for v in values.values()]})


@query(eager=False, float_sum=True)
def lazy_filter_sum(pl, data):
    lf = pl.scan_parquet(data / "fact.parquet")
    return lf.filter(pl.col("qty") < 50).select(pl.col("price").sum(), pl.len()).collect()


@query(eager=False, ordered=False, float_sum=True)
def lazy_group_high(pl, data):
    lf = pl.scan_parquet(data / "fact.parquet")
    return lf.group_by("key_high").agg(pl.col("price").sum(), pl.col("qty").max()).collect()


@query(eager=False)
def lazy_sort(pl, data):
    lf = pl.scan_parquet(data / "fact.parquet")
    return lf.sort("price", "id").collect()


@query(eager=False)
def lazy_join_group(pl, data):
    fact = pl.scan_parquet(data / "fact.parquet")
    dim = pl.scan_parquet(data / "dim.parquet")
    joined = fact.join(dim, on="key_high", how="inner")
    return joined.group_by("segment").agg(pl.col("qty").sum(), pl.len()).sort("segment").collect()
