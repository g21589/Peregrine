# Benchmarks

Peak memory and run time of Peregrine 0.0.7 and Polars 2.2.0: every operation of the public API that
works on data, 40 whole programs and the 22 queries of TPC-H. [README](../README.md#performance)
shows a selection.

## How it was measured

Every operation is one line of code, which runs on its own in a new process, together with opening the
table that it uses. It is measured in three ways:

| Column | Code |
|---|---|
| DataFrame | Polars, `df = pl.read_parquet("fact.parquet")` and then `df.sort("price")` |
| LazyFrame | Polars, `df = pl.scan_parquet("fact.parquet")` and then `df.sort("price").collect()` |
| Peregrine | The same code as for DataFrame |

- **Memory** is the most that the process took on top of what it took before the first line, the median
  of three runs.
- **Time** is that of the fastest of three runs, with reading the file from the page cache and going
  through the whole result. The three ways take turns.
- **LazyFrame** uses the engine that Polars chooses by default, which is the streaming engine.
  Operations that write a file use `sink_parquet` and the like there. A dash means that a LazyFrame does
  not have the operation in Polars. A program has to call `collect()` for it, and then needs what it
  needs with a DataFrame. In Peregrine, a LazyFrame
  [has these operations](differences.md#all-dataframe-operations-on-a-lazyframe).
- **▲** marks where Peregrine takes more memory than the LazyFrame of Polars (by more than 10% and
  32 MB), or longer than either (by more than 10% and 50 ms). Smaller differences are within the noise.
- The first table has the medians over the operations of each group. A speed of 2.0× means half the
  time.
- `df` has 20 million rows and 8 columns, and takes 1.8 GB in memory. `dim` has 4 million rows, `types`
  20 million, `text` and `nested` 10 million each. [`datagen.py`](../acceptance/datagen.py) makes them
  up. Tables of less than 64 MB are read at once, and gain nothing.
- The whole programs are in [`queries.py`](../acceptance/queries.py) and
  [`tpch.py`](../acceptance/tpch.py). Most of them run unchanged as lazy queries if they scan the files.
  Those that look at a DataFrame in between were rewritten for that, in
  [`lazy_queries.py`](../acceptance/lazy_queries.py). "Peregrine, lazy" runs this code with Peregrine.
- The queries of TPC-H run on data of scale 2, with 12 million order lines. They are written for this
  comparison, so these are no official TPC-H results. "Failed" means that the system stopped the
  process, as it ran out of memory.
- This ran on a virtual machine with Linux, 4 cores of an Intel Xeon processor and 16 GB of RAM, in
  January 2027. [`acceptance/`](../acceptance/README.md#running) runs it again.

The results of all operations were compared as well. They are identical to the last bit, except for
sums of floats and what is computed from them (see
[Differences](differences.md)), and two that differ between two runs of Polars too:
`approx_quantile`, and the numbers that `cat.physical` returns.

## Results

<!-- results: start -->

| | Number | Less memory than DataFrame | Less memory than LazyFrame | Speed, DataFrame = 1 | Speed, LazyFrame = 1 |
|---|--:|--:|--:|--:|--:|
| Reading files | 12 | 88% | 89% | 1.1× | 1.1× |
| Writing files, and converting to and from other formats | 34 | 91% | 57% | 1.3× | 1.0× |
| DataFrames: rows and columns | 90 | 97% | 85% | 2.1× | 1.1× |
| Joins, and putting tables together | 23 | 92% | 89% | 1.5× | 1.2× |
| Groups: methods of `group_by` | 24 | 97% | 56% | 3.0× | 1.0× |
| Statistics of 500 groups, `df.group_by("key_low").agg(…)` | 46 | 98% | 41% | 4.6× | 1.0× |
| Statistics of 5 million groups, `df.group_by("key_high").agg(…)` | 46 | 96% | 78% | 2.9× | 1.1× |
| Window functions, `df.select(…)` | 17 | 92% | 77% | 2.3× | 0.9× |
| Expressions: arithmetic, `df.select(…)` | 47 | 99% | 84% | 4.2× | 1.0× |
| Expressions: comparisons and conditions, `df.select(…)` | 27 | 99% | 42% | 4.7× | 0.9× |
| Expressions: statistics of a column, `df.select(…)` | 48 | 99% | 33% | 5.4× | 1.0× |
| Expressions: order and selection, `df.select(…)` | 38 | 95% | 58% | 4.4× | 1.0× |
| Expressions: running and moving values, `df.select(…)` | 39 | 98% | 79% | 3.9× | 1.1× |
| Expressions: missing values, conversions and own functions, `df.select(…)` | 24 | 98% | 75% | 4.1× | 0.9× |
| Text: `.str`, `text.select(…)` | 49 | 97% | 81% | 3.1× | 1.0× |
| Dates and times: `.dt`, `types.select(…)` | 47 | 98% | 80% | 4.3× | 1.0× |
| Lists: `.list`, `nested.select(…)` | 44 | 97% | 65% | 3.6× | 1.1× |
| Arrays: `.arr`, `nested.select(…)` | 32 | 98% | 62% | 4.9× | 1.1× |
| Structs, maps, categories and binary data: `.struct`, `.map`, `.cat`, `.bin` | 33 | 98% | 72% | 3.6× | 1.0× |
| Single columns: `df["price"]` | 32 | 98% | – | 4.8× | – |
| Functions | 45 | 98% | 79% | 3.9× | 1.0× |
| Lazy queries | 19 | – | 79% | – | 1.0× |
| Whole programs | 36 | 95% | 80% | 2.4× | 1.0× |
| The 22 queries of TPC-H | 22 | 96% | 60% more | 3.2× | 0.6× |
| **All single operations, except lazy queries** | 797 | 98% | 75% | 3.8× | 1.0× |

Of the 797 single operations, 772 take at least 80% less memory than with a DataFrame of Polars, and none take longer. 685 of them can be written with a LazyFrame. Compared with that, 131 are faster in Peregrine, 55 take longer, and 5 take more memory, by more than what counts as noise.

<details>
<summary>The 5 that take more memory than with a LazyFrame of Polars, the largest difference first</summary>

- `df.select(pl.col("id").bottom_k_by(["price", "id"], 100))`
- `df.select(pl.col("id").top_k_by(["price", "id"], 100))`
- `df.group_by("key_low").agg(pl.cov("price", "qty"))`
- `df.group_by("key_low").agg(pl.corr("price", "qty"))`
- `df.group_by("key_low").agg(pl.col("price").approx_n_unique())`

</details>

<details>
<summary>The 55 that take longer than with a LazyFrame of Polars, the largest difference first</summary>

- `df.group_by("key_high").agg(pl.col("qty").entropy())`
- `df.select(pl.concat_arr("key_low", "qty"))`
- `text.select(pl.col("point").str.from_code_point())`
- `df.group_by("key_high").agg(pl.cov("price", "qty"))`
- `df.group_by("key_high").agg(pl.corr("price", "qty"))`
- `nested.head(500_000).select(pl.col("numbers").list.sort())`
- `df.group_by("key_high").agg(pl.col("price").approx_n_unique())`
- `text.select(pl.col("hex").str.decode("hex"))`
- `nested.head(500_000).select(pl.col("vector").arr.sort())`
- `types.select(pl.col("raw").bin.encode("hex").cast(pl.Binary).bin.decode("hex"))`
- `df.join(dim, on="key_high", how="right")`
- `df.select(pl.col("id").bottom_k_by(["price", "id"], 100))`
- `nested.select(pl.col("numbers").list.gather([0, 0]).list.to_array(2))`
- `df.group_by("key_low").agg(pl.corr("price", "qty"))`
- `df.group_by("key_low").agg(pl.cov("price", "qty"))`
- `df.select(pl.col("id").reshape((-1, 4)))`
- `df.select(pl.col("id").top_k_by(["price", "id"], 100))`
- `df.group_by("key_low").agg(pl.col("price").approx_n_unique())`
- `nested.select("id", "point").unnest("point")`
- `types.head(1_000_000).select(pl.date_ranges("day", pl.col("day") + pl.duration(days=3)))`
- `df.group_by("key_high").agg(pl.col("qty").bitwise_xor())`
- `df.group_by("key_high").agg(pl.col("qty").bitwise_and())`
- `types.head(1_000_000).select(pl.time_ranges(pl.time(0), "clock", "1h"))`
- `types.head(1_000_000).select(pl.datetime_ranges("ts", pl.col("ts") + pl.duration(hours=3), "1h"))`
- `df.group_by("key_high").agg(pl.col("qty").bitwise_or())`
- `df.select(pl.col("price").extend_constant(0.0, 1000))`
- `df.select(pl.col("price").append(pl.col("qty").cast(pl.Float64)))`
- `df.select(pl.col("price").drop_nans())`
- `nested.select(pl.col("numbers").list.explode())`
- `df.reverse()`
- `df.select(pl.col("price").diff().over("key_high"))`
- `df.select(pl.col("price").fill_null(pl.col("price").mean()))`
- `df.select(pl.int_ranges(0, pl.col("qty") % 5))`
- `df.select(pl.col("price").cut([10, 20, 50]))`
- `df.select(pl.col("price").max().over("key_high"))`
- `df.select(pl.col("price").bin_quantiles(4, labels=False))`
- `df.select(pl.col("qty").repeat_by(3))`
- `df.select(pl.rolling_cov("price", "qty", window_size=10))`
- `df.select(pl.col("price").cum_sum().over("key_low"))`
- `df.select(pl.col("price").rolling_mean(10).over("key_low"))`
- `nested.select(pl.col("vector").arr.explode())`
- `text.select(pl.col("json").str.json_path_match("$.b"))`
- `nested.select(pl.col("pairs").list.to_map().map.entries())`
- `nested.select(pl.col("pairs").list.to_map())`
- `pl.merge_sorted([df, df.gather_every(3)], key="id")`
- `nested.select(pl.col("pairs").list.to_map().map.keys())`
- `df.select(pl.concat_list("price", "qty"))`
- `df.select(pl.list("price", "qty"))`
- `df.group_by("key_high").agg(pl.col("price").has_nulls())`
- `df.select(pl.col("price").shift(1).over("key_low"))`
- `text.select(pl.col("json").str.json_decode(pl.Struct({"a": pl.Int64, "b": pl.String})))`
- `nested.select(pl.col("numbers").list.diff())`
- `df.merge_sorted(df.gather_every(3), key="id")`
- `df.select(pl.col("price").ewm_sum_by("ts", half_life="1m"))`
- `df.select(pl.col("price").max().over("user"))`

</details>

<details>
<summary><b>Reading files</b> (12)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `pl.read_parquet("fact.parquet")` | 1,894 | 1,889 | 111 | 0.97 | 0.95 | 0.67 |
| `pl.read_parquet("fact.parquet", columns=["id", "price"])` | 334 | 332 | 37 | 0.24 | 0.24 | 0.22 |
| `pl.read_parquet("fact_parts/*.parquet")` | 1,886 | 1,887 | 118 | 0.98 | 1.02 | 0.66 |
| `pl.read_csv("fact.csv")` | 1,767 | 1,770 | 226 | 1.04 | 1.05 | 1.05 |
| `pl.read_csv("fact.csv", columns=["id", "price"])` | 612 | 614 | 113 | 0.39 | 0.38 | 0.43 |
| `pl.read_ipc("fact.arrow")` | 2,429 | 2,430 | 130 | 0.98 | 0.99 | 0.81 |
| `pl.read_ipc_stream("fact.arrows")` | 1,753 | – | 379 | 2.84 | – | 2.90 |
| `pl.read_ndjson("fact.ndjson")` | 1,568 | 1,564 | 168 | 1.17 | 1.20 | 1.03 |
| `pl.read_json("fact.json")` | 2,932 | – | 148 | 2.75 | – | 1.06 |
| `pl.read_lines("fact.csv")` | 1,379 | 1,315 | 443 | 1.32 | 1.31 | 1.29 |
| `pl.read_avro("fact.avro")` | 822 | – | 173 | 1.39 | – | 0.68 |
| `pl.read_database("SELECT * FROM fact", sqlite3.connect("fact.sqlite"))` | 1,094 | – | 295 | 5.26 | – | 4.79 |

</details>

<details>
<summary><b>Writing files, and converting to and from other formats</b> (34)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `df.write_parquet("out.parquet")` | 1,899 | 257 | 70 | 2.53 | 2.32 | 2.24 |
| `df.write_csv("out.csv")` | 1,873 | 283 | 103 | 2.67 | 2.44 | 2.40 |
| `df.write_ipc("out.arrow")` | 1,881 | 247 | 125 | 1.63 | 1.30 | 1.19 |
| `df.write_ipc_stream("out.arrows")` | 3,304 | – | 215 | 1.79 | – | 1.29 |
| `df.write_ndjson("out.ndjson")` | 1,881 | 260 | 128 | 3.86 | 3.31 | 3.31 |
| `df.write_json("out.json")` | 1,903 | – | 165 | 9.51 | – | 9.02 |
| `df.write_avro("out.avro")` | 1,903 | – | 149 | 3.36 | – | 3.05 |
| `len(df.serialize())` | 4,958 | – | 1,896 | 2.18 | – | 1.79 |
| `pl.DataFrame.deserialize(io.BytesIO(df.serialize()))` | 5,813 | – | 2,098 | 3.84 | – | 3.36 |
| `df.to_arrow()` | 2,712 | – | 1,666 | 0.95 | – | 0.72 |
| `df.to_pandas()` | 4,754 | – | 2,024 | 1.19 | – | 1.23 |
| `df.select("id", "price", "qty").to_numpy()` | 2,785 | – | 510 | 0.80 | – | 0.36 |
| `df["price"].to_numpy()` | 2,019 | – | 179 | 0.76 | – | 0.16 |
| `df["price"].to_pandas()` | 2,177 | – | 180 | 0.69 | – | 0.12 |
| `df["price"].to_arrow()` | 2,020 | – | 180 | 0.65 | – | 0.12 |
| `df["price"].to_list()` | 2,571 | – | 757 | 1.17 | – | 0.46 |
| `df.to_dict()` | 1,875 | – | 70 | 1.12 | – | 0.90 |
| `df.head(1_000_000).to_dicts()` | 2,464 | – | 756 | 2.11 | – | 1.60 |
| `df.to_struct()` | 1,885 | – | 127 | 0.97 | – | 0.90 |
| `df.to_series(3)` | 1,875 | – | 32 | 0.62 | – | 0.14 |
| `df.to_init_repr()` | 1,872 | – | 11 | 0.59 | – | 0.03 |
| `df.head(1_000_000).rows()` | 2,220 | – | 514 | 1.51 | – | 1.02 |
| `df.head(1_000_000).rows_by_key("key_low")` | 2,176 | – | 451 | 1.48 | – | 1.02 |
| `sum(qty for (qty,) in df.select("qty").iter_rows())` | 1,871 | – | 24 | 2.25 | – | 1.95 |
| `sum(part["qty"].sum() for part in df.iter_slices(100_000))` | 1,869 | – | 21 | 0.62 | – | 0.07 |
| `[column.null_count() for column in df.iter_columns()]` | 1,869 | – | 47 | 0.59 | – | 0.50 |
| `pl.from_arrow(df.to_arrow())` | 3,324 | – | 2,259 | 1.41 | – | 1.18 |
| `pl.from_pandas(df.to_pandas())` | 4,865 | – | 2,309 | 1.86 | – | 1.92 |
| `pl.from_numpy(df.select("id", "qty").to_numpy(), schema=["id", "qty"])` | 2,331 | – | 344 | 0.79 | – | 0.28 |
| `pl.from_dataframe(df.select("id", "price").to_arrow())` | 2,189 | – | 642 | 0.73 | – | 0.32 |
| `pl.from_dict(df.to_dict())` | 1,888 | – | 111 | 1.04 | – | 0.73 |
| `pl.from_dicts(df.head(1_000_000).to_dicts())` | 2,547 | – | 761 | 3.09 | – | 2.61 |
| `pl.from_records(df.head(1_000_000).rows(), orient="row")` | 2,285 | – | 513 | 2.76 | – | 2.31 |
| `pl.json_normalize(df.select("id", "qty").head(1_000_000).to_dicts())` | 2,249 | – | 456 | 2.54 | – | 1.94 |

</details>

<details>
<summary><b>DataFrames: rows and columns</b> (90)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `df.filter(pl.col("price") > 50)` | 2,118 | 364 | 54 | 0.90 | 0.61 | 0.59 |
| `df.filter(pl.col("category") == "category_7")` | 1,876 | 41 | 34 | 0.68 | 0.43 | 0.44 |
| `df.filter(pl.col("user").str.contains("99"))` | 1,942 | 139 | 52 | 0.81 | 0.58 | 0.60 |
| `df.filter(pl.col("price") > pl.col("price").mean())` | 2,288 | 1,664 | 67 | 0.96 | 0.88 | 0.70 |
| `df.filter(df["price"] > 50)` | 2,125 | – | 53 | 0.85 | – | 0.57 |
| `df.remove(pl.col("price") > 50)` | 3,018 | 1,501 | 106 | 1.26 | 1.11 | 0.77 |
| `df.select("id", "price")` | 1,873 | 334 | 37 | 0.76 | 0.27 | 0.25 |
| `df.select(total=pl.col("price") * pl.col("qty"))` | 2,028 | 187 | 31 | 0.69 | 0.17 | 0.17 |
| `df.select_seq(total=pl.col("price") * pl.col("qty"))` | 2,025 | 188 | 30 | 0.71 | 0.17 | 0.14 |
| `df.with_columns(total=pl.col("price") * pl.col("qty"))` | 2,045 | 2,042 | 156 | 1.10 | 1.07 | 0.80 |
| `df.with_columns_seq(total=pl.col("price") * pl.col("qty"))` | 2,040 | 2,038 | 159 | 1.10 | 1.08 | 0.79 |
| `df.with_row_index()` | 1,963 | 1,960 | 188 | 1.03 | 1.04 | 0.91 |
| `df.drop("user", "category")` | 1,873 | 819 | 60 | 0.72 | 0.51 | 0.39 |
| `df.drop_in_place("user")` | 1,875 | – | 73 | 0.84 | – | 0.31 |
| `df.get_column("price")` | 1,871 | – | 31 | 0.63 | – | 0.14 |
| `df.get_columns()` | 1,881 | – | 73 | 1.08 | – | 0.87 |
| `df.insert_column(0, (pl.col("qty") * 2).alias("double"))` | 1,973 | – | 156 | 1.02 | – | 0.74 |
| `df.replace_column(4, df["qty"] * 2)` | 1,962 | – | 207 | 1.03 | – | 0.91 |
| `df.hstack(df.select(double=pl.col("qty") * 2))` | 1,964 | – | 180 | 1.04 | – | 0.95 |
| `df.cast({"qty": pl.Float64, "id": pl.String})` | 2,280 | 2,099 | 127 | 2.00 | 1.36 | 0.95 |
| `df.match_to_schema(df.schema)` | 1,885 | 1,882 | 111 | 1.34 | 1.23 | 0.92 |
| `df.map_columns("price", lambda column: column * 2)` | 2,029 | – | 150 | 1.18 | – | 0.83 |
| `df.head(1_000_000).map_rows(lambda row: (row[0], row[4] * 2))` | 1,871 | – | 136 | 1.52 | – | 0.96 |
| `df.sort("price")` | 4,692 | 3,795 | 438 | 3.46 | 2.37 | 2.36 |
| `df.sort("key_high")` | 4,785 | 3,596 | 430 | 3.36 | 2.70 | 2.43 |
| `df.sort("user")` | 4,776 | 3,483 | 431 | 7.92 | 4.53 | 2.71 |
| `df.sort("key_low", "price", descending=[False, True])` | 4,879 | 4,215 | 422 | 3.19 | 3.56 | 2.34 |
| `df.select("price").sort("price")` | 2,170 | 517 | 59 | 0.93 | 0.29 | 0.18 |
| `df.is_sorted("ts")` | 1,871 | – | 26 | 0.63 | – | 0.12 |
| `df.top_k(100, by=["price", "id"])` | 4,164 | 128 | 85 | 1.56 | 0.38 | 0.39 |
| `df.bottom_k(100, by=["price", "id"])` | 4,161 | 112 | 59 | 1.59 | 0.39 | 0.40 |
| `df.reverse()` | 3,605 | 2,288 | 396 | 1.68 | 1.22 | 1.75 ▲ |
| `df.head(1000)` | 1,869 | 14 | 11 | 0.58 | 0.02 | 0.01 |
| `df.tail(1000)` | 1,870 | 13 | 9 | 0.62 | 0.01 | 0.02 |
| `df.slice(df.height // 4, df.height // 2)` | 1,871 | 975 | 104 | 0.80 | 0.53 | 0.37 |
| `df.gather(np.arange(0, df.height, 3)[::-1])` | 2,508 | – | 319 | 1.65 | – | 1.45 |
| `df.gather_every(3)` | 2,396 | 1,062 | 107 | 0.90 | 0.77 | 0.67 |
| `df.row(1000)` | 1,870 | – | 10 | 0.59 | – | 0.01 |
| `df.row(by_predicate=pl.col("id") == 1000)` | 1,873 | – | 13 | 0.62 | – | 0.02 |
| `df.item(1000, "price")` | 1,872 | – | 7 | 0.60 | – | 0.01 |
| `df.sample(fraction=0.1, seed=1)` | 2,103 | – | 274 | 1.02 | – | 0.92 |
| `df.sample(fraction=1.0, shuffle=True, seed=1)` | 3,580 | – | 833 | 4.66 | – | 3.38 |
| `df.shift(1)` | 1,893 | 1,892 | 150 | 1.05 | 1.24 | 0.79 |
| `df.unique("key_low")` | 3,361 | 121 | 64 | 0.97 | 0.60 | 0.66 |
| `df.unique("user", keep="first", maintain_order=True)` | 4,461 | 1,130 | 189 | 2.51 | 4.13 | 1.35 |
| `df.unique()` | 7,934 | 5,418 | 112 | 3.94 | 2.91 | 0.83 |
| `df.n_unique("user")` | 2,012 | – | 190 | 3.29 | – | 0.78 |
| `df.n_unique()` | 7,363 | – | 24 | 4.57 | – | 0.12 |
| `df.select("key_high", "qty").is_duplicated()` | 5,170 | – | 164 | 1.92 | – | 0.78 |
| `df.select("key_high", "qty").is_unique()` | 5,185 | – | 163 | 1.69 | – | 0.66 |
| `df.drop_nulls()` | 3,190 | 1,830 | 96 | 1.16 | 1.15 | 0.85 |
| `df.drop_nans()` | 1,892 | 1,899 | 168 | 1.04 | 1.08 | 0.78 |
| `df.fill_null(0)` | 2,040 | 1,885 | 126 | 1.03 | 1.01 | 0.72 |
| `df.fill_null(strategy="forward")` | 3,237 | 1,883 | 158 | 1.29 | 1.07 | 0.78 |
| `df.fill_nan(0)` | 1,891 | 1,895 | 146 | 0.99 | 0.98 | 0.73 |
| `df.select("id", "price").interpolate()` | 2,324 | 344 | 265 | 0.84 | 0.29 | 0.27 |
| `df.null_count()` | 1,867 | 91 | 46 | 0.60 | 0.50 | 0.47 |
| `df.count()` | 1,873 | 86 | 48 | 0.62 | 0.48 | 0.47 |
| `df.select("price", "qty").sum()` | 1,870 | 31 | 22 | 0.68 | 0.12 | 0.11 |
| `df.select("price", "qty").mean()` | 1,873 | 34 | 21 | 0.63 | 0.12 | 0.11 |
| `df.select("price", "qty").median()` | 1,898 | 341 | 115 | 0.65 | 0.17 | 0.21 |
| `df.min()` | 1,868 | 97 | 55 | 0.73 | 0.52 | 0.52 |
| `df.max()` | 1,866 | 116 | 54 | 0.81 | 0.56 | 0.53 |
| `df.select("price", "qty").std()` | 1,872 | 34 | 23 | 0.66 | 0.12 | 0.12 |
| `df.select("price", "qty").var()` | 1,867 | 39 | 23 | 0.65 | 0.11 | 0.12 |
| `df.select("price", "qty").quantile(0.9)` | 1,897 | 336 | 115 | 0.66 | 0.18 | 0.19 |
| `df.select("price", "qty").product()` | 2,025 | – | 42 | 0.71 | – | 0.17 |
| `df.select("price", "qty", "key_low").drop_nulls().corr()` | 3,318 | – | 489 | 1.15 | – | 0.56 |
| `df.describe()` | 2,048 | 1,820 | 121 | 0.98 | 0.96 | 0.95 |
| `df.select("price", "qty", "key_low").sum_horizontal()` | 2,038 | – | 51 | 0.70 | – | 0.17 |
| `df.select("price", "qty", "key_low").mean_horizontal()` | 2,048 | – | 49 | 0.75 | – | 0.22 |
| `df.select("price", "qty", "key_low").min_horizontal()` | 2,038 | – | 50 | 0.75 | – | 0.18 |
| `df.select("price", "qty", "key_low").max_horizontal()` | 2,036 | – | 51 | 0.76 | – | 0.18 |
| `df.select("price", "qty", "key_low").fold(lambda a, b: a + b)` | 2,329 | – | 42 | 0.87 | – | 0.20 |
| `df.hash_rows()` | 2,164 | – | 278 | 0.88 | – | 0.80 |
| `df.equals(pl.read_parquet("fact.parquet"))` | 3,667 | – | 135 | 1.69 | – | 1.11 |
| `df.estimated_size()` | 1,866 | – | 65 | 0.70 | – | 0.52 |
| `df.rechunk()` | 3,238 | – | 108 | 1.26 | – | 0.72 |
| `df.shrink_to_fit()` | 3,204 | – | 109 | 1.52 | – | 0.74 |
| `df.glimpse(return_type="string")` | 1,869 | – | 10 | 0.61 | – | 0.05 |
| `df.pivot("key_low", index="category", values="price", aggregate_function="mean")` | 2,740 | – | 251 | 4.30 | – | 0.73 |
| `df.unpivot(on=["price", "qty"], index="id")` | 3,217 | 1,285 | 51 | 1.35 | 0.51 | 0.45 |
| `df.select("price").unstack(step=df.height // 10)` | 1,872 | – | 188 | 0.69 | – | 0.16 |
| `df.select("price", "qty").head(1000).transpose()` | 1,874 | – | 9 | 0.63 | – | 0.02 |
| `df.select("category").to_dummies()` | 5,718 | – | 266 | 3.02 | – | 2.46 |
| `nested.select("id", "numbers").explode("numbers")` | 3,142 | 584 | 145 | 1.92 | 0.41 | 0.50 |
| `nested.select("id", "point").unnest("point")` | 2,419 | 435 | 149 | 1.16 | 0.29 | 0.48 ▲ |
| `df.select("ts", "price").unique("ts", keep="first", maintain_order=True).upsample("ts", every="1s")` | 3,919 | – | 224 | 3.98 | – | 1.79 |
| `df.partition_by("category")` | 4,687 | – | 431 | 2.95 | – | 3.03 |
| `df.sql("SELECT category, MAX(price) FROM self GROUP BY category ORDER BY category")` | 1,881 | 112 | 40 | 0.75 | 0.20 | 0.16 |

</details>

<details>
<summary><b>Joins, and putting tables together</b> (23)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `df.join(dim, on="key_high")` | 3,568 | 2,024 | 225 | 2.62 | 1.50 | 1.27 |
| `df.join(dim, on="key_high", how="left")` | 2,873 | 2,410 | 223 | 2.10 | 1.73 | 1.29 |
| `df.join(dim, on="key_high", how="right")` | 4,096 | 2,059 | 672 | 3.28 | 1.61 | 3.18 ▲ |
| `df.join(dim, on="key_high", how="full")` | 4,227 | 2,617 | 803 | 4.28 | 1.91 | 2.12 |
| `df.join(dim, on="key_high", how="semi")` | 3,342 | 1,776 | 187 | 1.80 | 1.26 | 1.02 |
| `df.join(dim, on="key_high", how="anti")` | 2,345 | 1,109 | 170 | 1.23 | 0.95 | 0.81 |
| `df.head(10_000).join(dim.head(1_000), how="cross")` | 2,898 | 720 | 97 | 1.02 | 0.26 | 0.19 |
| `df.join(df.group_by("user").len(), on="user")` | 4,481 | 2,491 | 507 | 4.84 | 3.45 | 2.69 |
| `df.join_asof(df.gather_every(10).select("ts", last="price"), on="ts")` | 2,244 | 2,054 | 215 | 1.65 | 1.28 | 1.29 |
| `df.join_asof(df.gather_every(10).select("ts", "key_low", last="price"), on="ts", by="key_low")` | 2,333 | 2,238 | 241 | 1.88 | 2.00 | 1.75 |
| `df.join_where(pl.DataFrame({"low": [0, 90], "high": [10, 100]}), pl.col("qty") >= pl.col("low"), pl.col("qty") < pl.col("high"))` | 3,663 | 4,656 | 157 | 5.55 | 2.16 | 0.69 |
| `df.update(dim.select("key_high", price="weight"), on="key_high")` | 3,931 | 2,059 | 202 | 1.98 | 2.25 | 1.06 |
| `df.merge_sorted(df.gather_every(3), key="id")` | 4,666 | 3,923 | 828 | 3.42 | 2.34 | 2.82 ▲ |
| `df.vstack(df)` | 1,885 | – | 112 | 1.38 | – | 1.30 |
| `df.head(df.height // 2).extend(df.tail(df.height // 2))` | 2,629 | – | 139 | 1.22 | – | 0.70 |
| `pl.concat([df, df])` | 1,890 | 3,669 | 114 | 1.34 | 1.90 | 1.27 |
| `pl.concat([df, dim], how="diagonal")` | 1,969 | 1,969 | 151 | 1.19 | 1.16 | 0.85 |
| `pl.concat([df, dim], how="diagonal_relaxed")` | 1,966 | 1,969 | 148 | 1.20 | 1.17 | 0.82 |
| `pl.concat([df, df.select(double=pl.col("qty") * 2)], how="horizontal")` | 1,966 | 1,964 | 177 | 1.01 | 1.03 | 0.92 |
| `pl.concat([df.select("key_high", "price").unique("key_high", keep="first"), dim], how="align")` | 2,860 | 1,044 | 366 | 2.42 | 1.16 | 1.03 |
| `pl.union([df, df])` | 1,888 | 3,668 | 111 | 1.38 | 2.00 | 1.32 |
| `pl.merge_sorted([df, df.gather_every(3)], key="id")` | 4,668 | 3,990 | 907 | 3.51 | 2.37 | 3.02 ▲ |
| `pl.align_frames(df.select("id", "price"), df.gather_every(3).select("id", "qty"), on="id")` | 4,083 | 2,064 | 420 | 3.42 | 2.24 | 1.41 |

</details>

<details>
<summary><b>Groups: methods of <code>group_by</code></b> (24)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `df.group_by("key_low").agg(pl.col("price").mean(), pl.col("qty").sum(), pl.len())` | 3,355 | 55 | 36 | 0.77 | 0.18 | 0.20 |
| `df.group_by("category").agg(pl.col("price").mean(), pl.col("qty").sum(), pl.len())` | 1,884 | 143 | 58 | 0.77 | 0.21 | 0.24 |
| `df.group_by("key_low", "category").agg(pl.col("price").mean(), pl.len())` | 4,444 | 367 | 194 | 1.58 | 0.46 | 0.48 |
| `df.group_by("user").agg(pl.col("price").mean(), pl.len())` | 4,489 | 1,613 | 225 | 2.66 | 1.47 | 1.06 |
| `df.group_by("key_low").all()` | 4,771 | 4,182 | 802 | 3.08 | 3.19 | 2.71 |
| `df.group_by("key_low").first()` | 3,362 | 114 | 78 | 0.81 | 0.59 | 0.58 |
| `df.group_by("key_low").last()` | 3,364 | 153 | 80 | 0.91 | 0.67 | 0.66 |
| `df.group_by("key_low").head(2)` | 3,368 | 3,365 | 53 | 0.91 | 0.91 | 0.50 |
| `df.group_by("key_low").tail(2)` | 3,361 | 3,373 | 57 | 0.87 | 0.92 | 0.49 |
| `df.group_by("key_low").len()` | 3,360 | 33 | 23 | 0.63 | 0.09 | 0.09 |
| `df.select("key_low", "price", "qty").group_by("key_low").sum()` | 1,991 | 57 | 35 | 0.68 | 0.17 | 0.17 |
| `df.select("key_low", "price", "qty").group_by("key_low").mean()` | 1,873 | 60 | 37 | 0.68 | 0.17 | 0.18 |
| `df.select("key_low", "price", "qty").group_by("key_low").median()` | 2,304 | 835 | 126 | 0.93 | 0.42 | 0.32 |
| `df.select("key_low", "price", "qty").group_by("key_low").quantile(0.9)` | 2,305 | 835 | 126 | 0.90 | 0.42 | 0.33 |
| `df.group_by("key_low").min()` | 1,894 | 113 | 81 | 0.81 | 0.63 | 0.61 |
| `df.group_by("key_low").max()` | 3,358 | 167 | 82 | 0.81 | 0.62 | 0.62 |
| `df.group_by("key_low").n_unique()` | 3,360 | 4,533 | 585 | 2.07 | 4.17 | 1.83 |
| `df.group_by("key_high").having(pl.len() > 6).agg(pl.col("price").sum())` | 3,842 | 676 | 139 | 1.56 | 0.55 | 0.50 |
| `df.group_by("key_low").map_groups(lambda group: group.head(1))` | 3,647 | 3,786 | 438 | 4.77 | 1.66 | 1.10 |
| `[(key, group["qty"].sum()) for (key,), group in df.group_by("category", maintain_order=True)]` | 3,873 | – | 145 | 1.64 | – | 0.38 |
| `df.group_by("key_low", maintain_order=True).agg(pl.col("price").max())` | 3,362 | 54 | 38 | 0.97 | 0.17 | 0.18 |
| `df.group_by_dynamic("ts", every="1h").agg(pl.col("price").max())` | 3,237 | 59 | 35 | 0.97 | 0.31 | 0.21 |
| `df.group_by_dynamic("ts", every="1d", group_by="category").agg(pl.col("price").max())` | 6,310 | 2,976 | 344 | 7.07 | 6.48 | 0.72 |
| `df.rolling("ts", period="1m").agg(pl.col("price").max())` | 3,554 | 360 | 158 | 1.95 | 0.83 | 0.81 |

</details>

<details>
<summary><b>Statistics of 500 groups, <code>df.group_by("key_low").agg(…)</code></b> (46)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").sum()` | 1,872 | 55 | 33 | 0.68 | 0.17 | 0.17 |
| `pl.col("price").mean()` | 1,874 | 50 | 34 | 0.70 | 0.16 | 0.17 |
| `pl.col("price").median()` | 3,359 | 680 | 96 | 1.04 | 0.42 | 0.29 |
| `pl.col("price").min()` | 3,363 | 49 | 35 | 0.74 | 0.16 | 0.17 |
| `pl.col("price").max()` | 1,869 | 50 | 35 | 0.69 | 0.16 | 0.15 |
| `pl.col("price").std()` | 3,356 | 50 | 34 | 1.08 | 0.16 | 0.17 |
| `pl.col("price").var()` | 3,354 | 52 | 34 | 1.06 | 0.15 | 0.15 |
| `pl.col("price").quantile(0.9)` | 3,359 | 679 | 95 | 1.08 | 0.41 | 0.29 |
| `pl.col("price").skew()` | 3,356 | 49 | 34 | 1.16 | 0.16 | 0.17 |
| `pl.col("price").kurtosis()` | 3,349 | 52 | 33 | 1.24 | 0.17 | 0.18 |
| `pl.col("price").product()` | 3,486 | 825 | 94 | 1.40 | 0.66 | 0.31 |
| `pl.col("price").count()` | 3,354 | 46 | 35 | 0.99 | 0.15 | 0.16 |
| `pl.col("price").null_count()` | 3,360 | 50 | 35 | 0.96 | 0.15 | 0.16 |
| `pl.col("price").has_nulls()` | 3,364 | 50 | 36 | 0.92 | 0.15 | 0.16 |
| `pl.col("price").n_unique()` | 3,364 | 412 | 143 | 1.17 | 0.40 | 0.44 |
| `pl.col("price").approx_n_unique()` | 3,505 | 54 | 97 ▲ | 1.18 | 0.16 | 0.28 ▲ |
| `pl.col("price").first()` | 3,355 | 48 | 32 | 0.66 | 0.15 | 0.16 |
| `pl.col("price").last()` | 3,357 | 52 | 32 | 0.90 | 0.18 | 0.17 |
| `pl.col("price").arg_min()` | 3,354 | 680 | 96 | 1.15 | 0.45 | 0.31 |
| `pl.col("price").arg_max()` | 3,352 | 676 | 93 | 1.22 | 0.41 | 0.33 |
| `pl.col("price").min_by("id")` | 3,347 | 136 | 47 | 1.18 | 0.25 | 0.26 |
| `pl.col("price").max_by("id")` | 3,351 | 152 | 49 | 1.09 | 0.26 | 0.27 |
| `pl.col("price").sort_by("ts").last()` | 3,352 | 67 | 44 | 1.03 | 0.26 | 0.27 |
| `pl.col("price").top_k(3)` | 3,497 | 830 | 95 | 1.35 | 0.67 | 0.33 |
| `pl.col("price").bottom_k(3)` | 3,485 | 828 | 96 | 1.43 | 0.64 | 0.31 |
| `pl.col("price").head(3)` | 3,339 | 676 | 30 | 1.11 | 0.36 | 0.16 |
| `pl.col("price").tail(3)` | 3,338 | 676 | 32 | 1.21 | 0.34 | 0.15 |
| `pl.col("price").implode()` | 3,630 | 947 | 178 | 1.45 | 0.76 | 0.47 |
| `pl.col("price").sort()` | 3,685 | 840 | 167 | 1.84 | 1.18 | 0.64 |
| `pl.col("price").cum_sum()` | 3,891 | 1,206 | 195 | 1.54 | 0.90 | 0.55 |
| `pl.col("price").rank()` | 3,877 | 1,008 | 179 | 2.17 | 1.54 | 0.80 |
| `pl.col("price").filter(pl.col("qty") > 50).sum()` | 3,384 | 127 | 68 | 1.21 | 0.20 | 0.21 |
| `(pl.col("price") * pl.col("qty")).sum()` | 3,660 | 60 | 36 | 0.78 | 0.18 | 0.18 |
| `(pl.col("qty") > 98).any()` | 3,361 | 46 | 27 | 0.99 | 0.10 | 0.11 |
| `(pl.col("qty") > 1).all()` | 3,351 | 45 | 27 | 1.10 | 0.10 | 0.10 |
| `pl.col("qty").mode().min()` | 3,412 | 533 | 71 | 1.29 | 0.44 | 0.24 |
| `pl.col("qty").entropy()` | 3,419 | 56 | 36 | 1.19 | 0.12 | 0.15 |
| `pl.col("qty").bitwise_and()` | 3,356 | 47 | 28 | 1.02 | 0.10 | 0.11 |
| `pl.col("qty").bitwise_or()` | 3,357 | 48 | 28 | 1.04 | 0.11 | 0.12 |
| `pl.col("qty").bitwise_xor()` | 3,359 | 46 | 27 | 0.99 | 0.10 | 0.11 |
| `pl.corr("price", "qty")` | 3,774 | 74 | 133 ▲ | 1.68 | 0.21 | 0.39 ▲ |
| `pl.cov("price", "qty")` | 3,773 | 67 | 132 ▲ | 1.67 | 0.20 | 0.36 ▲ |
| `pl.col("category").n_unique()` | 3,361 | 561 | 193 | 1.13 | 0.32 | 0.38 |
| `pl.col("category").max()` | 1,874 | 52 | 37 | 0.71 | 0.12 | 0.12 |
| `pl.col("category").first()` | 1,875 | 53 | 33 | 0.70 | 0.11 | 0.11 |
| `pl.len()` | 1,872 | 30 | 22 | 0.67 | 0.08 | 0.09 |

</details>

<details>
<summary><b>Statistics of 5 million groups, <code>df.group_by("key_high").agg(…)</code></b> (46)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").sum()` | 3,825 | 621 | 153 | 1.75 | 0.55 | 0.58 |
| `pl.col("price").mean()` | 3,788 | 665 | 153 | 1.70 | 0.64 | 0.60 |
| `pl.col("price").median()` | 3,773 | 1,196 | 146 | 1.82 | 1.36 | 0.71 |
| `pl.col("price").min()` | 3,773 | 630 | 147 | 1.77 | 0.56 | 0.58 |
| `pl.col("price").max()` | 3,810 | 628 | 143 | 1.70 | 0.58 | 0.57 |
| `pl.col("price").std()` | 3,767 | 696 | 154 | 1.77 | 0.63 | 0.62 |
| `pl.col("price").var()` | 3,821 | 703 | 155 | 1.78 | 0.63 | 0.61 |
| `pl.col("price").quantile(0.9)` | 3,771 | 1,230 | 144 | 1.94 | 1.38 | 0.65 |
| `pl.col("price").skew()` | 3,837 | 727 | 156 | 1.96 | 0.65 | 0.65 |
| `pl.col("price").kurtosis()` | 3,794 | 769 | 157 | 1.75 | 0.64 | 0.62 |
| `pl.col("price").product()` | 5,434 | 2,734 | 161 | 4.66 | 4.09 | 1.81 |
| `pl.col("price").count()` | 3,824 | 628 | 145 | 1.76 | 0.58 | 0.57 |
| `pl.col("price").null_count()` | 3,824 | 629 | 151 | 1.71 | 0.52 | 0.54 |
| `pl.col("price").has_nulls()` | 3,830 | 575 | 142 | 1.67 | 0.46 | 0.56 ▲ |
| `pl.col("price").n_unique()` | 3,837 | 1,032 | 153 | 1.89 | 0.92 | 0.63 |
| `pl.col("price").approx_n_unique()` | 5,414 | 1,790 | 147 | 58.66 | 0.91 | 2.12 ▲ |
| `pl.col("price").first()` | 3,817 | 1,015 | 150 | 1.65 | 0.61 | 0.55 |
| `pl.col("price").last()` | 3,817 | 1,016 | 150 | 1.63 | 0.64 | 0.57 |
| `pl.col("price").arg_min()` | 3,835 | 1,200 | 149 | 1.61 | 1.11 | 0.58 |
| `pl.col("price").arg_max()` | 3,831 | 1,204 | 155 | 1.68 | 1.10 | 0.59 |
| `pl.col("price").min_by("id")` | 3,837 | 890 | 197 | 1.76 | 0.71 | 0.76 |
| `pl.col("price").max_by("id")` | 3,817 | 897 | 201 | 1.94 | 0.81 | 0.80 |
| `pl.col("price").sort_by("ts").last()` | 3,772 | 894 | 253 | 1.88 | 0.86 | 0.78 |
| `pl.col("price").top_k(3)` | 3,905 | 1,204 | 252 | 9.46 | 9.10 | 3.05 |
| `pl.col("price").bottom_k(3)` | 3,877 | 1,190 | 238 | 8.86 | 8.40 | 2.71 |
| `pl.col("price").head(3)` | 3,848 | 1,244 | 231 | 2.26 | 1.73 | 0.76 |
| `pl.col("price").tail(3)` | 3,822 | 1,258 | 227 | 2.25 | 1.67 | 0.77 |
| `pl.col("price").implode()` | 3,835 | 1,193 | 226 | 2.15 | 1.62 | 0.74 |
| `pl.col("price").sort()` | 3,877 | 1,182 | 232 | 3.17 | 2.87 | 1.45 |
| `pl.col("price").cum_sum()` | 5,792 | 3,084 | 260 | 4.75 | 4.19 | 1.59 |
| `pl.col("price").rank()` | 5,738 | 3,025 | 229 | 6.00 | 5.39 | 3.02 |
| `pl.col("price").filter(pl.col("qty") > 50).sum()` | 3,858 | 667 | 190 | 1.71 | 0.61 | 0.70 |
| `(pl.col("price") * pl.col("qty")).sum()` | 4,107 | 634 | 196 | 1.73 | 0.56 | 0.60 |
| `(pl.col("qty") > 98).any()` | 3,851 | 435 | 121 | 1.60 | 0.39 | 0.41 |
| `(pl.col("qty") > 1).all()` | 3,807 | 437 | 124 | 1.74 | 0.38 | 0.44 |
| `pl.col("qty").mode().min()` | 5,452 | 2,673 | 124 | 5.46 | 5.00 | 2.04 |
| `pl.col("qty").entropy()` | 5,363 | 591 | 143 | 4.55 | 0.51 | 1.89 ▲ |
| `pl.col("qty").bitwise_and()` | 3,818 | 530 | 142 | 2.17 | 0.44 | 0.69 ▲ |
| `pl.col("qty").bitwise_or()` | 3,827 | 528 | 140 | 1.95 | 0.44 | 0.69 ▲ |
| `pl.col("qty").bitwise_xor()` | 3,825 | 531 | 140 | 2.13 | 0.44 | 0.70 ▲ |
| `pl.corr("price", "qty")` | 3,997 | 905 | 211 | 6.61 | 0.75 | 1.84 ▲ |
| `pl.cov("price", "qty")` | 3,995 | 822 | 203 | 6.53 | 0.73 | 1.81 ▲ |
| `pl.col("category").n_unique()` | 3,808 | 2,000 | 163 | 2.09 | 1.43 | 0.71 |
| `pl.col("category").max()` | 3,800 | 997 | 156 | 1.97 | 1.01 | 0.70 |
| `pl.col("category").first()` | 3,828 | 1,564 | 161 | 1.90 | 1.34 | 0.58 |
| `pl.len()` | 3,812 | 477 | 124 | 1.77 | 0.45 | 0.34 |

</details>

<details>
<summary><b>Window functions, <code>df.select(…)</code></b> (17)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").sum().over("key_low")` | 2,152 | 486 | 86 | 1.02 | 0.27 | 0.29 |
| `pl.col("price").mean().over("key_low")` | 2,150 | 489 | 87 | 1.01 | 0.28 | 0.29 |
| `pl.col("price").median().over("key_low")` | 2,151 | 607 | 160 | 0.99 | 0.50 | 0.54 |
| `pl.col("price").max().over("key_low")` | 2,152 | 490 | 88 | 0.93 | 0.26 | 0.29 |
| `pl.col("price").max().over("key_high")` | 2,651 | 761 | 455 | 1.56 | 0.57 | 0.78 ▲ |
| `pl.col("price").max().over("user")` | 3,089 | 1,547 | 506 | 2.02 | 1.33 | 1.57 ▲ |
| `pl.col("price").max().over("key_low", "category")` | 3,194 | 1,128 | 321 | 1.29 | 0.59 | 0.70 |
| `pl.col("price").first().over("key_low", order_by="id")` | 2,234 | 1,264 | 215 | 1.10 | 0.70 | 0.81 |
| `pl.col("price").rank().over("key_low")` | 2,601 | 1,002 | 199 | 2.03 | 1.16 | 1.28 |
| `pl.col("price").cum_sum().over("key_low")` | 2,643 | 1,058 | 238 | 1.50 | 0.57 | 0.76 ▲ |
| `pl.col("price").shift(1).over("key_low")` | 2,579 | 1,063 | 172 | 1.50 | 0.54 | 0.66 ▲ |
| `pl.col("price").diff().over("key_high")` | 2,691 | 1,008 | 279 | 12.95 | 3.32 | 4.72 ▲ |
| `pl.col("price").rolling_mean(10).over("key_low")` | 2,636 | 1,050 | 252 | 1.68 | 0.66 | 0.88 ▲ |
| `pl.col("price").n_unique().over("key_low")` | 2,150 | 425 | 150 | 1.39 | 0.52 | 0.51 |
| `pl.col("price").fill_null(strategy="forward").over("key_low")` | 2,571 | 1,019 | 162 | 1.44 | 0.52 | 0.56 |
| `pl.col("price") / pl.col("price").sum().over("key_low")` | 2,268 | 489 | 224 | 1.02 | 0.29 | 0.29 |
| `pl.len().over("key_low")` | 2,075 | 289 | 65 | 0.81 | 0.19 | 0.17 |

</details>

<details>
<summary><b>Expressions: arithmetic, <code>df.select(…)</code></b> (47)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price") + pl.col("qty")` | 2,029 | 186 | 33 | 0.68 | 0.17 | 0.15 |
| `pl.col("price") - pl.col("qty")` | 2,029 | 187 | 34 | 0.68 | 0.19 | 0.17 |
| `pl.col("price") * pl.col("qty")` | 2,032 | 187 | 34 | 0.70 | 0.17 | 0.16 |
| `pl.col("price") / pl.col("qty")` | 2,032 | 188 | 34 | 0.64 | 0.16 | 0.16 |
| `pl.col("price") // pl.col("qty")` | 2,034 | 189 | 34 | 0.66 | 0.15 | 0.16 |
| `pl.col("price").truncdiv(pl.col("qty"))` | 2,034 | 189 | 35 | 0.67 | 0.15 | 0.16 |
| `pl.col("id") % pl.col("qty")` | 2,038 | 186 | 36 | 0.65 | 0.18 | 0.18 |
| `pl.col("price") ** 2` | 2,031 | 184 | 34 | 0.68 | 0.15 | 0.16 |
| `-pl.col("price")` | 2,023 | 184 | 28 | 0.67 | 0.16 | 0.15 |
| `pl.col("price").abs()` | 2,026 | 183 | 33 | 0.67 | 0.16 | 0.16 |
| `pl.col("price").sign()` | 2,028 | 185 | 31 | 0.72 | 0.17 | 0.16 |
| `pl.col("price").sqrt()` | 2,026 | 185 | 29 | 0.72 | 0.18 | 0.17 |
| `pl.col("price").cbrt()` | 2,025 | 185 | 28 | 0.78 | 0.25 | 0.23 |
| `pl.col("qty").exp()` | 2,023 | 180 | 26 | 0.73 | 0.13 | 0.13 |
| `pl.col("price").log()` | 2,027 | 185 | 29 | 0.75 | 0.17 | 0.19 |
| `pl.col("price").log10()` | 2,027 | 185 | 29 | 0.70 | 0.18 | 0.19 |
| `pl.col("price").log1p()` | 2,023 | 186 | 29 | 0.76 | 0.21 | 0.22 |
| `pl.col("qty").x_log_y(pl.col("price"))` | 2,031 | 214 | 41 | 0.71 | 0.20 | 0.18 |
| `pl.col("price").round(1)` | 2,025 | 182 | 30 | 0.76 | 0.15 | 0.17 |
| `pl.col("price").round_sig_figs(2)` | 2,020 | 187 | 28 | 0.88 | 0.30 | 0.29 |
| `pl.col("price").floor()` | 2,023 | 184 | 32 | 0.71 | 0.18 | 0.17 |
| `pl.col("price").ceil()` | 2,029 | 185 | 31 | 0.67 | 0.17 | 0.16 |
| `pl.col("price").truncate(1)` | 2,030 | 183 | 29 | 0.65 | 0.16 | 0.16 |
| `pl.col("price").clip(1, 50)` | 2,032 | 185 | 28 | 0.70 | 0.18 | 0.18 |
| `pl.col("price").sin()` | 2,024 | 185 | 28 | 0.79 | 0.27 | 0.27 |
| `pl.col("price").cos()` | 2,025 | 185 | 28 | 0.78 | 0.27 | 0.26 |
| `pl.col("price").tan()` | 2,022 | 187 | 28 | 0.80 | 0.31 | 0.30 |
| `pl.col("price").cot()` | 2,019 | 186 | 27 | 0.84 | 0.31 | 0.32 |
| `(pl.col("qty") / 100).arcsin()` | 2,040 | 192 | 28 | 0.78 | 0.18 | 0.19 |
| `(pl.col("qty") / 100).arccos()` | 2,039 | 190 | 29 | 0.76 | 0.19 | 0.19 |
| `pl.col("price").arctan()` | 2,027 | 183 | 30 | 0.71 | 0.20 | 0.21 |
| `(pl.col("qty") / 100).sinh()` | 2,040 | 191 | 29 | 0.76 | 0.18 | 0.18 |
| `(pl.col("qty") / 100).cosh()` | 2,037 | 190 | 29 | 0.73 | 0.16 | 0.16 |
| `pl.col("price").tanh()` | 2,026 | 183 | 29 | 0.76 | 0.23 | 0.22 |
| `pl.col("price").arcsinh()` | 2,030 | 184 | 29 | 0.75 | 0.19 | 0.19 |
| `pl.col("qty").arccosh()` | 2,034 | 182 | 29 | 0.71 | 0.15 | 0.14 |
| `(pl.col("qty") / 100).arctanh()` | 2,038 | 189 | 28 | 0.74 | 0.19 | 0.19 |
| `pl.col("price").degrees()` | 2,025 | 183 | 33 | 0.66 | 0.16 | 0.15 |
| `pl.col("price").radians()` | 2,031 | 184 | 33 | 0.66 | 0.16 | 0.15 |
| `(pl.col("qty") / 100).erf()` | 2,040 | 189 | 30 | 0.71 | 0.14 | 0.13 |
| `(pl.col("qty") / 100).erfc()` | 2,043 | 190 | 30 | 0.72 | 0.14 | 0.15 |
| `pl.col("id").bitwise_count_ones()` | 1,949 | 113 | 27 | 0.66 | 0.15 | 0.14 |
| `pl.col("id").bitwise_count_zeros()` | 1,950 | 115 | 25 | 0.64 | 0.13 | 0.13 |
| `pl.col("id").bitwise_leading_ones()` | 1,950 | 113 | 25 | 0.67 | 0.15 | 0.14 |
| `pl.col("id").bitwise_leading_zeros()` | 1,946 | 114 | 24 | 0.64 | 0.14 | 0.14 |
| `pl.col("id").bitwise_trailing_ones()` | 1,952 | 115 | 24 | 0.63 | 0.15 | 0.14 |
| `pl.col("id").bitwise_trailing_zeros()` | 1,949 | 114 | 23 | 0.63 | 0.14 | 0.13 |

</details>

<details>
<summary><b>Expressions: comparisons and conditions, <code>df.select(…)</code></b> (27)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("qty") == 50` | 1,875 | 26 | 14 | 0.59 | 0.05 | 0.06 |
| `pl.col("qty") != 50` | 1,872 | 27 | 14 | 0.60 | 0.05 | 0.06 |
| `pl.col("price") < 50` | 1,873 | 35 | 22 | 0.62 | 0.13 | 0.14 |
| `pl.col("price") <= 50` | 1,874 | 34 | 23 | 0.70 | 0.13 | 0.14 |
| `pl.col("price") > 50` | 1,874 | 35 | 20 | 0.71 | 0.13 | 0.14 |
| `pl.col("price") >= 50` | 1,872 | 35 | 22 | 0.66 | 0.12 | 0.14 |
| `pl.col("price").eq_missing(pl.col("qty"))` | 1,879 | 37 | 24 | 0.68 | 0.14 | 0.18 |
| `pl.col("price").ne_missing(pl.col("qty"))` | 1,875 | 36 | 22 | 0.73 | 0.15 | 0.13 |
| `(pl.col("price") > 50) & (pl.col("qty") > 50)` | 1,878 | 40 | 21 | 0.68 | 0.14 | 0.17 |
| `(pl.col("price") > 50) \| (pl.col("qty") > 50)` | 1,876 | 39 | 23 | 0.69 | 0.15 | 0.16 |
| `(pl.col("price") > 50) ^ (pl.col("qty") > 50)` | 1,877 | 39 | 22 | 0.70 | 0.12 | 0.17 |
| `~(pl.col("price") > 50)` | 1,875 | 34 | 21 | 0.76 | 0.13 | 0.16 |
| `pl.col("price").is_between(10, 50)` | 1,880 | 35 | 22 | 0.72 | 0.11 | 0.17 |
| `pl.col("price").is_close(pl.col("qty"), abs_tol=0.5)` | 1,877 | 45 | 24 | 0.77 | 0.17 | 0.22 |
| `pl.col("key_low").is_in([1, 2, 3])` | 1,877 | 26 | 15 | 0.72 | 0.06 | 0.06 |
| `pl.col("category").is_in(["category_1", "category_2"])` | 1,875 | 29 | 16 | 0.75 | 0.08 | 0.08 |
| `pl.col("price").is_null()` | 1,876 | 31 | 21 | 0.72 | 0.13 | 0.13 |
| `pl.col("price").is_not_null()` | 1,871 | 31 | 19 | 0.79 | 0.14 | 0.15 |
| `pl.col("price").is_nan()` | 1,867 | 33 | 20 | 0.76 | 0.12 | 0.17 |
| `pl.col("price").is_not_nan()` | 1,873 | 34 | 21 | 0.75 | 0.13 | 0.17 |
| `pl.col("price").is_finite()` | 1,872 | 33 | 19 | 0.78 | 0.13 | 0.17 |
| `pl.col("price").is_infinite()` | 1,875 | 35 | 21 | 0.75 | 0.14 | 0.16 |
| `pl.col("user").is_duplicated()` | 2,104 | 1,021 | 187 | 4.62 | 4.37 | 0.92 |
| `pl.col("user").is_unique()` | 2,106 | 1,022 | 189 | 4.23 | 3.85 | 0.85 |
| `pl.col("user").is_first_distinct()` | 2,015 | 648 | 190 | 3.60 | 3.41 | 0.92 |
| `pl.col("user").is_last_distinct()` | 2,318 | 1,232 | 187 | 3.52 | 3.23 | 0.85 |
| `pl.when(pl.col("price") > 50).then("price").otherwise("qty")` | 2,042 | 192 | 38 | 0.70 | 0.18 | 0.18 |

</details>

<details>
<summary><b>Expressions: statistics of a column, <code>df.select(…)</code></b> (48)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").sum()` | 1,867 | 27 | 19 | 0.60 | 0.10 | 0.11 |
| `pl.col("price").mean()` | 1,870 | 27 | 18 | 0.64 | 0.10 | 0.12 |
| `pl.col("price").median()` | 1,886 | 195 | 55 | 0.62 | 0.14 | 0.13 |
| `pl.col("price").min()` | 1,873 | 29 | 20 | 0.63 | 0.11 | 0.11 |
| `pl.col("user").min()` | 1,872 | 63 | 42 | 0.62 | 0.18 | 0.19 |
| `pl.col("price").max()` | 1,871 | 29 | 21 | 0.58 | 0.11 | 0.10 |
| `pl.col("user").max()` | 1,868 | 66 | 47 | 0.62 | 0.20 | 0.19 |
| `pl.col("price").std()` | 1,871 | 32 | 19 | 0.63 | 0.11 | 0.11 |
| `pl.col("price").var()` | 1,867 | 30 | 19 | 0.63 | 0.12 | 0.12 |
| `pl.col("price").quantile(0.9)` | 1,891 | 191 | 53 | 0.60 | 0.14 | 0.13 |
| `pl.col("price").approx_quantile(0.9)` | 2,162 | 53 | 24 | 0.93 | 0.29 | 0.29 |
| `pl.col("price").skew()` | 1,867 | 34 | 20 | 0.77 | 0.13 | 0.15 |
| `pl.col("price").kurtosis()` | 1,872 | 33 | 19 | 0.73 | 0.13 | 0.13 |
| `pl.col("price").product()` | 1,870 | 175 | 31 | 0.64 | 0.15 | 0.16 |
| `pl.col("qty").entropy()` | 2,176 | 36 | 26 | 0.82 | 0.08 | 0.09 |
| `pl.col("price").count()` | 1,874 | 27 | 20 | 0.59 | 0.10 | 0.10 |
| `pl.col("price").len()` | 1,867 | 6 | 5 | 0.59 | 0.01 | 0.01 |
| `pl.col("price").null_count()` | 1,868 | 31 | 20 | 0.58 | 0.10 | 0.10 |
| `pl.col("price").has_nulls()` | 1,869 | 28 | 18 | 0.57 | 0.09 | 0.10 |
| `pl.col("price").is_empty()` | 1,870 | 27 | 20 | 0.58 | 0.11 | 0.10 |
| `pl.col("ts").is_sorted()` | 1,867 | 38 | 23 | 0.61 | 0.13 | 0.13 |
| `pl.col("price").n_unique()` | 2,020 | 55 | 41 | 0.90 | 0.18 | 0.19 |
| `pl.col("key_high").n_unique()` | 2,021 | 431 | 112 | 0.95 | 0.35 | 0.27 |
| `pl.col("user").n_unique()` | 2,015 | 1,337 | 172 | 3.19 | 1.06 | 0.62 |
| `pl.col("user").approx_n_unique()` | 1,866 | 67 | 57 | 0.78 | 0.24 | 0.29 |
| `pl.col("price").nan_min()` | 1,871 | 30 | 21 | 0.60 | 0.11 | 0.11 |
| `pl.col("price").nan_max()` | 1,872 | 29 | 21 | 0.64 | 0.12 | 0.12 |
| `pl.col("id").min_by("price")` | 1,872 | 38 | 26 | 0.58 | 0.16 | 0.15 |
| `pl.col("id").max_by("price")` | 1,868 | 41 | 25 | 0.60 | 0.17 | 0.17 |
| `pl.col("price").arg_min()` | 1,866 | 35 | 23 | 0.60 | 0.12 | 0.11 |
| `pl.col("price").arg_max()` | 1,869 | 34 | 23 | 0.64 | 0.13 | 0.12 |
| `pl.col("price").first()` | 1,870 | 9 | 7 | 0.65 | 0.01 | 0.01 |
| `pl.col("price").last()` | 1,869 | 9 | 6 | 0.64 | 0.01 | 0.02 |
| `pl.col("price").max().item()` | 1,867 | 29 | 21 | 0.65 | 0.10 | 0.11 |
| `pl.col("key_low").mode()` | 1,997 | 32 | 26 | 0.76 | 0.07 | 0.10 |
| `(pl.col("qty") > 98).any()` | 1,871 | 21 | 12 | 0.63 | 0.04 | 0.04 |
| `(pl.col("qty") > 0).all()` | 1,875 | 20 | 12 | 0.65 | 0.04 | 0.04 |
| `pl.col("qty").bitwise_and()` | 1,870 | 18 | 11 | 0.65 | 0.04 | 0.04 |
| `pl.col("qty").bitwise_or()` | 1,871 | 20 | 11 | 0.65 | 0.04 | 0.04 |
| `pl.col("qty").bitwise_xor()` | 1,870 | 20 | 12 | 0.65 | 0.04 | 0.04 |
| `pl.col("price").dot(pl.col("qty"))` | 2,021 | 35 | 25 | 0.79 | 0.11 | 0.10 |
| `pl.col("id").index_of(1000)` | 1,871 | 34 | 23 | 0.65 | 0.12 | 0.12 |
| `pl.col("id").search_sorted(1000)` | 1,874 | 175 | 170 | 0.63 | 0.11 | 0.12 |
| `pl.col("price").hist(bin_count=20)` | 1,869 | 174 | 170 | 0.79 | 0.27 | 0.27 |
| `pl.col("price").implode()` | 2,174 | 470 | 368 | 0.79 | 0.24 | 0.28 |
| `pl.corr("price", "qty")` | 2,021 | 37 | 24 | 0.78 | 0.14 | 0.14 |
| `pl.corr("price", "qty", method="spearman")` | 3,293 | 1,649 | 296 | 4.00 | 3.41 | 1.18 |
| `pl.cov("price", "qty")` | 2,023 | 38 | 23 | 0.75 | 0.13 | 0.12 |

</details>

<details>
<summary><b>Expressions: order and selection, <code>df.select(…)</code></b> (38)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").sort()` | 2,020 | 519 | 59 | 0.95 | 0.32 | 0.23 |
| `pl.col("user").sort()` | 2,460 | 1,405 | 335 | 3.97 | 2.17 | 1.40 |
| `pl.col("price").sort_by("key_high", "id")` | 3,410 | 2,396 | 231 | 3.23 | 2.21 | 0.99 |
| `pl.col("price").arg_sort()` | 2,463 | 829 | 170 | 1.81 | 1.20 | 0.65 |
| `pl.col("price").rank()` | 2,397 | 755 | 191 | 3.38 | 2.74 | 0.86 |
| `pl.col("price").rank("dense")` | 2,396 | 758 | 190 | 3.30 | 2.68 | 0.83 |
| `pl.col("price").top_k(100)` | 2,163 | 35 | 22 | 0.84 | 0.13 | 0.13 |
| `pl.col("price").bottom_k(100)` | 2,162 | 33 | 21 | 0.88 | 0.12 | 0.13 |
| `pl.col("id").top_k_by(["price", "id"], 100)` | 2,980 | 54 | 120 ▲ | 1.68 | 0.21 | 0.37 ▲ |
| `pl.col("id").bottom_k_by(["price", "id"], 100)` | 3,092 | 48 | 117 ▲ | 1.66 | 0.20 | 0.38 ▲ |
| `pl.col("key_high").unique()` | 2,037 | 434 | 118 | 1.08 | 0.38 | 0.40 |
| `pl.col("user").unique()` | 2,093 | 1,342 | 279 | 3.81 | 1.21 | 0.93 |
| `pl.col("user").unique(maintain_order=True)` | 2,028 | 873 | 217 | 3.83 | 3.83 | 0.99 |
| `pl.col("key_high").arg_unique()` | 2,017 | 835 | 136 | 1.26 | 0.57 | 0.33 |
| `pl.col("key_high").unique_counts()` | 2,222 | 1,043 | 137 | 2.72 | 0.66 | 0.37 |
| `pl.col("category").value_counts()` | 2,407 | 34 | 28 | 1.16 | 0.08 | 0.11 |
| `pl.col("key_high").value_counts()` | 2,342 | 472 | 122 | 2.49 | 0.43 | 0.31 |
| `pl.col("price").filter(pl.col("qty") > 50)` | 1,952 | 110 | 92 | 0.66 | 0.13 | 0.18 |
| `(pl.col("price") > 50).arg_true()` | 1,882 | 43 | 34 | 0.69 | 0.12 | 0.12 |
| `pl.col("price").head(1000)` | 1,873 | 10 | 8 | 0.63 | 0.01 | 0.01 |
| `pl.col("price").tail(1000)` | 1,871 | 9 | 7 | 0.62 | 0.01 | 0.01 |
| `pl.col("price").limit(1000)` | 1,875 | 10 | 8 | 0.60 | 0.01 | 0.01 |
| `pl.col("price").slice(1000, 1_000_000)` | 1,873 | 25 | 21 | 0.59 | 0.03 | 0.02 |
| `pl.col("price").get(1000)` | 1,871 | 330 | 19 | 0.60 | 0.18 | 0.02 |
| `pl.col("price").gather(pl.col("key_high"))` | 2,042 | 516 | 201 | 1.90 | 0.35 | 0.43 |
| `pl.col("price").gather_every(3)` | 1,946 | 83 | 31 | 0.72 | 0.12 | 0.13 |
| `pl.col("price").reverse()` | 2,022 | 292 | 89 | 0.79 | 0.30 | 0.32 |
| `pl.col("price").sample(fraction=0.1, seed=1)` | 1,960 | 267 | 152 | 0.79 | 0.31 | 0.21 |
| `pl.col("price").shuffle(seed=1)` | 2,039 | 404 | 193 | 2.30 | 1.78 | 0.61 |
| `pl.col("price").append(pl.col("qty").cast(pl.Float64))` | 2,028 | 470 | 202 | 0.73 | 0.21 | 0.32 ▲ |
| `pl.col("price").extend_constant(0.0, 1000)` | 1,869 | 177 | 73 | 0.62 | 0.14 | 0.21 ▲ |
| `pl.col("qty").repeat_by(3)` | 2,323 | 467 | 117 | 0.85 | 0.27 | 0.37 ▲ |
| `pl.col("id").reshape((-1, 4))` | 2,027 | 330 | 322 | 0.70 | 0.22 | 0.39 ▲ |
| `pl.col("qty").rle()` | 2,083 | 196 | 88 | 0.96 | 0.15 | 0.17 |
| `pl.col("qty").rle_id()` | 1,950 | 118 | 20 | 0.72 | 0.13 | 0.11 |
| `pl.col("price").peak_max()` | 2,038 | 42 | 29 | 0.76 | 0.14 | 0.15 |
| `pl.col("price").peak_min()` | 2,043 | 40 | 28 | 0.74 | 0.13 | 0.16 |
| `pl.col("qty").implode().explode()` | 1,953 | 167 | 106 | 0.65 | 0.09 | 0.13 |

</details>

<details>
<summary><b>Expressions: running and moving values, <code>df.select(…)</code></b> (39)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").cum_sum()` | 2,024 | 190 | 43 | 0.78 | 0.19 | 0.20 |
| `pl.col("price").cum_min()` | 2,024 | 189 | 43 | 0.78 | 0.21 | 0.19 |
| `pl.col("price").cum_max()` | 2,020 | 188 | 44 | 0.80 | 0.21 | 0.19 |
| `pl.col("price").cum_count()` | 1,950 | 117 | 33 | 0.66 | 0.13 | 0.13 |
| `pl.col("price").cum_prod()` | 2,023 | 191 | 42 | 0.81 | 0.19 | 0.18 |
| `pl.col("qty").head(10_000).cumulative_eval(pl.element().max())` | 1,870 | 10 | 8 | 0.59 | 0.02 | 0.01 |
| `pl.col("price").diff()` | 2,185 | 187 | 152 | 0.76 | 0.16 | 0.18 |
| `pl.col("price").pct_change()` | 2,319 | 643 | 208 | 0.85 | 0.36 | 0.27 |
| `pl.col("price").shift(1)` | 1,872 | 177 | 39 | 0.71 | 0.18 | 0.19 |
| `pl.col("price").max().rolling("ts", period="1m")` | 2,464 | 266 | 89 | 1.93 | 0.87 | 0.87 |
| `pl.col("price").rolling_sum(10, min_samples=1)` | 2,167 | 186 | 39 | 0.89 | 0.19 | 0.17 |
| `pl.col("price").rolling_mean(10, min_samples=1)` | 2,175 | 188 | 40 | 0.89 | 0.18 | 0.17 |
| `pl.col("price").rolling_median(10, min_samples=1)` | 2,112 | 188 | 37 | 5.04 | 1.26 | 1.28 |
| `pl.col("price").rolling_min(10, min_samples=1)` | 2,179 | 187 | 40 | 0.81 | 0.17 | 0.15 |
| `pl.col("price").rolling_max(10, min_samples=1)` | 2,177 | 186 | 40 | 0.81 | 0.18 | 0.15 |
| `pl.col("price").rolling_std(10, min_samples=1)` | 2,152 | 188 | 39 | 1.15 | 0.23 | 0.25 |
| `pl.col("price").rolling_var(10, min_samples=1)` | 2,150 | 186 | 38 | 1.09 | 0.26 | 0.24 |
| `pl.col("price").rolling_quantile(0.9, window_size=10, min_samples=1)` | 2,112 | 188 | 37 | 4.62 | 1.15 | 1.15 |
| `pl.col("price").rolling_skew(10, min_samples=1)` | 2,123 | 195 | 38 | 1.65 | 0.37 | 0.38 |
| `pl.col("price").rolling_kurtosis(10, min_samples=1)` | 2,133 | 187 | 37 | 1.34 | 0.29 | 0.29 |
| `pl.col("price").rolling_rank(10, min_samples=1)` | 2,112 | 200 | 37 | 5.36 | 1.35 | 1.33 |
| `pl.col("price").head(1_000_000).rolling_map(lambda s: s.max(), 10)` | 1,875 | 27 | 21 | 4.05 | 28.24 | 3.41 |
| `pl.col("price").rolling_sum_by("ts", "1m")` | 2,275 | 797 | 198 | 1.57 | 1.13 | 0.62 |
| `pl.col("price").rolling_mean_by("ts", "1m")` | 2,273 | 799 | 198 | 1.55 | 1.13 | 0.62 |
| `pl.col("price").rolling_median_by("ts", "1m")` | 2,263 | 781 | 164 | 8.09 | 7.64 | 2.44 |
| `pl.col("price").rolling_min_by("ts", "1m")` | 2,268 | 793 | 162 | 1.78 | 1.39 | 0.67 |
| `pl.col("price").rolling_max_by("ts", "1m")` | 2,271 | 791 | 160 | 1.83 | 1.40 | 0.67 |
| `pl.col("price").rolling_std_by("ts", "1m")` | 2,272 | 794 | 205 | 1.73 | 1.32 | 0.67 |
| `pl.col("price").rolling_var_by("ts", "1m")` | 2,271 | 799 | 202 | 1.71 | 1.30 | 0.65 |
| `pl.col("price").rolling_quantile_by("ts", "1m", quantile=0.9)` | 2,263 | 781 | 162 | 7.51 | 7.11 | 2.18 |
| `pl.col("price").rolling_rank_by("ts", "1m")` | 2,265 | 784 | 166 | 8.39 | 7.92 | 2.38 |
| `pl.col("price").ewm_mean(span=10)` | 2,018 | 230 | 31 | 0.88 | 0.23 | 0.21 |
| `pl.col("price").ewm_std(span=10)` | 2,014 | 213 | 29 | 0.92 | 0.32 | 0.27 |
| `pl.col("price").ewm_var(span=10)` | 2,013 | 215 | 29 | 0.89 | 0.32 | 0.27 |
| `pl.col("price").ewm_sum(span=10)` | 2,024 | 214 | 32 | 0.80 | 0.22 | 0.18 |
| `pl.col("price").ewm_mean_by("ts", half_life="1m")` | 2,002 | 498 | 188 | 1.06 | 0.64 | 0.74 |
| `pl.col("price").ewm_sum_by("ts", half_life="1m")` | 2,005 | 497 | 187 | 1.05 | 0.62 | 0.74 ▲ |
| `pl.rolling_corr("price", "qty", window_size=10)` | 2,440 | 241 | 203 | 1.25 | 0.30 | 0.37 |
| `pl.rolling_cov("price", "qty", window_size=10)` | 2,448 | 206 | 201 | 1.24 | 0.28 | 0.38 ▲ |

</details>

<details>
<summary><b>Expressions: missing values, conversions and own functions, <code>df.select(…)</code></b> (24)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").fill_null(0)` | 2,030 | 185 | 31 | 0.69 | 0.16 | 0.16 |
| `pl.col("price").fill_null(pl.col("price").mean())` | 2,028 | 203 | 29 | 0.76 | 0.17 | 0.25 ▲ |
| `pl.col("price").fill_nan(0)` | 1,871 | 178 | 29 | 0.67 | 0.17 | 0.15 |
| `pl.col("price").forward_fill()` | 2,027 | 184 | 32 | 0.77 | 0.18 | 0.18 |
| `pl.col("price").backward_fill()` | 2,025 | 183 | 49 | 0.75 | 0.18 | 0.17 |
| `pl.col("price").interpolate()` | 2,021 | 183 | 50 | 0.80 | 0.19 | 0.19 |
| `pl.col("price").interpolate_by("ts")` | 2,165 | 651 | 159 | 1.01 | 0.51 | 0.49 |
| `pl.col("price").drop_nulls()` | 2,023 | 179 | 89 | 0.75 | 0.16 | 0.22 |
| `pl.col("price").drop_nans()` | 1,883 | 178 | 87 | 0.71 | 0.15 | 0.23 ▲ |
| `pl.col("price").cast(pl.Float32)` | 1,949 | 117 | 28 | 0.70 | 0.14 | 0.17 |
| `pl.col("id").cast(pl.String)` | 2,118 | 346 | 40 | 1.60 | 0.33 | 0.27 |
| `pl.col("category").cast(pl.Categorical)` | 1,948 | 97 | 41 | 0.99 | 0.21 | 0.25 |
| `pl.col("ts").to_physical()` | 1,869 | 179 | 28 | 0.66 | 0.16 | 0.16 |
| `pl.col("id").reinterpret(signed=False)` | 1,869 | 177 | 31 | 0.70 | 0.14 | 0.15 |
| `pl.col("key_low").replace({1: 1000, 2: 2000})` | 1,964 | 107 | 27 | 0.75 | 0.14 | 0.15 |
| `pl.col("key_low").replace_strict({1: 10, 2: 20}, default=0)` | 2,042 | 193 | 33 | 0.79 | 0.15 | 0.17 |
| `pl.col("price").cut([10, 20, 50])` | 1,889 | 55 | 28 | 0.82 | 0.21 | 0.30 ▲ |
| `pl.col("price").qcut([0.25, 0.5, 0.75])` | 2,055 | 416 | 262 | 1.45 | 0.85 | 0.95 |
| `pl.col("price").bin_intervals([10, 20, 50], labels=False)` | 1,951 | 118 | 31 | 0.70 | 0.18 | 0.23 |
| `pl.col("price").bin_quantiles(4, labels=False)` | 2,106 | 414 | 265 | 0.99 | 0.31 | 0.42 ▲ |
| `pl.col("price").bin_ranks(4, labels=False)` | 2,110 | 414 | 263 | 0.82 | 0.30 | 0.34 |
| `pl.col("user").hash()` | 2,026 | 212 | 47 | 0.76 | 0.29 | 0.24 |
| `pl.col("price").map_batches(lambda s: s * 2, return_dtype=pl.Float64)` | 2,027 | 331 | 34 | 0.71 | 0.23 | 0.15 |
| `pl.col("qty").map_elements(lambda n: n * 2 + 1, return_dtype=pl.Int64)` | 1,982 | 213 | 86 | 2.76 | 2.11 | 1.84 |

</details>

<details>
<summary><b>Text: <code>.str</code>, <code>text.select(…)</code></b> (49)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("words").str.contains("ab.c")` | 2,185 | 119 | 43 | 0.78 | 0.23 | 0.23 |
| `pl.col("words").str.contains("lemon", literal=True)` | 2,182 | 99 | 43 | 0.75 | 0.21 | 0.20 |
| `pl.col("words").str.contains_any(["lemon", "olive"])` | 2,182 | 103 | 45 | 0.73 | 0.23 | 0.22 |
| `pl.col("words").str.starts_with("lemon")` | 2,182 | 70 | 41 | 0.66 | 0.15 | 0.15 |
| `pl.col("words").str.ends_with("lemon")` | 2,180 | 75 | 44 | 0.69 | 0.15 | 0.15 |
| `pl.col("words").str.find("lemon")` | 2,225 | 125 | 45 | 0.75 | 0.22 | 0.22 |
| `pl.col("words").str.find_many(["lemon", "olive"])` | 2,271 | 208 | 58 | 0.81 | 0.29 | 0.28 |
| `pl.col("words").str.count_matches("[aeiou]")` | 2,207 | 147 | 53 | 1.40 | 0.85 | 0.83 |
| `pl.col("words").str.extract("([a-z]+)$")` | 2,335 | 242 | 64 | 0.95 | 0.40 | 0.37 |
| `pl.col("words").str.extract_all("[a-z]+")` | 3,001 | 938 | 162 | 1.69 | 1.15 | 1.10 |
| `pl.col("words").str.extract_groups("([a-z]+) ([a-z]+)")` | 2,482 | 405 | 79 | 1.19 | 0.61 | 0.60 |
| `pl.col("words").str.extract_many(["lemon", "olive"])` | 2,286 | 234 | 67 | 0.85 | 0.29 | 0.27 |
| `pl.col("words").str.replace("lemon", "lime")` | 2,540 | 460 | 83 | 0.95 | 0.38 | 0.35 |
| `pl.col("words").str.replace_all("[aeiou]", "_")` | 2,512 | 454 | 86 | 1.75 | 1.28 | 1.24 |
| `pl.col("words").str.replace_many({"lemon": "lime", "olive": "oil"})` | 2,532 | 458 | 83 | 1.07 | 0.42 | 0.42 |
| `pl.col("words").str.split(" ")` | 3,022 | 995 | 153 | 1.28 | 0.67 | 0.56 |
| `pl.col("words").str.split_exact(" ", 2)` | 2,666 | 547 | 95 | 1.11 | 0.52 | 0.43 |
| `pl.col("words").str.splitn(" ", 2)` | 2,672 | 557 | 99 | 1.06 | 0.46 | 0.37 |
| `pl.col("code").str.join(",")` | 2,874 | 800 | 717 | 1.07 | 0.43 | 0.35 |
| `pl.col("words").str.head(5)` | 2,337 | 432 | 70 | 0.87 | 0.28 | 0.21 |
| `pl.col("words").str.tail(5)` | 2,339 | 431 | 70 | 0.87 | 0.25 | 0.21 |
| `pl.col("words").str.slice(3, 10)` | 2,335 | 433 | 72 | 0.85 | 0.26 | 0.21 |
| `pl.col("words").str.len_bytes()` | 2,222 | 94 | 42 | 0.70 | 0.15 | 0.14 |
| `pl.col("words").str.len_chars()` | 2,222 | 98 | 43 | 0.71 | 0.16 | 0.15 |
| `pl.col("words").str.to_lowercase()` | 2,539 | 452 | 81 | 0.93 | 0.35 | 0.32 |
| `pl.col("words").str.to_uppercase()` | 2,537 | 453 | 86 | 0.93 | 0.37 | 0.31 |
| `pl.col("words").str.to_titlecase()` | 2,532 | 472 | 82 | 1.14 | 0.56 | 0.57 |
| `pl.col("words").str.reverse()` | 2,510 | 472 | 87 | 1.91 | 1.34 | 1.29 |
| `pl.col("words").str.normalize()` | 2,512 | 466 | 87 | 1.69 | 1.16 | 1.12 |
| `pl.col("json").str.escape_regex()` | 2,578 | 475 | 86 | 0.94 | 0.40 | 0.40 |
| `pl.col("code").str.pad_start(20)` | 2,532 | 402 | 74 | 0.86 | 0.26 | 0.26 |
| `pl.col("code").str.pad_end(20)` | 2,535 | 398 | 73 | 0.83 | 0.25 | 0.22 |
| `pl.col("number").str.zfill(10)` | 2,338 | 194 | 44 | 0.83 | 0.26 | 0.25 |
| `pl.col("words").str.strip_chars("aeiou")` | 2,531 | 450 | 83 | 0.87 | 0.31 | 0.29 |
| `pl.col("words").str.strip_chars_start("aeiou")` | 2,534 | 434 | 79 | 0.86 | 0.30 | 0.27 |
| `pl.col("words").str.strip_chars_end("aeiou")` | 2,536 | 426 | 81 | 0.83 | 0.27 | 0.24 |
| `pl.col("words").str.strip_prefix("lemon ")` | 2,538 | 428 | 82 | 0.76 | 0.26 | 0.22 |
| `pl.col("words").str.strip_suffix(" lemon")` | 2,540 | 417 | 81 | 0.81 | 0.26 | 0.23 |
| `pl.col("words").str.encode("base64")` | 2,615 | 498 | 85 | 0.90 | 0.38 | 0.34 |
| `pl.col("hex").str.decode("hex")` | 2,327 | 188 | 104 | 1.13 | 0.18 | 0.39 ▲ |
| `pl.col("number").str.to_integer()` | 2,261 | 121 | 62 | 0.70 | 0.15 | 0.16 |
| `pl.col("amount").str.to_decimal(scale=2)` | 2,340 | 189 | 44 | 0.81 | 0.20 | 0.20 |
| `pl.col("day").str.to_date()` | 2,195 | 65 | 41 | 2.01 | 0.46 | 0.49 |
| `pl.col("stamp").str.to_datetime()` | 2,229 | 156 | 98 | 3.47 | 0.95 | 0.97 |
| `pl.col("clock").str.to_time()` | 2,234 | 125 | 91 | 2.08 | 0.51 | 0.58 |
| `pl.col("day").str.strptime(pl.Date, "%Y-%m-%d")` | 2,224 | 57 | 30 | 0.81 | 0.04 | 0.07 |
| `pl.col("json").str.json_decode(pl.Struct({"a": pl.Int64, "b": pl.String}))` | 2,605 | 539 | 120 | 1.63 | 1.09 | 1.33 ▲ |
| `pl.col("json").str.json_path_match("$.b")` | 2,306 | 224 | 65 | 2.05 | 1.57 | 2.04 ▲ |
| `pl.col("point").str.from_code_point()` | 2,332 | 185 | 99 | 1.06 | 0.13 | 0.35 ▲ |

</details>

<details>
<summary><b>Dates and times: <code>.dt</code>, <code>types.select(…)</code></b> (47)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("ts").dt.millennium()` | 1,729 | 111 | 25 | 0.93 | 0.26 | 0.23 |
| `pl.col("ts").dt.century()` | 1,727 | 107 | 26 | 0.87 | 0.20 | 0.23 |
| `pl.col("ts").dt.year()` | 1,723 | 109 | 25 | 0.88 | 0.22 | 0.21 |
| `pl.col("ts").dt.iso_year()` | 1,728 | 109 | 25 | 0.91 | 0.25 | 0.25 |
| `pl.col("ts").dt.quarter()` | 1,668 | 52 | 22 | 0.85 | 0.19 | 0.20 |
| `pl.col("ts").dt.month()` | 1,665 | 49 | 21 | 0.88 | 0.19 | 0.21 |
| `pl.col("ts").dt.week()` | 1,667 | 55 | 21 | 0.98 | 0.28 | 0.29 |
| `pl.col("ts").dt.weekday()` | 1,667 | 48 | 22 | 0.89 | 0.17 | 0.18 |
| `pl.col("ts").dt.day()` | 1,668 | 52 | 23 | 0.93 | 0.19 | 0.22 |
| `pl.col("ts").dt.ordinal_day()` | 1,688 | 72 | 23 | 0.87 | 0.24 | 0.22 |
| `pl.col("ts").dt.hour()` | 1,666 | 55 | 22 | 0.95 | 0.24 | 0.25 |
| `pl.col("ts").dt.minute()` | 1,669 | 54 | 22 | 0.84 | 0.23 | 0.23 |
| `pl.col("ts").dt.second()` | 1,670 | 53 | 22 | 0.86 | 0.24 | 0.24 |
| `pl.col("ts").dt.millisecond()` | 1,724 | 111 | 24 | 0.94 | 0.23 | 0.26 |
| `pl.col("ts").dt.microsecond()` | 1,723 | 111 | 25 | 0.88 | 0.25 | 0.25 |
| `pl.col("ts").dt.nanosecond()` | 1,726 | 114 | 25 | 0.91 | 0.27 | 0.26 |
| `pl.col("ts").dt.date()` | 1,733 | 112 | 27 | 0.90 | 0.19 | 0.19 |
| `pl.col("ts").dt.time()` | 1,799 | 190 | 30 | 0.91 | 0.22 | 0.21 |
| `pl.col("ts").dt.epoch("s")` | 1,803 | 187 | 32 | 1.05 | 0.25 | 0.22 |
| `pl.col("ts").dt.timestamp("ms")` | 1,801 | 186 | 29 | 0.85 | 0.19 | 0.17 |
| `pl.col("ts").dt.truncate("1h")` | 1,805 | 190 | 30 | 0.88 | 0.19 | 0.20 |
| `pl.col("ts").dt.round("1h")` | 1,798 | 187 | 30 | 0.90 | 0.21 | 0.20 |
| `pl.col("ts").dt.offset_by("1mo")` | 1,801 | 200 | 30 | 1.05 | 0.37 | 0.36 |
| `pl.col("ts").dt.month_start()` | 1,798 | 196 | 30 | 1.06 | 0.33 | 0.35 |
| `pl.col("ts").dt.month_end()` | 1,762 | 199 | 32 | 1.34 | 0.65 | 0.65 |
| `pl.col("ts").dt.days_in_month()` | 1,670 | 54 | 21 | 0.89 | 0.21 | 0.23 |
| `pl.col("ts").dt.is_leap_year()` | 1,648 | 41 | 21 | 0.97 | 0.21 | 0.24 |
| `pl.col("day").dt.is_business_day()` | 1,654 | 28 | 18 | 0.85 | 0.10 | 0.11 |
| `pl.col("day").dt.add_business_days(5, roll="forward")` | 1,771 | 104 | 24 | 0.89 | 0.12 | 0.16 |
| `pl.col("day").dt.combine(pl.col("clock"))` | 1,817 | 193 | 38 | 0.83 | 0.17 | 0.18 |
| `pl.col("ts").dt.replace(day=1)` | 1,762 | 195 | 34 | 1.39 | 0.84 | 0.73 |
| `pl.col("ts").dt.strftime("%Y-%m")` | 1,935 | 355 | 44 | 1.14 | 0.52 | 0.55 |
| `pl.col("ts").dt.to_string("%d.%m.%Y")` | 1,927 | 355 | 45 | 1.26 | 0.64 | 0.69 |
| `pl.col("ts").dt.cast_time_unit("ms")` | 1,806 | 187 | 30 | 0.83 | 0.20 | 0.18 |
| `pl.col("ts").dt.replace_time_zone("UTC")` | 1,652 | 180 | 29 | 0.81 | 0.19 | 0.18 |
| `pl.col("zoned").dt.convert_time_zone("Asia/Taipei")` | 1,648 | 180 | 33 | 0.82 | 0.19 | 0.16 |
| `pl.col("zoned").dt.base_utc_offset()` | 1,792 | 191 | 30 | 0.99 | 0.33 | 0.31 |
| `pl.col("zoned").dt.dst_offset()` | 1,798 | 189 | 30 | 0.93 | 0.31 | 0.30 |
| `pl.col("wait").dt.total_days()` | 1,801 | 185 | 36 | 0.79 | 0.16 | 0.15 |
| `pl.col("wait").dt.total_hours()` | 1,845 | 184 | 34 | 0.76 | 0.17 | 0.14 |
| `pl.col("wait").dt.total_minutes()` | 1,806 | 184 | 35 | 0.81 | 0.16 | 0.16 |
| `pl.col("wait").dt.total_seconds()` | 1,809 | 184 | 37 | 0.81 | 0.17 | 0.16 |
| `pl.col("wait").dt.total_milliseconds()` | 1,806 | 184 | 34 | 0.78 | 0.17 | 0.16 |
| `pl.col("wait").dt.total_microseconds()` | 1,649 | 183 | 31 | 0.74 | 0.16 | 0.14 |
| `pl.col("wait").dt.total_nanoseconds()` | 1,803 | 185 | 33 | 0.77 | 0.16 | 0.15 |
| `pl.date_diff("day", pl.date(2025, 1, 1), "day")` | 1,814 | 183 | 34 | 0.78 | 0.11 | 0.13 |
| `pl.business_day_count(pl.date(2025, 1, 1), "day")` | 1,730 | 96 | 24 | 0.80 | 0.12 | 0.16 |

</details>

<details>
<summary><b>Lists: <code>.list</code>, <code>nested.select(…)</code></b> (44)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("numbers").list.len()` | 2,472 | 106 | 53 | 1.13 | 0.20 | 0.19 |
| `pl.col("numbers").list.sum()` | 2,491 | 141 | 60 | 1.19 | 0.24 | 0.23 |
| `pl.col("numbers").list.mean()` | 2,497 | 148 | 58 | 1.16 | 0.26 | 0.23 |
| `pl.col("numbers").list.median()` | 2,487 | 217 | 63 | 1.53 | 0.81 | 0.67 |
| `pl.col("numbers").list.min()` | 2,505 | 158 | 58 | 1.22 | 0.25 | 0.25 |
| `pl.col("numbers").list.max()` | 2,502 | 159 | 60 | 1.16 | 0.25 | 0.24 |
| `pl.col("numbers").list.std()` | 2,494 | 178 | 62 | 1.42 | 0.78 | 0.59 |
| `pl.col("numbers").list.var()` | 2,488 | 156 | 60 | 1.45 | 0.81 | 0.60 |
| `pl.col("numbers").list.arg_min()` | 2,460 | 164 | 57 | 1.32 | 0.70 | 0.53 |
| `pl.col("numbers").list.arg_max()` | 2,446 | 176 | 57 | 1.46 | 0.72 | 0.59 |
| `pl.col("numbers").list.n_unique()` | 2,472 | 136 | 61 | 1.25 | 0.35 | 0.35 |
| `pl.col("flags").list.any()` | 2,432 | 39 | 33 | 1.14 | 0.11 | 0.12 |
| `pl.col("flags").list.all()` | 2,432 | 36 | 32 | 1.08 | 0.10 | 0.11 |
| `pl.col("numbers").list.first()` | 2,503 | 150 | 59 | 1.20 | 0.23 | 0.21 |
| `pl.col("numbers").list.last()` | 2,496 | 147 | 61 | 1.41 | 0.23 | 0.24 |
| `pl.col("numbers").list.get(0)` | 2,502 | 145 | 63 | 1.26 | 0.25 | 0.26 |
| `pl.col("numbers").list.head(1).list.item()` | 2,519 | 163 | 68 | 1.34 | 0.31 | 0.30 |
| `pl.col("numbers").list.head(2)` | 2,649 | 293 | 77 | 1.37 | 0.33 | 0.27 |
| `pl.col("numbers").list.tail(2)` | 2,649 | 293 | 77 | 1.41 | 0.33 | 0.29 |
| `pl.col("numbers").list.slice(1, 2)` | 2,616 | 260 | 74 | 1.33 | 0.32 | 0.28 |
| `pl.col("numbers").list.gather([0, -1])` | 2,659 | 297 | 89 | 1.39 | 0.33 | 0.36 |
| `pl.col("numbers").list.gather_every(2)` | 2,734 | 399 | 159 | 3.05 | 2.17 | 2.21 |
| `pl.col("numbers").list.sample(1, seed=1)` | 2,653 | 335 | 151 | 2.79 | 2.06 | 1.99 |
| `nested.head(500_000).select(pl.col("numbers").list.sort())` | 2,539 | 146 | 168 | 1.13 | 0.13 | 0.30 ▲ |
| `pl.col("numbers").list.reverse()` | 2,809 | 447 | 102 | 1.40 | 0.46 | 0.41 |
| `pl.col("numbers").list.unique(maintain_order=True)` | 2,809 | 443 | 110 | 1.63 | 0.64 | 0.60 |
| `pl.col("numbers").list.shift(1)` | 2,864 | 511 | 194 | 4.13 | 3.05 | 2.99 |
| `pl.col("numbers").list.diff()` | 2,752 | 419 | 94 | 3.96 | 3.56 | 4.30 ▲ |
| `pl.col("numbers").list.drop_nulls()` | 2,816 | 476 | 132 | 1.88 | 1.20 | 1.11 |
| `pl.col("numbers").list.contains(5)` | 2,416 | 90 | 50 | 1.13 | 0.23 | 0.26 |
| `pl.col("numbers").list.count_matches(5)` | 2,466 | 109 | 57 | 1.10 | 0.21 | 0.20 |
| `pl.col("numbers").list.concat(pl.col("numbers"))` | 3,040 | 711 | 130 | 1.29 | 0.37 | 0.30 |
| `pl.col("names").list.join(",")` | 2,733 | 409 | 84 | 1.44 | 0.67 | 0.58 |
| `pl.col("numbers").list.set_union([1, 2, 3])` | 3,002 | 680 | 132 | 1.54 | 0.66 | 0.56 |
| `pl.col("numbers").list.set_intersection([1, 2, 3])` | 2,500 | 265 | 76 | 1.37 | 0.44 | 0.40 |
| `pl.col("numbers").list.set_difference([1, 2, 3])` | 2,741 | 406 | 98 | 1.60 | 0.53 | 0.52 |
| `pl.col("numbers").list.set_symmetric_difference([1, 2, 3])` | 2,989 | 669 | 133 | 1.73 | 0.63 | 0.55 |
| `pl.col("numbers").list.eval(pl.element() * 2)` | 2,690 | 411 | 89 | 1.24 | 0.28 | 0.24 |
| `pl.col("numbers").list.agg(pl.element().max())` | 2,494 | 187 | 64 | 1.56 | 0.63 | 0.57 |
| `pl.col("numbers").list.filter(pl.element() > 50)` | 2,669 | 351 | 90 | 1.36 | 0.43 | 0.40 |
| `pl.col("numbers").list.explode()` | 2,758 | 304 | 120 | 1.34 | 0.24 | 0.35 ▲ |
| `pl.col("numbers").list.gather([0, 0]).list.to_array(2)` | 2,590 | 241 | 106 | 1.16 | 0.25 | 0.47 ▲ |
| `pl.col("numbers").list.to_struct(["a", "b"])` | 2,572 | 225 | 64 | 1.19 | 0.25 | 0.23 |
| `pl.col("pairs").list.to_map()` | 2,434 | 575 | 146 | 1.41 | 0.45 | 0.58 ▲ |

</details>

<details>
<summary><b>Arrays: <code>.arr</code>, <code>nested.select(…)</code></b> (32)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("vector").arr.len()` | 2,412 | 71 | 48 | 1.19 | 0.20 | 0.20 |
| `pl.col("vector").arr.sum()` | 2,501 | 129 | 54 | 1.25 | 0.22 | 0.22 |
| `pl.col("vector").arr.mean()` | 2,490 | 168 | 50 | 1.49 | 0.66 | 0.50 |
| `pl.col("vector").arr.median()` | 2,481 | 162 | 53 | 1.55 | 0.77 | 0.58 |
| `pl.col("vector").arr.min()` | 2,489 | 133 | 53 | 1.26 | 0.24 | 0.21 |
| `pl.col("vector").arr.max()` | 2,488 | 131 | 50 | 1.38 | 0.23 | 0.20 |
| `pl.col("vector").arr.std()` | 2,482 | 170 | 51 | 1.46 | 0.86 | 0.64 |
| `pl.col("vector").arr.var()` | 2,481 | 176 | 51 | 1.47 | 0.81 | 0.63 |
| `pl.col("vector").arr.arg_min()` | 2,449 | 137 | 51 | 1.36 | 0.70 | 0.57 |
| `pl.col("vector").arr.arg_max()` | 2,448 | 133 | 51 | 1.50 | 0.79 | 0.55 |
| `pl.col("vector").arr.n_unique()` | 2,467 | 123 | 53 | 1.28 | 0.35 | 0.36 |
| `pl.col("bits").arr.any()` | 2,423 | 22 | 21 | 1.10 | 0.08 | 0.09 |
| `pl.col("bits").arr.all()` | 2,426 | 22 | 20 | 1.16 | 0.07 | 0.07 |
| `pl.col("vector").arr.first()` | 2,493 | 131 | 55 | 1.18 | 0.22 | 0.20 |
| `pl.col("vector").arr.last()` | 2,498 | 134 | 54 | 1.12 | 0.23 | 0.20 |
| `pl.col("vector").arr.get(0)` | 2,508 | 132 | 51 | 1.16 | 0.20 | 0.21 |
| `pl.col("vector").arr.head(2)` | 2,671 | 297 | 76 | 1.25 | 0.26 | 0.26 |
| `pl.col("vector").arr.tail(2)` | 2,663 | 300 | 73 | 1.23 | 0.26 | 0.24 |
| `pl.col("vector").arr.slice(1, 2)` | 2,670 | 296 | 76 | 1.19 | 0.30 | 0.24 |
| `nested.head(500_000).select(pl.col("vector").arr.sort())` | 2,588 | 190 | 173 | 1.21 | 0.14 | 0.32 ▲ |
| `pl.col("vector").arr.reverse()` | 2,771 | 392 | 96 | 1.33 | 0.39 | 0.38 |
| `pl.col("vector").arr.unique(maintain_order=True)` | 2,844 | 479 | 109 | 1.48 | 0.57 | 0.56 |
| `pl.col("vector").arr.shift(1)` | 2,887 | 529 | 227 | 3.61 | 2.88 | 3.21 |
| `pl.col("vector").arr.contains(5.0)` | 2,407 | 83 | 48 | 1.19 | 0.26 | 0.23 |
| `pl.col("vector").arr.count_matches(5.0)` | 2,453 | 92 | 52 | 1.15 | 0.20 | 0.21 |
| `pl.col("vector").arr.dot(pl.col("vector"))` | 2,495 | 129 | 53 | 1.11 | 0.22 | 0.21 |
| `pl.col("letters").arr.join(",")` | 2,572 | 250 | 64 | 1.40 | 0.50 | 0.54 |
| `pl.col("vector").arr.eval(pl.element() * 2)` | 2,738 | 353 | 81 | 1.17 | 0.24 | 0.21 |
| `pl.col("vector").arr.agg(pl.element().max())` | 2,493 | 177 | 53 | 1.54 | 0.66 | 0.65 |
| `pl.col("vector").arr.explode()` | 2,804 | 332 | 118 | 1.31 | 0.27 | 0.36 ▲ |
| `pl.col("vector").arr.to_list()` | 2,516 | 417 | 80 | 1.16 | 0.25 | 0.22 |
| `pl.col("vector").arr.to_struct()` | 2,738 | 358 | 69 | 1.24 | 0.30 | 0.25 |

</details>

<details>
<summary><b>Structs, maps, categories and binary data: <code>.struct</code>, <code>.map</code>, <code>.cat</code>, <code>.bin</code></b> (33)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `nested.select(pl.col("point").struct.field("x"))` | 2,419 | 100 | 29 | 1.17 | 0.10 | 0.09 |
| `nested.select(pl.col("point").struct.unnest())` | 2,425 | 337 | 59 | 1.16 | 0.22 | 0.18 |
| `nested.select(pl.col("point").struct.drop(["x"]))` | 2,422 | 267 | 54 | 1.13 | 0.23 | 0.17 |
| `nested.select(pl.col("point").struct.eval(pl.field("x") * 2))` | 2,497 | 104 | 30 | 1.11 | 0.10 | 0.09 |
| `nested.select(pl.col("point").struct.with_fields(z=1))` | 2,461 | 384 | 62 | 1.16 | 0.25 | 0.18 |
| `nested.select(pl.col("point").struct.rename_fields(["a", "b", "c"]))` | 2,431 | 337 | 59 | 1.15 | 0.25 | 0.19 |
| `nested.select(pl.col("point").struct.json_encode())` | 2,957 | 610 | 109 | 1.58 | 0.57 | 0.54 |
| `nested.select(pl.col("pairs").list.to_map().map.get("a"))` | 2,504 | 218 | 82 | 1.35 | 0.40 | 0.43 |
| `nested.select(pl.col("pairs").list.to_map().map.contains_key("a"))` | 2,425 | 166 | 82 | 1.29 | 0.39 | 0.37 |
| `nested.select(pl.col("pairs").list.to_map().map.keys())` | 2,431 | 470 | 147 | 1.40 | 0.42 | 0.53 ▲ |
| `nested.select(pl.col("pairs").list.to_map().map.values())` | 2,430 | 345 | 100 | 1.29 | 0.36 | 0.38 |
| `nested.select(pl.col("pairs").list.to_map().map.entries())` | 2,436 | 576 | 148 | 1.37 | 0.44 | 0.58 ▲ |
| `nested.select(pl.col("pairs").list.to_map().map.len())` | 2,468 | 170 | 74 | 1.26 | 0.32 | 0.33 |
| `types.select(pl.col("grade").cat.physical())` | 1,647 | 94 | 20 | 0.76 | 0.08 | 0.09 |
| `types.select(pl.col("grade").cat.starts_with("grade 1"))` | 1,651 | 26 | 17 | 0.76 | 0.09 | 0.09 |
| `types.select(pl.col("grade").cat.ends_with("1"))` | 1,655 | 28 | 17 | 0.75 | 0.09 | 0.10 |
| `types.select(pl.col("grade").cat.slice(6))` | 1,954 | 336 | 44 | 0.90 | 0.17 | 0.12 |
| `types.select(pl.col("grade").cat.len_bytes())` | 1,729 | 96 | 21 | 0.77 | 0.09 | 0.10 |
| `types.select(pl.col("grade").cat.len_chars())` | 1,728 | 95 | 21 | 0.76 | 0.10 | 0.10 |
| `types.select(pl.col("grade").cat.physical().cat.to(pl.Categorical))` | 1,647 | 95 | 34 | 0.89 | 0.22 | 0.22 |
| `types.select(pl.col("raw").bin.size())` | 1,731 | 116 | 33 | 0.75 | 0.18 | 0.21 |
| `types.select(pl.col("raw").bin.get(0))` | 1,671 | 62 | 30 | 0.77 | 0.20 | 0.22 |
| `types.select(pl.col("raw").bin.head(4))` | 1,956 | 350 | 48 | 0.89 | 0.32 | 0.26 |
| `types.select(pl.col("raw").bin.tail(4))` | 1,955 | 347 | 47 | 0.91 | 0.32 | 0.27 |
| `types.select(pl.col("raw").bin.slice(1, 4))` | 1,957 | 351 | 48 | 0.91 | 0.31 | 0.26 |
| `types.select(pl.col("raw").bin.contains(b"\x00"))` | 1,649 | 47 | 31 | 0.79 | 0.20 | 0.20 |
| `types.select(pl.col("raw").bin.starts_with(b"\x00"))` | 1,650 | 42 | 31 | 0.77 | 0.19 | 0.22 |
| `types.select(pl.col("raw").bin.ends_with(b"\x00"))` | 1,654 | 47 | 31 | 0.75 | 0.21 | 0.21 |
| `types.select(pl.col("raw").bin.find(b"\x00"))` | 1,731 | 116 | 35 | 0.83 | 0.23 | 0.23 |
| `types.select(pl.col("raw").bin.find_many([b"\x00", b"\x01"]))` | 1,942 | 433 | 51 | 1.27 | 0.65 | 0.62 |
| `types.select(pl.col("raw").bin.encode("hex"))` | 2,267 | 656 | 63 | 1.10 | 0.46 | 0.45 |
| `types.select(pl.col("raw").bin.encode("hex").cast(pl.Binary).bin.decode("hex"))` | 1,908 | 360 | 216 | 1.83 | 0.52 | 1.06 ▲ |
| `types.select(pl.col("raw").bin.reinterpret(dtype=pl.Int64))` | 1,798 | 203 | 37 | 0.78 | 0.22 | 0.24 |

</details>

<details>
<summary><b>Single columns: <code>df["price"]</code></b> (32)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `(df["price"] * df["qty"]).sum()` | 2,178 | – | 26 | 0.74 | – | 0.13 |
| `df["price"] > 50` | 1,875 | – | 23 | 0.63 | – | 0.13 |
| `df["price"].sum()` | 1,872 | – | 24 | 0.61 | – | 0.12 |
| `df["price"].mean()` | 1,870 | – | 24 | 0.61 | – | 0.12 |
| `df["price"].median()` | 1,888 | – | 56 | 0.63 | – | 0.13 |
| `df["price"].std()` | 1,869 | – | 24 | 0.63 | – | 0.12 |
| `df["price"].max()` | 1,872 | – | 19 | 0.61 | – | 0.10 |
| `df["user"].n_unique()` | 2,014 | – | 174 | 3.25 | – | 0.64 |
| `df["category"].unique()` | 1,869 | – | 37 | 0.76 | – | 0.13 |
| `df["category"].value_counts()` | 2,408 | – | 38 | 1.09 | – | 0.16 |
| `df["price"].sort()` | 2,019 | – | 61 | 0.85 | – | 0.21 |
| `df["price"].rank()` | 2,398 | – | 192 | 3.10 | – | 0.77 |
| `df["price"].filter(df["qty"] > 50)` | 1,951 | – | 103 | 0.66 | – | 0.18 |
| `df["price"].fill_null(0)` | 2,029 | – | 34 | 0.70 | – | 0.17 |
| `df["price"].shift(1)` | 1,871 | – | 40 | 0.67 | – | 0.19 |
| `df["price"].cum_sum()` | 2,020 | – | 43 | 0.81 | – | 0.18 |
| `df["price"].rolling_mean(10, min_samples=1)` | 2,168 | – | 40 | 0.89 | – | 0.18 |
| `df["price"].cast(pl.Float32)` | 1,949 | – | 26 | 0.71 | – | 0.15 |
| `df["category"].str.to_uppercase()` | 2,114 | – | 34 | 1.70 | – | 0.10 |
| `df["ts"].dt.month()` | 1,883 | – | 22 | 0.82 | – | 0.19 |
| `df["ts"].dt.min()` | 1,868 | – | 22 | 0.60 | – | 0.12 |
| `df["ts"].dt.max()` | 1,869 | – | 19 | 0.60 | – | 0.12 |
| `df["price"].describe()` | 2,032 | – | 61 | 0.65 | – | 0.15 |
| `df["price"].equals(df["qty"])` | 1,868 | – | 25 | 0.58 | – | 0.11 |
| `df["price"].extend(df["price"])` | 2,175 | – | 175 | 0.77 | – | 0.21 |
| `df["price"].zip_with(df["qty"] > 50, df["price"] * 2)` | 2,191 | – | 37 | 0.75 | – | 0.16 |
| `df["price"].set(df["qty"] > 50, 0.0)` | 2,032 | – | 36 | 0.70 | – | 0.15 |
| `df["price"].scatter([1, 2, 3], 0.0)` | 2,026 | – | 97 | 0.73 | – | 0.22 |
| `df["qty"].shrink_dtype()` | 1,884 | – | 15 | 0.70 | – | 0.10 |
| `df["category"].to_dummies()` | 5,712 | – | 284 | 2.94 | – | 2.30 |
| `df["price"].to_frame()` | 1,872 | – | 32 | 0.66 | – | 0.14 |
| `df["price"].new_from_index(7, 20_000_000)` | 2,024 | – | 26 | 0.73 | – | 0.09 |

</details>

<details>
<summary><b>Functions</b> (45)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `df.select(pl.all_horizontal(pl.col("price", "qty") > 50))` | 1,881 | 40 | 28 | 0.64 | 0.14 | 0.14 |
| `df.select(pl.any_horizontal(pl.col("price", "qty") > 50))` | 1,874 | 40 | 30 | 0.62 | 0.14 | 0.15 |
| `df.select(pl.sum_horizontal("price", "qty"))` | 2,032 | 190 | 34 | 0.66 | 0.17 | 0.16 |
| `df.select(pl.mean_horizontal("price", "qty"))` | 2,044 | 198 | 37 | 0.71 | 0.21 | 0.21 |
| `df.select(pl.min_horizontal("price", "qty"))` | 2,032 | 187 | 35 | 0.67 | 0.15 | 0.14 |
| `df.select(pl.max_horizontal("price", "qty"))` | 2,032 | 188 | 33 | 0.66 | 0.17 | 0.15 |
| `df.select(pl.cum_sum_horizontal("price", "qty"))` | 2,025 | 336 | 45 | 0.68 | 0.19 | 0.19 |
| `df.select(pl.fold(pl.lit(0.0), lambda a, b: a + b, [pl.col("price", "qty")]))` | 2,181 | 626 | 37 | 0.74 | 0.29 | 0.16 |
| `df.select(pl.reduce(lambda a, b: a + b, [pl.col("price", "qty")]))` | 2,180 | 627 | 35 | 0.76 | 0.29 | 0.15 |
| `df.select(pl.cum_fold(pl.lit(0.0), lambda a, b: a + b, [pl.col("price", "qty")]))` | 2,175 | 635 | 45 | 0.78 | 0.35 | 0.18 |
| `df.select(pl.cum_reduce(lambda a, b: a + b, [pl.col("price", "qty")]))` | 2,181 | 640 | 44 | 0.78 | 0.33 | 0.18 |
| `df.select(pl.map_batches(["price", "qty"], lambda s: s[0] * s[1], return_dtype=pl.Float64))` | 2,184 | 629 | 36 | 0.72 | 0.29 | 0.16 |
| `df.group_by("key_low").agg(pl.map_groups(["price", "qty"], lambda s: (s[0] * s[1]).max(), return_dtype=pl.Float64, returns_scalar=True))` | 3,560 | 1,052 | 775 | 1.36 | 0.74 | 0.72 |
| `df.select(pl.coalesce("price", "qty"))` | 2,032 | 190 | 37 | 0.65 | 0.16 | 0.16 |
| `df.select(pl.arctan2("price", "qty"))` | 2,034 | 197 | 34 | 0.78 | 0.26 | 0.26 |
| `df.select(pl.arg_sort_by("key_low", "id"))` | 3,530 | 1,723 | 144 | 1.77 | 1.54 | 0.56 |
| `df.select(pl.arg_where(pl.col("price") > 50))` | 1,885 | 45 | 34 | 0.69 | 0.12 | 0.11 |
| `df.select(pl.concat_str("category", "qty", separator="-"))` | 2,427 | 640 | 77 | 1.26 | 0.41 | 0.43 |
| `df.select(pl.format("{}: {}", "category", "qty"))` | 2,452 | 654 | 77 | 1.32 | 0.46 | 0.41 |
| `df.select(pl.concat_list("price", "qty"))` | 2,356 | 517 | 169 | 0.86 | 0.45 | 0.56 ▲ |
| `df.select(pl.list("price", "qty"))` | 2,352 | 520 | 166 | 0.85 | 0.45 | 0.55 ▲ |
| `df.select(pl.concat_arr("key_low", "qty"))` | 2,025 | 190 | 105 | 0.69 | 0.14 | 0.38 ▲ |
| `df.select(pl.struct("price", "qty"))` | 1,873 | 317 | 39 | 0.64 | 0.18 | 0.17 |
| `df.select(pl.from_epoch("id", time_unit="s"))` | 2,025 | 179 | 31 | 0.64 | 0.15 | 0.18 |
| `types.select(pl.date(2025, pl.col("ts").dt.month(), 1))` | 1,739 | 133 | 37 | 0.97 | 0.36 | 0.39 |
| `types.select(pl.datetime(2025, pl.col("ts").dt.month(), 1))` | 1,819 | 198 | 41 | 0.95 | 0.35 | 0.35 |
| `types.select(pl.time(pl.col("ts").dt.hour(), 30))` | 1,817 | 202 | 43 | 1.01 | 0.41 | 0.45 |
| `df.select(pl.duration(hours="qty"))` | 2,039 | 186 | 55 | 0.66 | 0.11 | 0.15 |
| `df.select(pl.row_index())` | 1,949 | 89 | 78 | 0.64 | 0.06 | 0.10 |
| `df.select(pl.int_range(pl.len()))` | 2,022 | 170 | 82 | 0.67 | 0.10 | 0.12 |
| `df.select(pl.int_ranges(0, pl.col("qty") % 5))` | 2,342 | 498 | 104 | 0.83 | 0.26 | 0.36 ▲ |
| `df.select(pl.linear_space(0, 1, pl.len()))` | 2,028 | 164 | 88 | 0.67 | 0.10 | 0.11 |
| `df.select(pl.linear_spaces(0, "qty", 3))` | 2,431 | 644 | 158 | 1.98 | 1.40 | 1.55 |
| `df.select(pl.repeat(1, pl.len()))` | 1,872 | 13 | 8 | 0.62 | 0.06 | 0.06 |
| `df.select(pl.ones(pl.len()))` | 1,868 | 18 | 10 | 0.62 | 0.06 | 0.07 |
| `df.select(pl.zeros(pl.len()))` | 1,872 | 17 | 10 | 0.61 | 0.07 | 0.06 |
| `pl.date_range(pl.date(1, 1, 1), pl.date(9999, 1, 1), eager=True)` | 77 | – | 22 | 0.05 | – | 0.05 |
| `types.head(1_000_000).select(pl.date_ranges("day", pl.col("day") + pl.duration(days=3)))` | 1,716 | 82 | 98 | 0.80 | 0.12 | 0.19 ▲ |
| `pl.datetime_range(pl.datetime(2025, 1, 1), pl.datetime(2025, 8, 1), "1s", eager=True)` | 146 | – | 79 | 0.09 | – | 0.11 |
| `types.head(1_000_000).select(pl.datetime_ranges("ts", pl.col("ts") + pl.duration(hours=3), "1h"))` | 1,697 | 72 | 93 | 0.78 | 0.13 | 0.20 ▲ |
| `pl.time_range(interval="10ms", eager=True)` | 74 | – | 72 | 0.08 | – | 0.08 |
| `types.head(1_000_000).select(pl.time_ranges(pl.time(0), "clock", "1h"))` | 1,819 | 195 | 211 | 0.85 | 0.18 | 0.29 ▲ |
| `pl.select(pl.int_range(20_000_000).alias("n"))` | 160 | – | 77 | 0.08 | – | 0.11 |
| `pl.sql("SELECT key_low, SUM(qty) FROM df GROUP BY key_low ORDER BY key_low", eager=True)` | 1,879 | 54 | 30 | 0.63 | 0.10 | 0.10 |
| `df.select(pl.sql_expr("price * qty AS total"))` | 2,031 | 190 | 36 | 0.68 | 0.17 | 0.15 |

</details>

<details>
<summary><b>Lazy queries</b> (19)</summary>

| Operation | Polars MB | Peregrine MB | Polars s | Peregrine s |
|---|--:|--:|--:|--:|
| `pl.scan_parquet("fact.parquet").collect()` | 1,880 | 399 | 0.99 | 1.08 |
| `pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50).collect()` | 360 | 138 | 0.55 | 0.59 |
| `pl.scan_parquet("fact.parquet").sort("price", "id").collect()` | 4,330 | 770 | 3.40 | 2.52 |
| `pl.scan_parquet("fact.parquet").group_by("key_high").agg(pl.col("price").max()).collect()` | 628 | 197 | 0.52 | 0.57 |
| `pl.scan_parquet("fact.parquet").join(pl.scan_parquet("dim.parquet"), on="key_high").collect()` | 2,036 | 670 | 1.33 | 1.51 |
| `pl.scan_csv("fact.csv").filter(pl.col("price") > 50).collect()` | 1,191 | 183 | 0.82 | 0.74 |
| `pl.scan_ndjson("fact.ndjson").filter(pl.col("price") > 50).collect()` | 1,153 | 166 | 1.04 | 0.82 |
| `pl.scan_ipc("fact.arrow").filter(pl.col("price") > 50).collect()` | 1,378 | 175 | 0.75 | 0.85 |
| `pl.scan_lines("fact.csv").select(pl.len()).collect()` | 303 | 34 | 0.22 | 0.17 |
| `pl.collect_all([df.lazy().select(pl.col("price").max()), df.lazy().select(pl.col("qty").max())])` | 1,867 | 24 | 0.59 | 0.12 |
| `df.lazy().filter(pl.col("price") > 50).collect()` | 2,067 | 144 | 0.77 | 0.58 |
| `sum(part.height for part in pl.scan_parquet("fact.parquet").collect_batches())` | 128 | 63 | 0.47 | 0.45 |
| `df.lazy().map_batches(lambda part: part.head(1000)).collect()` | 1,866 | 11 | 0.59 | 0.02 |
| `df.lazy().filter(pl.col("price") > 50).cache().select(pl.len()).collect()` | 1,869 | 20 | 0.59 | 0.10 |
| `pl.scan_parquet("fact.parquet").sink_batches(lambda part: None)` | 122 | 54 | 0.47 | 0.45 |
| `pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50).sink_parquet("out.parquet")` | 77 | 57 | 0.74 | 0.74 |
| `pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50).sink_csv("out.csv")` | 64 | 45 | 0.79 | 0.81 |
| `pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50).sink_ndjson("out.ndjson")` | 69 | 51 | 1.03 | 1.03 |
| `pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50).sink_ipc("out.arrow")` | 69 | 43 | 0.55 | 0.58 |

</details>

<details>
<summary><b>Whole programs</b> (36)</summary>

| Program | DataFrame MB | LazyFrame MB | Peregrine MB | Peregrine, lazy MB | DataFrame s | LazyFrame s | Peregrine s | Peregrine, lazy s |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| `read_all` | 1,886 | 1,885 | 112 | 390 | 1.10 | 1.07 | 0.77 | 1.18 |
| `filter_sum` | 2,563 | 31 | 25 | 23 | 0.73 | 0.13 | 0.13 | 0.13 |
| `filter_rows` | 1,938 | 117 | 53 | 99 | 0.68 | 0.49 | 0.50 | 0.50 |
| `with_columns` | 2,330 | 690 | 58 | 233 | 1.19 | 0.53 | 0.40 | 0.59 |
| `group_low` | 1,881 | 144 | 51 | 43 | 0.76 | 0.22 | 0.21 | 0.21 |
| `group_high` | 3,827 | 726 | 191 | 217 | 1.66 | 0.60 | 0.60 | 0.67 |
| `group_high_string` | 4,491 | 1,626 | 303 | 449 | 2.52 | 1.44 | 1.11 | 2.49 |
| `group_median` | 3,358 | 679 | 96 | 96 | 1.02 | 0.44 | 0.28 | 0.28 |
| `sort_float` | 4,706 | 4,428 | 456 | 771 | 4.30 | 3.68 | 2.20 | 2.77 |
| `sort_string` | 4,707 | 4,651 | 463 | 870 | 6.30 | 3.84 | 2.50 | 3.15 |
| `top_k` | 4,897 | 134 | 72 | 58 | 5.87 | 0.36 | 0.39 | 0.40 |
| `join_group` | 3,638 | 432 | 254 | 120 | 1.91 | 0.39 | 0.40 | 0.37 |
| `join_left` | 2,953 | 2,410 | 220 | 715 | 1.81 | 1.53 | 1.09 | 1.65 |
| `window_mean` | 2,192 | 531 | 83 | 254 | 1.01 | 0.35 | 0.41 | 0.34 |
| `unique` | 3,280 | 249 | 156 | 248 | 1.22 | 0.27 | 0.45 ▲ | 0.34 |
| `duplicates` | 4,502 | 1,668 | 189 | 480 | 3.99 | 5.28 | 1.24 | 3.78 |
| `by_day` | 3,242 | 166 | 46 | 45 | 0.87 | 0.31 | 0.22 | 0.22 |
| `files_filter` | 1,936 | 128 | 46 | 108 | 0.69 | 0.47 | 0.48 | 0.47 |
| `files_concat` | 2,965 | 129 | 201 ▲ | 104 | 1.05 | 0.20 | 0.24 | 0.19 |
| `lazy_from_eager` | 2,560 | 53 | 101 ▲ | 36 | 0.74 | 0.24 | 0.31 | 0.25 |
| `csv_group` | 2,547 | 451 | 211 | 52 | 0.91 | 0.33 | 0.82 ▲ | 0.28 |
| `csv_session` | 2,794 | 586 | 205 | 155 | 4.29 | 3.14 | 3.62 ▲ | 3.41 |
| `ipc_session` | 2,430 | 798 | 163 | 490 | 1.38 | 0.69 | 0.71 | 0.65 |
| `session` | 3,974 | 1,639 | 217 | 296 | 1.95 | 1.48 | 1.59 | 1.57 |
| `session_derived` | 3,581 | 1,535 | 334 | 344 | 2.32 | 1.07 | 1.12 | 0.97 |
| `in_memory` | 2,843 | – | 1,466 | – | 3.11 | – | 2.31 | – |
| `cleanup` | 4,604 | 1,270 | 129 | 334 | 1.30 | 0.64 | 1.05 ▲ | 0.87 |
| `features` | 4,858 | 1,572 | 509 | 563 | 4.17 | 3.06 | 1.68 | 1.56 |
| `first_rows` | 2,767 | 304 | 49 | 137 | 0.90 | 0.17 | 0.16 | 0.23 |
| `describe` | 2,033 | 1,637 | 107 | 439 | 0.94 | 0.82 | 0.75 | 1.96 |
| `pivot` | 2,761 | – | 249 | – | 3.69 | – | 0.67 | – |
| `reshape` | 7,330 | – | 125 | – | 2.71 | – | 0.83 | – |
| `groups` | 3,007 | – | 513 | – | 3.46 | – | 2.07 | – |
| `chunks` | 2,099 | – | 234 | – | 0.70 | – | 0.36 | – |
| `series_filter` | 2,571 | 274 | 48 | 114 | 0.90 | 0.46 | 0.43 | 0.52 |
| `series_values` | 2,998 | 1,923 | 180 | 479 | 5.36 | 1.41 | 1.40 | 1.63 |

</details>

<details>
<summary><b>The 22 queries of TPC-H</b> (22)</summary>

| Query | DataFrame MB | LazyFrame MB | Peregrine MB | Peregrine, lazy MB | DataFrame s | LazyFrame s | Peregrine s | Peregrine, lazy s |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| `tpch_1` | 4,662 | 486 | 186 | 184 | 1.08 | 0.46 | 0.47 | 0.45 |
| `tpch_2` | 391 | 34 | 116 ▲ | 26 | 0.18 | 0.06 | 0.18 ▲ | 0.06 |
| `tpch_3` | 4,312 | 62 | 141 ▲ | 42 | 1.16 | 0.15 | 0.36 ▲ | 0.19 |
| `tpch_4` | 4,431 | 92 | 59 | 60 | 0.93 | 0.12 | 0.11 | 0.11 |
| `tpch_5` | 10,024 | 77 | 331 ▲ | 58 | 2.83 | 0.17 | 0.64 ▲ | 0.18 |
| `tpch_6` | 2,946 | 43 | 167 ▲ | 32 | 0.68 | 0.11 | 0.67 ▲ | 0.13 |
| `tpch_7` | 3,580 | 447 | 203 | 70 | 1.04 | 0.32 | 0.75 ▲ | 0.32 |
| `tpch_8` | failed | 74 | 355 ▲ | 75 | failed | 0.18 | 0.78 ▲ | 0.20 |
| `tpch_9` | failed | 143 | 236 ▲ | 103 | failed | 0.24 | 0.63 ▲ | 0.28 |
| `tpch_10` | 13,282 | 138 | 262 ▲ | 112 | 3.42 | 0.20 | 0.41 ▲ | 0.24 |
| `tpch_11` | 1,033 | 93 | 48 | 42 | 0.34 | 0.08 | 0.11 | 0.07 |
| `tpch_12` | 7,392 | 40 | 63 | 31 | 2.46 | 0.11 | 0.14 | 0.13 |
| `tpch_13` | 1,683 | 166 | 201 | 143 | 0.57 | 0.21 | 0.27 | 0.21 |
| `tpch_14` | 7,386 | 62 | 116 ▲ | 52 | 2.39 | 0.13 | 0.16 | 0.13 |
| `tpch_15` | 2,743 | 62 | 52 | 45 | 0.60 | 0.11 | 0.14 | 0.12 |
| `tpch_16` | 1,003 | 51 | 146 ▲ | 41 | 0.37 | 0.07 | 0.11 | 0.08 |
| `tpch_17` | 3,240 | 220 | 186 | 76 | 0.72 | 0.16 | 0.36 ▲ | 0.15 |
| `tpch_18` | 5,548 | 352 | 443 ▲ | 167 | 1.28 | 0.26 | 0.41 ▲ | 0.25 |
| `tpch_19` | 7,463 | 43 | 105 ▲ | 35 | 2.47 | 0.13 | 0.16 | 0.16 |
| `tpch_20` | 3,803 | 172 | 154 | 111 | 0.91 | 0.18 | 0.24 ▲ | 0.17 |
| `tpch_21` | 11,579 | 489 | 228 | 236 | 3.79 | 0.44 | 1.05 ▲ | 0.48 |
| `tpch_22` | 651 | 43 | 112 ▲ | 32 | 0.26 | 0.07 | 0.16 ▲ | 0.07 |

</details>

<!-- results: end -->
