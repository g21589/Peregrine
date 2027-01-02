# Benchmarks

Peak memory and run time of Peregrine 0.0.8 and Polars 2.2.0: every operation of the public API that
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
| Writing files, and converting to and from other formats | 34 | 91% | 54% | 1.3× | 1.0× |
| DataFrames: rows and columns | 90 | 97% | 86% | 2.0× | 1.1× |
| Joins, and putting tables together | 23 | 92% | 89% | 1.3× | 1.3× |
| Groups: methods of `group_by` | 24 | 96% | 56% | 2.6× | 1.2× |
| Statistics of 500 groups, `df.group_by("key_low").agg(…)` | 46 | 98% | 39% | 4.8× | 1.0× |
| Statistics of 5 million groups, `df.group_by("key_high").agg(…)` | 46 | 96% | 79% | 3.3× | 1.3× |
| Window functions, `df.select(…)` | 17 | 92% | 78% | 2.4× | 0.9× |
| Expressions: arithmetic, `df.select(…)` | 47 | 99% | 83% | 4.0× | 1.0× |
| Expressions: comparisons and conditions, `df.select(…)` | 27 | 99% | 41% | 4.6× | 0.9× |
| Expressions: statistics of a column, `df.select(…)` | 48 | 99% | 35% | 6.0× | 1.0× |
| Expressions: order and selection, `df.select(…)` | 38 | 96% | 61% | 4.9× | 1.1× |
| Expressions: running and moving values, `df.select(…)` | 39 | 98% | 77% | 3.8× | 1.1× |
| Expressions: missing values, conversions and own functions, `df.select(…)` | 24 | 98% | 76% | 4.1× | 1.0× |
| Text: `.str`, `text.select(…)` | 49 | 97% | 79% | 3.3× | 1.1× |
| Dates and times: `.dt`, `types.select(…)` | 47 | 98% | 78% | 4.6× | 1.0× |
| Lists: `.list`, `nested.select(…)` | 44 | 97% | 64% | 3.9× | 1.1× |
| Arrays: `.arr`, `nested.select(…)` | 32 | 98% | 64% | 5.0× | 1.0× |
| Structs, maps, categories and binary data: `.struct`, `.map`, `.cat`, `.bin` | 33 | 97% | 72% | 3.9× | 1.1× |
| Single columns: `df["price"]` | 32 | 98% | – | 5.2× | – |
| Functions | 45 | 98% | 80% | 4.4× | 1.0× |
| Lazy queries | 19 | – | 78% | – | 1.0× |
| Whole programs | 36 | 95% | 81% | 2.5× | 1.1× |
| The 22 queries of TPC-H | 22 | 98% | 16% | 4.4× | 0.7× |
| **All single operations, except lazy queries** | 797 | 97% | 75% | 3.9× | 1.1× |

Of the 797 single operations, 772 take at least 80% less memory than with a DataFrame of Polars, and 1 takes longer. 685 of them can be written with a LazyFrame. Compared with that, 159 are faster in Peregrine, 21 take longer, and 3 take more memory, by more than what counts as noise.

<details>
<summary>The 3 that take more memory than with a LazyFrame of Polars, the largest difference first</summary>

- `df.group_by("key_low").agg(pl.corr("price", "qty"))`
- `df.group_by("key_low").agg(pl.cov("price", "qty"))`
- `df.group_by("key_low").agg(pl.col("price").approx_n_unique())`

</details>

<details>
<summary>The 21 that take longer than with a LazyFrame of Polars, the largest difference first</summary>

- `df.join(dim, on="key_high", how="right")`
- `types.select(pl.col("raw").bin.encode("hex").cast(pl.Binary).bin.decode("hex"))`
- `nested.select(pl.col("numbers").list.gather([0, 0]).list.to_array(2))`
- `df.group_by("key_low").agg(pl.cov("price", "qty"))`
- `df.group_by("key_low").agg(pl.corr("price", "qty"))`
- `df.group_by("key_low").agg(pl.col("price").approx_n_unique())`
- `df.select(pl.duration(hours="qty"))`
- `text.select(pl.col("hex").str.decode("hex"))`
- `types.select(pl.time(pl.col("ts").dt.hour(), 30))`
- `nested.select(pl.col("pairs").list.to_map().map.entries())`
- `df.group_by("key_low").agg(pl.col("category").n_unique())`
- `nested.select(pl.col("pairs").list.to_map().map.keys())`
- `nested.select(pl.col("pairs").list.to_map())`
- `df.select(pl.col("price").max().over("key_high"))`
- `df.select(pl.col("price").rolling_mean(10).over("key_low"))`
- `nested.select(pl.col("numbers").list.gather_every(2))`
- `df.select(pl.col("price").rolling_quantile(0.9, window_size=10, min_samples=1))`
- `pl.merge_sorted([df, df.gather_every(3)], key="id")`
- `df.select(pl.col("price").max().over("user"))`
- `df.merge_sorted(df.gather_every(3), key="id")`
- `text.select(pl.col("stamp").str.to_datetime())`

</details>

<details>
<summary>Those that take longer than with a DataFrame of Polars, the largest difference first</summary>

- `pl.read_ipc_stream("fact.arrows")`

</details>

<details>
<summary><b>Reading files</b> (12)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `pl.read_parquet("fact.parquet")` | 1,892 | 1,888 | 111 | 1.14 | 1.20 | 0.89 |
| `pl.read_parquet("fact.parquet", columns=["id", "price"])` | 335 | 333 | 35 | 0.26 | 0.26 | 0.25 |
| `pl.read_parquet("fact_parts/*.parquet")` | 1,884 | 1,878 | 127 | 1.20 | 1.18 | 0.87 |
| `pl.read_csv("fact.csv")` | 1,749 | 1,737 | 225 | 1.39 | 1.42 | 1.46 |
| `pl.read_csv("fact.csv", columns=["id", "price"])` | 613 | 613 | 113 | 0.48 | 0.51 | 0.52 |
| `pl.read_ipc("fact.arrow")` | 2,429 | 2,428 | 128 | 1.06 | 1.12 | 0.93 |
| `pl.read_ipc_stream("fact.arrows")` | 1,755 | – | 376 | 2.71 | – | 3.09 ▲ |
| `pl.read_ndjson("fact.ndjson")` | 1,563 | 1,557 | 172 | 1.36 | 1.35 | 1.24 |
| `pl.read_json("fact.json")` | 2,938 | – | 148 | 2.96 | – | 1.00 |
| `pl.read_lines("fact.csv")` | 1,438 | 1,417 | 441 | 1.46 | 1.53 | 1.38 |
| `pl.read_avro("fact.avro")` | 823 | – | 175 | 1.36 | – | 0.85 |
| `pl.read_database("SELECT * FROM fact", sqlite3.connect("fact.sqlite"))` | 1,094 | – | 295 | 4.90 | – | 4.38 |

</details>

<details>
<summary><b>Writing files, and converting to and from other formats</b> (34)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `df.write_parquet("out.parquet")` | 1,900 | 255 | 71 | 2.97 | 2.73 | 2.64 |
| `df.write_csv("out.csv")` | 1,875 | 288 | 122 | 3.07 | 2.71 | 2.77 |
| `df.write_ipc("out.arrow")` | 1,882 | 231 | 115 | 1.91 | 1.43 | 1.40 |
| `df.write_ipc_stream("out.arrows")` | 3,307 | – | 217 | 1.92 | – | 1.58 |
| `df.write_ndjson("out.ndjson")` | 1,882 | 271 | 134 | 3.86 | 3.56 | 3.48 |
| `df.write_json("out.json")` | 1,904 | – | 166 | 7.73 | – | 7.47 |
| `df.write_avro("out.avro")` | 1,901 | – | 147 | 3.37 | – | 2.95 |
| `len(df.serialize())` | 4,961 | – | 1,889 | 2.30 | – | 2.05 |
| `pl.DataFrame.deserialize(io.BytesIO(df.serialize()))` | 5,362 | – | 2,097 | 4.14 | – | 4.24 |
| `df.to_arrow()` | 2,701 | – | 1,663 | 1.09 | – | 0.82 |
| `df.to_pandas()` | 4,641 | – | 1,977 | 1.33 | – | 1.35 |
| `df.select("id", "price", "qty").to_numpy()` | 2,785 | – | 507 | 0.84 | – | 0.36 |
| `df["price"].to_numpy()` | 2,017 | – | 179 | 0.78 | – | 0.13 |
| `df["price"].to_pandas()` | 2,175 | – | 178 | 0.80 | – | 0.13 |
| `df["price"].to_arrow()` | 2,022 | – | 181 | 0.72 | – | 0.12 |
| `df["price"].to_list()` | 2,572 | – | 756 | 1.11 | – | 0.42 |
| `df.to_dict()` | 1,876 | – | 73 | 1.23 | – | 1.03 |
| `df.head(1_000_000).to_dicts()` | 2,470 | – | 767 | 1.95 | – | 1.38 |
| `df.to_struct()` | 1,885 | – | 129 | 1.08 | – | 1.03 |
| `df.to_series(3)` | 1,869 | – | 31 | 0.70 | – | 0.15 |
| `df.to_init_repr()` | 1,870 | – | 10 | 0.63 | – | 0.03 |
| `df.head(1_000_000).rows()` | 2,226 | – | 503 | 1.47 | – | 0.88 |
| `df.head(1_000_000).rows_by_key("key_low")` | 2,178 | – | 443 | 1.47 | – | 0.89 |
| `sum(qty for (qty,) in df.select("qty").iter_rows())` | 1,871 | – | 25 | 2.35 | – | 1.76 |
| `sum(part["qty"].sum() for part in df.iter_slices(100_000))` | 1,870 | – | 21 | 0.71 | – | 0.07 |
| `[column.null_count() for column in df.iter_columns()]` | 1,869 | – | 46 | 0.69 | – | 0.57 |
| `pl.from_arrow(df.to_arrow())` | 3,297 | – | 2,254 | 1.71 | – | 1.45 |
| `pl.from_pandas(df.to_pandas())` | 4,567 | – | 2,288 | 2.37 | – | 2.33 |
| `pl.from_numpy(df.select("id", "qty").to_numpy(), schema=["id", "qty"])` | 2,334 | – | 344 | 0.87 | – | 0.32 |
| `pl.from_dataframe(df.select("id", "price").to_arrow())` | 2,185 | – | 640 | 0.85 | – | 0.35 |
| `pl.from_dict(df.to_dict())` | 1,885 | – | 111 | 1.19 | – | 0.89 |
| `pl.from_dicts(df.head(1_000_000).to_dicts())` | 2,548 | – | 763 | 3.08 | – | 2.62 |
| `pl.from_records(df.head(1_000_000).rows(), orient="row")` | 2,286 | – | 502 | 2.70 | – | 2.31 |
| `pl.json_normalize(df.select("id", "qty").head(1_000_000).to_dicts())` | 2,251 | – | 453 | 2.05 | – | 1.41 |

</details>

<details>
<summary><b>DataFrames: rows and columns</b> (90)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `df.filter(pl.col("price") > 50)` | 2,122 | 367 | 48 | 0.90 | 0.65 | 0.60 |
| `df.filter(pl.col("category") == "category_7")` | 1,881 | 41 | 35 | 0.77 | 0.48 | 0.47 |
| `df.filter(pl.col("user").str.contains("99"))` | 1,941 | 141 | 52 | 0.92 | 0.60 | 0.66 |
| `df.filter(pl.col("price") > pl.col("price").mean())` | 2,283 | 1,665 | 69 | 1.07 | 0.95 | 0.73 |
| `df.filter(df["price"] > 50)` | 2,126 | – | 52 | 0.95 | – | 0.59 |
| `df.remove(pl.col("price") > 50)` | 3,016 | 1,497 | 107 | 1.27 | 1.05 | 0.82 |
| `df.select("id", "price")` | 1,873 | 333 | 36 | 0.75 | 0.27 | 0.26 |
| `df.select(total=pl.col("price") * pl.col("qty"))` | 2,026 | 188 | 36 | 0.73 | 0.17 | 0.17 |
| `df.select_seq(total=pl.col("price") * pl.col("qty"))` | 2,026 | 188 | 31 | 0.83 | 0.18 | 0.17 |
| `df.with_columns(total=pl.col("price") * pl.col("qty"))` | 2,042 | 2,034 | 163 | 1.27 | 1.23 | 0.97 |
| `df.with_columns_seq(total=pl.col("price") * pl.col("qty"))` | 2,042 | 2,038 | 166 | 1.21 | 1.21 | 0.98 |
| `df.with_row_index()` | 1,964 | 1,952 | 190 | 1.15 | 1.17 | 1.07 |
| `df.drop("user", "category")` | 1,874 | 819 | 64 | 0.88 | 0.50 | 0.45 |
| `df.drop_in_place("user")` | 1,869 | – | 71 | 0.98 | – | 0.39 |
| `df.get_column("price")` | 1,870 | – | 31 | 0.65 | – | 0.15 |
| `df.get_columns()` | 1,875 | – | 73 | 1.31 | – | 1.01 |
| `df.insert_column(0, (pl.col("qty") * 2).alias("double"))` | 1,971 | – | 156 | 1.24 | – | 0.96 |
| `df.replace_column(4, df["qty"] * 2)` | 1,964 | – | 209 | 1.13 | – | 1.07 |
| `df.hstack(df.select(double=pl.col("qty") * 2))` | 1,969 | – | 185 | 1.19 | – | 1.08 |
| `df.cast({"qty": pl.Float64, "id": pl.String})` | 2,295 | 2,103 | 162 | 1.81 | 1.35 | 1.00 |
| `df.match_to_schema(df.schema)` | 1,885 | 1,888 | 111 | 1.14 | 1.12 | 0.78 |
| `df.map_columns("price", lambda column: column * 2)` | 2,033 | – | 153 | 1.15 | – | 0.88 |
| `df.head(1_000_000).map_rows(lambda row: (row[0], row[4] * 2))` | 1,874 | – | 120 | 1.24 | – | 0.70 |
| `df.sort("price")` | 4,632 | 3,386 | 431 | 4.13 | 3.31 | 3.18 |
| `df.sort("key_high")` | 4,632 | 3,188 | 430 | 4.24 | 3.53 | 3.10 |
| `df.sort("user")` | 4,636 | 3,053 | 433 | 9.93 | 6.40 | 3.94 |
| `df.sort("key_low", "price", descending=[False, True])` | 4,721 | 3,238 | 427 | 4.59 | 6.45 | 3.46 |
| `df.select("price").sort("price")` | 2,170 | 516 | 62 | 1.13 | 0.35 | 0.20 |
| `df.is_sorted("ts")` | 1,866 | – | 24 | 0.73 | – | 0.15 |
| `df.top_k(100, by=["price", "id"])` | 4,148 | 131 | 79 | 1.86 | 0.39 | 0.43 |
| `df.bottom_k(100, by=["price", "id"])` | 4,156 | 124 | 71 | 1.75 | 0.42 | 0.43 |
| `df.reverse()` | 3,607 | 2,290 | 139 | 1.92 | 1.36 | 1.20 |
| `df.head(1000)` | 1,869 | 14 | 11 | 0.72 | 0.01 | 0.02 |
| `df.tail(1000)` | 1,868 | 13 | 9 | 0.69 | 0.01 | 0.01 |
| `df.slice(df.height // 4, df.height // 2)` | 1,872 | 971 | 109 | 0.92 | 0.60 | 0.46 |
| `df.gather(np.arange(0, df.height, 3)[::-1])` | 2,508 | – | 320 | 1.57 | – | 1.59 |
| `df.gather_every(3)` | 2,399 | 1,050 | 108 | 1.16 | 0.97 | 0.83 |
| `df.row(1000)` | 1,867 | – | 10 | 0.74 | – | 0.02 |
| `df.row(by_predicate=pl.col("id") == 1000)` | 1,866 | – | 12 | 0.73 | – | 0.02 |
| `df.item(1000, "price")` | 1,864 | – | 7 | 0.69 | – | 0.01 |
| `df.sample(fraction=0.1, seed=1)` | 2,062 | – | 303 | 1.40 | – | 1.24 |
| `df.sample(fraction=1.0, shuffle=True, seed=1)` | 3,585 | – | 847 | 9.13 | – | 6.02 |
| `df.shift(1)` | 1,885 | 1,890 | 162 | 1.40 | 1.58 | 1.04 |
| `df.unique("key_low")` | 3,337 | 144 | 64 | 1.25 | 0.74 | 0.78 |
| `df.unique("user", keep="first", maintain_order=True)` | 4,350 | 1,125 | 195 | 3.83 | 7.43 | 2.13 |
| `df.unique()` | 7,527 | 4,229 | 119 | 6.34 | 4.55 | 1.28 |
| `df.n_unique("user")` | 2,007 | – | 189 | 7.84 | – | 1.29 |
| `df.n_unique()` | 6,850 | – | 26 | 6.24 | – | 0.12 |
| `df.select("key_high", "qty").is_duplicated()` | 4,638 | – | 164 | 2.78 | – | 1.17 |
| `df.select("key_high", "qty").is_unique()` | 4,767 | – | 165 | 2.64 | – | 1.10 |
| `df.drop_nulls()` | 3,179 | 1,820 | 116 | 1.81 | 1.61 | 1.20 |
| `df.drop_nans()` | 1,885 | 1,887 | 209 | 1.48 | 1.54 | 1.11 |
| `df.fill_null(0)` | 2,040 | 1,874 | 146 | 1.42 | 1.41 | 1.04 |
| `df.fill_null(strategy="forward")` | 3,215 | 1,881 | 322 | 1.87 | 1.66 | 1.29 |
| `df.fill_nan(0)` | 1,881 | 1,884 | 149 | 1.52 | 1.34 | 1.11 |
| `df.select("id", "price").interpolate()` | 2,306 | 345 | 261 | 1.13 | 0.34 | 0.33 |
| `df.null_count()` | 1,870 | 102 | 48 | 0.74 | 0.60 | 0.56 |
| `df.count()` | 1,874 | 110 | 48 | 0.74 | 0.56 | 0.55 |
| `df.select("price", "qty").sum()` | 1,873 | 33 | 22 | 0.69 | 0.10 | 0.12 |
| `df.select("price", "qty").mean()` | 1,869 | 36 | 21 | 0.78 | 0.11 | 0.11 |
| `df.select("price", "qty").median()` | 1,899 | 335 | 114 | 0.80 | 0.20 | 0.24 |
| `df.min()` | 1,871 | 122 | 56 | 0.91 | 0.67 | 0.62 |
| `df.max()` | 1,870 | 123 | 60 | 0.85 | 0.71 | 0.62 |
| `df.select("price", "qty").std()` | 1,869 | 37 | 25 | 0.79 | 0.12 | 0.11 |
| `df.select("price", "qty").var()` | 1,869 | 36 | 23 | 0.73 | 0.12 | 0.13 |
| `df.select("price", "qty").quantile(0.9)` | 1,894 | 340 | 114 | 0.79 | 0.19 | 0.23 |
| `df.select("price", "qty").product()` | 2,023 | – | 52 | 0.83 | – | 0.19 |
| `df.select("price", "qty", "key_low").drop_nulls().corr()` | 3,310 | – | 487 | 1.28 | – | 0.63 |
| `df.describe()` | 2,034 | 1,810 | 115 | 1.28 | 1.29 | 1.18 |
| `df.select("price", "qty", "key_low").sum_horizontal()` | 2,038 | – | 50 | 0.83 | – | 0.22 |
| `df.select("price", "qty", "key_low").mean_horizontal()` | 2,037 | – | 49 | 0.90 | – | 0.27 |
| `df.select("price", "qty", "key_low").min_horizontal()` | 2,040 | – | 48 | 0.81 | – | 0.20 |
| `df.select("price", "qty", "key_low").max_horizontal()` | 2,037 | – | 50 | 0.82 | – | 0.21 |
| `df.select("price", "qty", "key_low").fold(lambda a, b: a + b)` | 2,329 | – | 42 | 0.97 | – | 0.19 |
| `df.hash_rows()` | 2,163 | – | 280 | 1.03 | – | 0.99 |
| `df.equals(pl.read_parquet("fact.parquet"))` | 3,652 | – | 143 | 1.85 | – | 1.23 |
| `df.estimated_size()` | 1,870 | – | 63 | 0.75 | – | 0.55 |
| `df.rechunk()` | 3,234 | – | 112 | 1.43 | – | 0.90 |
| `df.shrink_to_fit()` | 3,195 | – | 112 | 1.90 | – | 0.92 |
| `df.glimpse(return_type="string")` | 1,870 | – | 10 | 0.72 | – | 0.02 |
| `df.pivot("key_low", index="category", values="price", aggregate_function="mean")` | 2,759 | – | 251 | 5.21 | – | 0.97 |
| `df.unpivot(on=["price", "qty"], index="id")` | 3,216 | 1,283 | 54 | 1.49 | 0.66 | 0.54 |
| `df.select("price").unstack(step=df.height // 10)` | 1,871 | – | 187 | 0.76 | – | 0.16 |
| `df.select("price", "qty").head(1000).transpose()` | 1,870 | – | 9 | 0.72 | – | 0.02 |
| `df.select("category").to_dummies()` | 5,720 | – | 432 | 3.35 | – | 2.82 |
| `nested.select("id", "numbers").explode("numbers")` | 3,141 | 583 | 95 | 1.91 | 0.46 | 0.40 |
| `nested.select("id", "point").unnest("point")` | 2,424 | 438 | 66 | 1.39 | 0.31 | 0.25 |
| `df.select("ts", "price").unique("ts", keep="first", maintain_order=True).upsample("ts", every="1s")` | 3,920 | – | 223 | 4.20 | – | 1.86 |
| `df.partition_by("category")` | 4,657 | – | 431 | 4.18 | – | 3.70 |
| `df.sql("SELECT category, MAX(price) FROM self GROUP BY category ORDER BY category")` | 1,874 | 121 | 42 | 0.79 | 0.20 | 0.20 |

</details>

<details>
<summary><b>Joins, and putting tables together</b> (23)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `df.join(dim, on="key_high")` | 3,552 | 1,985 | 231 | 3.09 | 1.96 | 1.52 |
| `df.join(dim, on="key_high", how="left")` | 2,911 | 2,400 | 226 | 2.71 | 2.05 | 1.62 |
| `df.join(dim, on="key_high", how="right")` | 3,938 | 2,018 | 674 | 4.18 | 1.96 | 4.15 ▲ |
| `df.join(dim, on="key_high", how="full")` | 4,156 | 2,607 | 717 | 5.66 | 2.53 | 2.68 |
| `df.join(dim, on="key_high", how="semi")` | 3,341 | 1,770 | 191 | 2.09 | 1.61 | 1.25 |
| `df.join(dim, on="key_high", how="anti")` | 2,330 | 1,106 | 177 | 1.32 | 1.02 | 1.01 |
| `df.head(10_000).join(dim.head(1_000), how="cross")` | 2,896 | 722 | 104 | 1.11 | 0.25 | 0.23 |
| `df.join(df.group_by("user").len(), on="user")` | 4,345 | 2,456 | 518 | 6.85 | 5.72 | 4.13 |
| `df.join_asof(df.gather_every(10).select("ts", last="price"), on="ts")` | 2,246 | 2,056 | 216 | 1.77 | 1.48 | 1.50 |
| `df.join_asof(df.gather_every(10).select("ts", "key_low", last="price"), on="ts", by="key_low")` | 2,273 | 2,221 | 248 | 2.09 | 2.29 | 2.03 |
| `df.join_where(pl.DataFrame({"low": [0, 90], "high": [10, 100]}), pl.col("qty") >= pl.col("low"), pl.col("qty") < pl.col("high"))` | 3,647 | 4,104 | 162 | 6.28 | 2.76 | 0.82 |
| `df.update(dim.select("key_high", price="weight"), on="key_high")` | 3,899 | 2,059 | 208 | 2.68 | 3.30 | 1.37 |
| `df.merge_sorted(df.gather_every(3), key="id")` | 4,671 | 3,917 | 533 | 3.63 | 2.79 | 3.27 ▲ |
| `df.vstack(df)` | 1,884 | – | 119 | 1.72 | – | 1.71 |
| `df.head(df.height // 2).extend(df.tail(df.height // 2))` | 2,611 | – | 144 | 1.54 | – | 0.94 |
| `pl.concat([df, df])` | 1,885 | 3,664 | 116 | 1.67 | 2.19 | 1.67 |
| `pl.concat([df, dim], how="diagonal")` | 1,963 | 1,967 | 154 | 1.37 | 1.29 | 1.05 |
| `pl.concat([df, dim], how="diagonal_relaxed")` | 1,972 | 1,967 | 158 | 1.33 | 1.31 | 1.04 |
| `pl.concat([df, df.select(double=pl.col("qty") * 2)], how="horizontal")` | 1,968 | 1,963 | 179 | 1.12 | 1.12 | 1.04 |
| `pl.concat([df.select("key_high", "price").unique("key_high", keep="first"), dim], how="align")` | 2,850 | 1,074 | 368 | 2.51 | 1.50 | 1.14 |
| `pl.union([df, df])` | 1,889 | 3,658 | 118 | 1.61 | 2.14 | 1.61 |
| `pl.merge_sorted([df, df.gather_every(3)], key="id")` | 4,666 | 3,976 | 531 | 3.26 | 2.36 | 2.80 ▲ |
| `pl.align_frames(df.select("id", "price"), df.gather_every(3).select("id", "qty"), on="id")` | 4,083 | 1,986 | 419 | 3.67 | 2.26 | 1.41 |

</details>

<details>
<summary><b>Groups: methods of <code>group_by</code></b> (24)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `df.group_by("key_low").agg(pl.col("price").mean(), pl.col("qty").sum(), pl.len())` | 3,361 | 63 | 36 | 0.75 | 0.18 | 0.17 |
| `df.group_by("category").agg(pl.col("price").mean(), pl.col("qty").sum(), pl.len())` | 1,883 | 137 | 58 | 0.67 | 0.22 | 0.20 |
| `df.group_by("key_low", "category").agg(pl.col("price").mean(), pl.len())` | 4,450 | 409 | 245 | 1.45 | 0.53 | 0.56 |
| `df.group_by("user").agg(pl.col("price").mean(), pl.len())` | 4,390 | 1,557 | 220 | 3.25 | 1.84 | 1.35 |
| `df.group_by("key_low").all()` | 4,694 | 3,980 | 796 | 3.16 | 3.35 | 3.07 |
| `df.group_by("key_low").first()` | 1,908 | 118 | 78 | 0.71 | 0.52 | 0.49 |
| `df.group_by("key_low").last()` | 3,368 | 166 | 81 | 0.87 | 0.70 | 0.57 |
| `df.group_by("key_low").head(2)` | 3,362 | 3,350 | 56 | 0.99 | 0.94 | 0.57 |
| `df.group_by("key_low").tail(2)` | 3,368 | 3,365 | 59 | 0.91 | 0.92 | 0.51 |
| `df.group_by("key_low").len()` | 1,871 | 33 | 23 | 0.68 | 0.08 | 0.10 |
| `df.select("key_low", "price", "qty").group_by("key_low").sum()` | 1,876 | 61 | 37 | 0.75 | 0.18 | 0.20 |
| `df.select("key_low", "price", "qty").group_by("key_low").mean()` | 2,305 | 64 | 36 | 0.72 | 0.18 | 0.18 |
| `df.select("key_low", "price", "qty").group_by("key_low").median()` | 2,301 | 833 | 128 | 0.98 | 0.52 | 0.39 |
| `df.select("key_low", "price", "qty").group_by("key_low").quantile(0.9)` | 2,301 | 838 | 126 | 1.07 | 0.55 | 0.40 |
| `df.group_by("key_low").min()` | 1,895 | 157 | 82 | 0.96 | 0.85 | 0.73 |
| `df.group_by("key_low").max()` | 1,896 | 170 | 82 | 0.99 | 0.80 | 0.79 |
| `df.group_by("key_low").n_unique()` | 3,358 | 4,514 | 583 | 2.71 | 6.01 | 2.20 |
| `df.group_by("key_high").having(pl.len() > 6).agg(pl.col("price").sum())` | 3,787 | 677 | 140 | 2.20 | 0.87 | 0.52 |
| `df.group_by("key_low").map_groups(lambda group: group.head(1))` | 3,648 | 3,450 | 447 | 7.17 | 2.10 | 1.35 |
| `[(key, group["qty"].sum()) for (key,), group in df.group_by("category", maintain_order=True)]` | 3,857 | – | 147 | 2.29 | – | 0.44 |
| `df.group_by("key_low", maintain_order=True).agg(pl.col("price").max())` | 1,875 | 54 | 39 | 0.69 | 0.16 | 0.18 |
| `df.group_by_dynamic("ts", every="1h").agg(pl.col("price").max())` | 3,240 | 70 | 37 | 0.90 | 0.27 | 0.22 |
| `df.group_by_dynamic("ts", every="1d", group_by="category").agg(pl.col("price").max())` | 6,117 | 2,972 | 345 | 8.85 | 7.51 | 0.87 |
| `df.rolling("ts", period="1m").agg(pl.col("price").max())` | 3,567 | 361 | 157 | 1.87 | 0.80 | 0.86 |

</details>

<details>
<summary><b>Statistics of 500 groups, <code>df.group_by("key_low").agg(…)</code></b> (46)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").sum()` | 3,365 | 54 | 33 | 0.72 | 0.16 | 0.18 |
| `pl.col("price").mean()` | 3,353 | 53 | 35 | 0.76 | 0.17 | 0.17 |
| `pl.col("price").median()` | 3,360 | 680 | 95 | 1.14 | 0.45 | 0.28 |
| `pl.col("price").min()` | 1,875 | 57 | 36 | 0.71 | 0.18 | 0.18 |
| `pl.col("price").max()` | 1,873 | 52 | 36 | 0.71 | 0.15 | 0.18 |
| `pl.col("price").std()` | 3,363 | 56 | 34 | 1.16 | 0.16 | 0.15 |
| `pl.col("price").var()` | 3,357 | 52 | 33 | 1.10 | 0.16 | 0.15 |
| `pl.col("price").quantile(0.9)` | 3,359 | 679 | 95 | 1.14 | 0.43 | 0.31 |
| `pl.col("price").skew()` | 3,356 | 55 | 34 | 1.22 | 0.14 | 0.14 |
| `pl.col("price").kurtosis()` | 3,359 | 56 | 34 | 1.32 | 0.18 | 0.15 |
| `pl.col("price").product()` | 3,484 | 827 | 95 | 1.26 | 0.60 | 0.30 |
| `pl.col("price").count()` | 3,367 | 52 | 35 | 0.87 | 0.16 | 0.13 |
| `pl.col("price").null_count()` | 3,363 | 49 | 35 | 0.83 | 0.12 | 0.14 |
| `pl.col("price").has_nulls()` | 3,367 | 52 | 34 | 0.82 | 0.12 | 0.15 |
| `pl.col("price").n_unique()` | 3,363 | 410 | 144 | 1.21 | 0.59 | 0.41 |
| `pl.col("price").approx_n_unique()` | 3,485 | 55 | 95 ▲ | 1.29 | 0.17 | 0.28 ▲ |
| `pl.col("price").first()` | 1,875 | 52 | 32 | 0.64 | 0.14 | 0.17 |
| `pl.col("price").last()` | 3,358 | 54 | 33 | 0.94 | 0.16 | 0.15 |
| `pl.col("price").arg_min()` | 3,357 | 677 | 95 | 1.10 | 0.41 | 0.30 |
| `pl.col("price").arg_max()` | 3,364 | 678 | 94 | 1.05 | 0.39 | 0.31 |
| `pl.col("price").min_by("id")` | 3,360 | 136 | 48 | 1.01 | 0.22 | 0.20 |
| `pl.col("price").max_by("id")` | 3,362 | 145 | 51 | 1.02 | 0.22 | 0.27 |
| `pl.col("price").sort_by("ts").last()` | 3,359 | 72 | 44 | 0.96 | 0.24 | 0.25 |
| `pl.col("price").top_k(3)` | 3,488 | 823 | 97 | 1.39 | 0.69 | 0.30 |
| `pl.col("price").bottom_k(3)` | 3,495 | 827 | 96 | 1.22 | 0.57 | 0.26 |
| `pl.col("price").head(3)` | 3,361 | 678 | 30 | 0.81 | 0.31 | 0.14 |
| `pl.col("price").tail(3)` | 3,355 | 679 | 33 | 0.98 | 0.32 | 0.14 |
| `pl.col("price").implode()` | 3,635 | 955 | 179 | 1.34 | 0.69 | 0.46 |
| `pl.col("price").sort()` | 3,687 | 837 | 168 | 1.73 | 1.13 | 0.60 |
| `pl.col("price").cum_sum()` | 3,893 | 1,244 | 203 | 1.57 | 0.84 | 0.54 |
| `pl.col("price").rank()` | 3,923 | 1,076 | 182 | 1.83 | 1.28 | 0.71 |
| `pl.col("price").filter(pl.col("qty") > 50).sum()` | 1,883 | 105 | 48 | 0.69 | 0.16 | 0.20 |
| `(pl.col("price") * pl.col("qty")).sum()` | 1,900 | 59 | 37 | 0.80 | 0.18 | 0.20 |
| `(pl.col("qty") > 98).any()` | 3,363 | 42 | 27 | 0.99 | 0.09 | 0.12 |
| `(pl.col("qty") > 1).all()` | 3,363 | 42 | 27 | 0.96 | 0.10 | 0.11 |
| `pl.col("qty").mode().min()` | 3,416 | 530 | 69 | 1.26 | 0.46 | 0.23 |
| `pl.col("qty").entropy()` | 3,425 | 50 | 36 | 1.10 | 0.14 | 0.13 |
| `pl.col("qty").bitwise_and()` | 3,367 | 44 | 27 | 0.92 | 0.09 | 0.11 |
| `pl.col("qty").bitwise_or()` | 3,365 | 44 | 28 | 0.89 | 0.10 | 0.11 |
| `pl.col("qty").bitwise_xor()` | 3,362 | 49 | 28 | 0.96 | 0.09 | 0.11 |
| `pl.corr("price", "qty")` | 3,783 | 70 | 125 ▲ | 1.60 | 0.17 | 0.30 ▲ |
| `pl.cov("price", "qty")` | 3,777 | 76 | 126 ▲ | 1.61 | 0.18 | 0.32 ▲ |
| `pl.col("category").n_unique()` | 3,376 | 561 | 192 | 0.97 | 0.29 | 0.40 ▲ |
| `pl.col("category").max()` | 3,365 | 53 | 37 | 0.64 | 0.12 | 0.12 |
| `pl.col("category").first()` | 1,877 | 52 | 33 | 0.61 | 0.10 | 0.11 |
| `pl.len()` | 1,875 | 32 | 23 | 0.76 | 0.08 | 0.09 |

</details>

<details>
<summary><b>Statistics of 5 million groups, <code>df.group_by("key_high").agg(…)</code></b> (46)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").sum()` | 3,807 | 625 | 157 | 2.00 | 0.69 | 0.63 |
| `pl.col("price").mean()` | 3,760 | 662 | 154 | 2.03 | 0.78 | 0.63 |
| `pl.col("price").median()` | 3,756 | 1,169 | 147 | 2.04 | 1.64 | 0.69 |
| `pl.col("price").min()` | 3,796 | 625 | 143 | 2.03 | 0.76 | 0.56 |
| `pl.col("price").max()` | 3,819 | 608 | 147 | 1.80 | 0.74 | 0.52 |
| `pl.col("price").std()` | 3,803 | 702 | 155 | 1.98 | 0.85 | 0.64 |
| `pl.col("price").var()` | 3,761 | 702 | 156 | 2.02 | 0.75 | 0.64 |
| `pl.col("price").quantile(0.9)` | 3,747 | 1,163 | 144 | 2.21 | 1.62 | 0.63 |
| `pl.col("price").skew()` | 3,806 | 737 | 155 | 2.02 | 0.78 | 0.67 |
| `pl.col("price").kurtosis()` | 3,805 | 774 | 156 | 2.00 | 0.74 | 0.58 |
| `pl.col("price").product()` | 5,441 | 2,733 | 163 | 4.34 | 3.96 | 1.49 |
| `pl.col("price").count()` | 3,815 | 625 | 152 | 1.56 | 0.67 | 0.45 |
| `pl.col("price").null_count()` | 3,737 | 619 | 158 | 1.79 | 0.54 | 0.50 |
| `pl.col("price").has_nulls()` | 3,724 | 582 | 149 | 1.89 | 0.51 | 0.55 |
| `pl.col("price").n_unique()` | 3,817 | 1,021 | 156 | 2.56 | 1.37 | 0.66 |
| `pl.col("price").approx_n_unique()` | 5,413 | 1,765 | 167 | 45.47 | 1.06 | 0.85 |
| `pl.col("price").first()` | 3,779 | 1,028 | 152 | 2.01 | 0.77 | 0.60 |
| `pl.col("price").last()` | 3,743 | 1,016 | 152 | 1.95 | 0.81 | 0.62 |
| `pl.col("price").arg_min()` | 3,761 | 1,199 | 149 | 2.11 | 1.48 | 0.68 |
| `pl.col("price").arg_max()` | 3,740 | 1,141 | 151 | 2.00 | 1.45 | 0.64 |
| `pl.col("price").min_by("id")` | 3,800 | 896 | 202 | 2.24 | 0.93 | 0.86 |
| `pl.col("price").max_by("id")` | 3,749 | 899 | 202 | 2.38 | 0.98 | 0.82 |
| `pl.col("price").sort_by("ts").last()` | 3,756 | 890 | 251 | 2.17 | 1.06 | 0.89 |
| `pl.col("price").top_k(3)` | 3,794 | 1,181 | 253 | 7.80 | 8.92 | 2.91 |
| `pl.col("price").bottom_k(3)` | 3,818 | 1,163 | 241 | 8.97 | 7.48 | 2.75 |
| `pl.col("price").head(3)` | 3,802 | 1,164 | 233 | 2.50 | 1.86 | 0.75 |
| `pl.col("price").tail(3)` | 3,797 | 1,160 | 235 | 2.43 | 1.75 | 0.72 |
| `pl.col("price").implode()` | 3,812 | 1,201 | 226 | 2.16 | 1.81 | 0.78 |
| `pl.col("price").sort()` | 3,880 | 1,181 | 235 | 3.48 | 2.95 | 1.49 |
| `pl.col("price").cum_sum()` | 5,783 | 3,080 | 257 | 4.77 | 4.32 | 1.49 |
| `pl.col("price").rank()` | 5,737 | 3,030 | 225 | 5.83 | 5.36 | 3.08 |
| `pl.col("price").filter(pl.col("qty") > 50).sum()` | 3,802 | 669 | 192 | 2.02 | 0.79 | 0.75 |
| `(pl.col("price") * pl.col("qty")).sum()` | 4,036 | 627 | 190 | 2.10 | 0.63 | 0.68 |
| `(pl.col("qty") > 98).any()` | 3,809 | 439 | 123 | 1.90 | 0.52 | 0.42 |
| `(pl.col("qty") > 1).all()` | 3,826 | 438 | 124 | 1.92 | 0.51 | 0.46 |
| `pl.col("qty").mode().min()` | 5,458 | 2,667 | 126 | 5.38 | 4.70 | 1.98 |
| `pl.col("qty").entropy()` | 5,357 | 588 | 132 | 4.44 | 0.58 | 0.58 |
| `pl.col("qty").bitwise_and()` | 3,794 | 531 | 121 | 2.60 | 0.56 | 0.46 |
| `pl.col("qty").bitwise_or()` | 3,775 | 531 | 130 | 2.55 | 0.63 | 0.48 |
| `pl.col("qty").bitwise_xor()` | 3,795 | 529 | 131 | 2.66 | 0.65 | 0.49 |
| `pl.corr("price", "qty")` | 3,996 | 904 | 195 | 7.27 | 0.99 | 0.72 |
| `pl.cov("price", "qty")` | 3,997 | 830 | 190 | 6.63 | 0.90 | 0.76 |
| `pl.col("category").n_unique()` | 3,767 | 1,998 | 164 | 2.37 | 1.82 | 0.73 |
| `pl.col("category").max()` | 3,801 | 1,003 | 153 | 2.25 | 1.24 | 0.66 |
| `pl.col("category").first()` | 3,776 | 1,568 | 163 | 1.96 | 1.43 | 0.60 |
| `pl.len()` | 3,705 | 477 | 128 | 1.92 | 0.58 | 0.31 |

</details>

<details>
<summary><b>Window functions, <code>df.select(…)</code></b> (17)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").sum().over("key_low")` | 2,150 | 488 | 85 | 1.09 | 0.29 | 0.31 |
| `pl.col("price").mean().over("key_low")` | 2,152 | 487 | 86 | 1.07 | 0.30 | 0.32 |
| `pl.col("price").median().over("key_low")` | 2,152 | 606 | 156 | 1.00 | 0.58 | 0.63 |
| `pl.col("price").max().over("key_low")` | 2,150 | 484 | 83 | 1.07 | 0.29 | 0.32 |
| `pl.col("price").max().over("key_high")` | 2,585 | 759 | 486 | 2.05 | 0.71 | 0.91 ▲ |
| `pl.col("price").max().over("user")` | 2,988 | 1,506 | 506 | 2.72 | 1.72 | 2.02 ▲ |
| `pl.col("price").max().over("key_low", "category")` | 3,206 | 1,135 | 321 | 1.58 | 0.65 | 0.74 |
| `pl.col("price").first().over("key_low", order_by="id")` | 2,237 | 1,286 | 219 | 1.14 | 0.82 | 0.73 |
| `pl.col("price").rank().over("key_low")` | 2,576 | 1,040 | 196 | 2.12 | 1.15 | 1.13 |
| `pl.col("price").cum_sum().over("key_low")` | 2,626 | 1,065 | 238 | 1.52 | 0.69 | 0.79 |
| `pl.col("price").shift(1).over("key_low")` | 2,578 | 1,056 | 174 | 1.49 | 0.67 | 0.61 |
| `pl.col("price").diff().over("key_high")` | 2,661 | 1,010 | 285 | 9.56 | 3.19 | 1.02 |
| `pl.col("price").rolling_mean(10).over("key_low")` | 2,649 | 1,057 | 252 | 1.59 | 0.64 | 0.81 ▲ |
| `pl.col("price").n_unique().over("key_low")` | 2,155 | 419 | 151 | 1.19 | 0.51 | 0.47 |
| `pl.col("price").fill_null(strategy="forward").over("key_low")` | 2,578 | 1,005 | 162 | 1.37 | 0.49 | 0.49 |
| `pl.col("price") / pl.col("price").sum().over("key_low")` | 2,286 | 491 | 221 | 1.02 | 0.30 | 0.30 |
| `pl.len().over("key_low")` | 2,077 | 289 | 64 | 0.73 | 0.18 | 0.15 |

</details>

<details>
<summary><b>Expressions: arithmetic, <code>df.select(…)</code></b> (47)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price") + pl.col("qty")` | 2,028 | 186 | 35 | 0.61 | 0.17 | 0.16 |
| `pl.col("price") - pl.col("qty")` | 2,032 | 186 | 35 | 0.55 | 0.16 | 0.15 |
| `pl.col("price") * pl.col("qty")` | 2,031 | 187 | 35 | 0.58 | 0.15 | 0.15 |
| `pl.col("price") / pl.col("qty")` | 2,036 | 190 | 36 | 0.56 | 0.15 | 0.17 |
| `pl.col("price") // pl.col("qty")` | 2,038 | 190 | 36 | 0.62 | 0.15 | 0.16 |
| `pl.col("price").truncdiv(pl.col("qty"))` | 2,033 | 189 | 36 | 0.59 | 0.16 | 0.17 |
| `pl.col("id") % pl.col("qty")` | 2,033 | 186 | 37 | 0.66 | 0.17 | 0.16 |
| `pl.col("price") ** 2` | 2,032 | 184 | 34 | 0.63 | 0.14 | 0.15 |
| `-pl.col("price")` | 2,027 | 184 | 33 | 0.56 | 0.15 | 0.14 |
| `pl.col("price").abs()` | 2,067 | 184 | 32 | 0.63 | 0.15 | 0.15 |
| `pl.col("price").sign()` | 2,028 | 183 | 34 | 0.69 | 0.16 | 0.16 |
| `pl.col("price").sqrt()` | 2,024 | 182 | 32 | 0.72 | 0.15 | 0.17 |
| `pl.col("price").cbrt()` | 2,020 | 185 | 28 | 0.80 | 0.21 | 0.22 |
| `pl.col("qty").exp()` | 2,029 | 181 | 26 | 0.65 | 0.13 | 0.11 |
| `pl.col("price").log()` | 2,028 | 184 | 32 | 0.62 | 0.16 | 0.16 |
| `pl.col("price").log10()` | 2,025 | 184 | 29 | 0.69 | 0.19 | 0.17 |
| `pl.col("price").log1p()` | 2,026 | 185 | 30 | 0.79 | 0.21 | 0.22 |
| `pl.col("qty").x_log_y(pl.col("price"))` | 2,027 | 214 | 40 | 0.76 | 0.21 | 0.20 |
| `pl.col("price").round(1)` | 2,027 | 185 | 32 | 0.72 | 0.17 | 0.16 |
| `pl.col("price").round_sig_figs(2)` | 2,020 | 186 | 27 | 0.88 | 0.28 | 0.30 |
| `pl.col("price").floor()` | 2,029 | 184 | 32 | 0.71 | 0.17 | 0.16 |
| `pl.col("price").ceil()` | 2,025 | 184 | 33 | 0.73 | 0.16 | 0.16 |
| `pl.col("price").truncate(1)` | 2,025 | 185 | 32 | 0.75 | 0.17 | 0.17 |
| `pl.col("price").clip(1, 50)` | 2,027 | 186 | 33 | 0.74 | 0.18 | 0.18 |
| `pl.col("price").sin()` | 2,025 | 185 | 28 | 0.72 | 0.25 | 0.24 |
| `pl.col("price").cos()` | 2,024 | 185 | 29 | 0.73 | 0.25 | 0.23 |
| `pl.col("price").tan()` | 2,020 | 185 | 28 | 0.84 | 0.27 | 0.27 |
| `pl.col("price").cot()` | 2,022 | 186 | 28 | 0.79 | 0.28 | 0.27 |
| `(pl.col("qty") / 100).arcsin()` | 2,041 | 190 | 30 | 0.66 | 0.17 | 0.17 |
| `(pl.col("qty") / 100).arccos()` | 2,041 | 192 | 29 | 0.68 | 0.16 | 0.18 |
| `pl.col("price").arctan()` | 2,029 | 184 | 33 | 0.61 | 0.18 | 0.20 |
| `(pl.col("qty") / 100).sinh()` | 2,038 | 189 | 29 | 0.63 | 0.15 | 0.16 |
| `(pl.col("qty") / 100).cosh()` | 2,040 | 191 | 30 | 0.65 | 0.15 | 0.15 |
| `pl.col("price").tanh()` | 2,025 | 186 | 28 | 0.64 | 0.21 | 0.20 |
| `pl.col("price").arcsinh()` | 2,025 | 184 | 30 | 0.70 | 0.21 | 0.19 |
| `pl.col("qty").arccosh()` | 2,034 | 182 | 29 | 0.72 | 0.15 | 0.13 |
| `(pl.col("qty") / 100).arctanh()` | 2,039 | 190 | 30 | 0.73 | 0.18 | 0.19 |
| `pl.col("price").degrees()` | 2,026 | 183 | 34 | 0.69 | 0.16 | 0.14 |
| `pl.col("price").radians()` | 2,025 | 184 | 32 | 0.59 | 0.16 | 0.16 |
| `(pl.col("qty") / 100).erf()` | 2,039 | 193 | 30 | 0.68 | 0.14 | 0.13 |
| `(pl.col("qty") / 100).erfc()` | 2,043 | 189 | 30 | 0.82 | 0.15 | 0.13 |
| `pl.col("id").bitwise_count_ones()` | 1,949 | 114 | 25 | 0.70 | 0.14 | 0.14 |
| `pl.col("id").bitwise_count_zeros()` | 1,950 | 114 | 26 | 0.72 | 0.14 | 0.14 |
| `pl.col("id").bitwise_leading_ones()` | 1,953 | 111 | 25 | 0.62 | 0.14 | 0.14 |
| `pl.col("id").bitwise_leading_zeros()` | 1,945 | 112 | 25 | 0.59 | 0.13 | 0.14 |
| `pl.col("id").bitwise_trailing_ones()` | 1,948 | 114 | 25 | 0.72 | 0.12 | 0.13 |
| `pl.col("id").bitwise_trailing_zeros()` | 1,952 | 113 | 26 | 0.69 | 0.14 | 0.14 |

</details>

<details>
<summary><b>Expressions: comparisons and conditions, <code>df.select(…)</code></b> (27)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("qty") == 50` | 1,870 | 23 | 14 | 0.59 | 0.07 | 0.06 |
| `pl.col("qty") != 50` | 1,876 | 26 | 13 | 0.63 | 0.04 | 0.06 |
| `pl.col("price") < 50` | 1,874 | 36 | 21 | 0.62 | 0.12 | 0.13 |
| `pl.col("price") <= 50` | 1,874 | 36 | 20 | 0.64 | 0.13 | 0.13 |
| `pl.col("price") > 50` | 1,871 | 35 | 21 | 0.65 | 0.12 | 0.15 |
| `pl.col("price") >= 50` | 1,870 | 36 | 21 | 0.70 | 0.12 | 0.14 |
| `pl.col("price").eq_missing(pl.col("qty"))` | 1,875 | 38 | 23 | 0.70 | 0.14 | 0.15 |
| `pl.col("price").ne_missing(pl.col("qty"))` | 1,880 | 37 | 24 | 0.61 | 0.13 | 0.15 |
| `(pl.col("price") > 50) & (pl.col("qty") > 50)` | 1,879 | 40 | 23 | 0.69 | 0.12 | 0.16 |
| `(pl.col("price") > 50) \| (pl.col("qty") > 50)` | 1,877 | 42 | 23 | 0.66 | 0.11 | 0.14 |
| `(pl.col("price") > 50) ^ (pl.col("qty") > 50)` | 1,879 | 40 | 25 | 0.58 | 0.13 | 0.13 |
| `~(pl.col("price") > 50)` | 1,874 | 36 | 21 | 0.64 | 0.12 | 0.14 |
| `pl.col("price").is_between(10, 50)` | 1,878 | 35 | 21 | 0.60 | 0.14 | 0.15 |
| `pl.col("price").is_close(pl.col("qty"), abs_tol=0.5)` | 1,874 | 45 | 24 | 0.60 | 0.16 | 0.18 |
| `pl.col("key_low").is_in([1, 2, 3])` | 1,874 | 26 | 16 | 0.60 | 0.06 | 0.07 |
| `pl.col("category").is_in(["category_1", "category_2"])` | 1,877 | 27 | 17 | 0.73 | 0.07 | 0.08 |
| `pl.col("price").is_null()` | 1,872 | 33 | 20 | 0.69 | 0.13 | 0.13 |
| `pl.col("price").is_not_null()` | 1,870 | 33 | 20 | 0.72 | 0.13 | 0.12 |
| `pl.col("price").is_nan()` | 1,871 | 32 | 22 | 0.63 | 0.12 | 0.14 |
| `pl.col("price").is_not_nan()` | 1,872 | 33 | 20 | 0.56 | 0.12 | 0.13 |
| `pl.col("price").is_finite()` | 1,875 | 36 | 21 | 0.56 | 0.13 | 0.15 |
| `pl.col("price").is_infinite()` | 1,875 | 36 | 20 | 0.53 | 0.13 | 0.14 |
| `pl.col("user").is_duplicated()` | 2,105 | 1,021 | 189 | 4.18 | 4.48 | 1.03 |
| `pl.col("user").is_unique()` | 2,108 | 1,022 | 191 | 4.37 | 3.94 | 0.95 |
| `pl.col("user").is_first_distinct()` | 2,018 | 594 | 189 | 3.66 | 3.95 | 0.91 |
| `pl.col("user").is_last_distinct()` | 2,314 | 1,232 | 191 | 4.06 | 3.76 | 1.03 |
| `pl.when(pl.col("price") > 50).then("price").otherwise("qty")` | 2,043 | 192 | 37 | 0.64 | 0.18 | 0.17 |

</details>

<details>
<summary><b>Expressions: statistics of a column, <code>df.select(…)</code></b> (48)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").sum()` | 1,876 | 30 | 20 | 0.54 | 0.09 | 0.08 |
| `pl.col("price").mean()` | 1,866 | 30 | 19 | 0.69 | 0.11 | 0.09 |
| `pl.col("price").median()` | 1,890 | 193 | 57 | 0.69 | 0.15 | 0.13 |
| `pl.col("price").min()` | 1,874 | 27 | 19 | 0.61 | 0.11 | 0.11 |
| `pl.col("user").min()` | 1,871 | 71 | 52 | 0.57 | 0.20 | 0.17 |
| `pl.col("price").max()` | 1,870 | 29 | 20 | 0.52 | 0.10 | 0.10 |
| `pl.col("user").max()` | 1,874 | 67 | 46 | 0.60 | 0.19 | 0.15 |
| `pl.col("price").std()` | 1,867 | 30 | 19 | 0.67 | 0.11 | 0.12 |
| `pl.col("price").var()` | 1,868 | 34 | 20 | 0.68 | 0.10 | 0.12 |
| `pl.col("price").quantile(0.9)` | 1,888 | 191 | 55 | 0.62 | 0.15 | 0.10 |
| `pl.col("price").approx_quantile(0.9)` | 2,163 | 49 | 23 | 0.86 | 0.26 | 0.29 |
| `pl.col("price").skew()` | 1,867 | 34 | 20 | 0.67 | 0.13 | 0.10 |
| `pl.col("price").kurtosis()` | 1,868 | 34 | 20 | 0.72 | 0.12 | 0.11 |
| `pl.col("price").product()` | 1,869 | 175 | 30 | 0.64 | 0.16 | 0.15 |
| `pl.col("qty").entropy()` | 2,172 | 38 | 25 | 0.80 | 0.08 | 0.08 |
| `pl.col("price").count()` | 1,871 | 29 | 18 | 0.60 | 0.10 | 0.10 |
| `pl.col("price").len()` | 1,870 | 6 | 5 | 0.63 | 0.01 | 0.00 |
| `pl.col("price").null_count()` | 1,872 | 29 | 20 | 0.62 | 0.10 | 0.08 |
| `pl.col("price").has_nulls()` | 1,871 | 28 | 17 | 0.61 | 0.09 | 0.09 |
| `pl.col("price").is_empty()` | 1,867 | 28 | 20 | 0.60 | 0.09 | 0.10 |
| `pl.col("ts").is_sorted()` | 1,870 | 35 | 23 | 0.55 | 0.11 | 0.12 |
| `pl.col("price").n_unique()` | 2,021 | 57 | 40 | 0.96 | 0.16 | 0.18 |
| `pl.col("key_high").n_unique()` | 2,022 | 429 | 111 | 0.88 | 0.44 | 0.28 |
| `pl.col("user").n_unique()` | 2,011 | 1,329 | 174 | 3.57 | 1.63 | 0.66 |
| `pl.col("user").approx_n_unique()` | 1,868 | 74 | 61 | 0.85 | 0.22 | 0.28 |
| `pl.col("price").nan_min()` | 1,870 | 29 | 20 | 0.68 | 0.12 | 0.11 |
| `pl.col("price").nan_max()` | 1,872 | 30 | 20 | 0.67 | 0.11 | 0.12 |
| `pl.col("id").min_by("price")` | 1,865 | 38 | 25 | 0.65 | 0.17 | 0.17 |
| `pl.col("id").max_by("price")` | 1,871 | 38 | 26 | 0.66 | 0.16 | 0.16 |
| `pl.col("price").arg_min()` | 1,872 | 36 | 22 | 0.69 | 0.11 | 0.11 |
| `pl.col("price").arg_max()` | 1,872 | 36 | 23 | 0.67 | 0.11 | 0.12 |
| `pl.col("price").first()` | 1,870 | 9 | 7 | 0.65 | 0.01 | 0.01 |
| `pl.col("price").last()` | 1,868 | 8 | 6 | 0.65 | 0.01 | 0.01 |
| `pl.col("price").max().item()` | 1,865 | 29 | 21 | 0.66 | 0.10 | 0.11 |
| `pl.col("key_low").mode()` | 1,998 | 32 | 25 | 0.73 | 0.08 | 0.10 |
| `(pl.col("qty") > 98).any()` | 1,874 | 22 | 12 | 0.63 | 0.05 | 0.04 |
| `(pl.col("qty") > 0).all()` | 1,874 | 21 | 12 | 0.68 | 0.04 | 0.04 |
| `pl.col("qty").bitwise_and()` | 1,870 | 20 | 10 | 0.66 | 0.04 | 0.02 |
| `pl.col("qty").bitwise_or()` | 1,870 | 18 | 11 | 0.71 | 0.04 | 0.04 |
| `pl.col("qty").bitwise_xor()` | 1,868 | 20 | 11 | 0.69 | 0.03 | 0.04 |
| `pl.col("price").dot(pl.col("qty"))` | 2,024 | 34 | 23 | 0.76 | 0.12 | 0.12 |
| `pl.col("id").index_of(1000)` | 1,870 | 32 | 21 | 0.63 | 0.11 | 0.10 |
| `pl.col("id").search_sorted(1000)` | 1,868 | 175 | 168 | 0.63 | 0.10 | 0.11 |
| `pl.col("price").hist(bin_count=20)` | 1,870 | 175 | 170 | 0.87 | 0.25 | 0.28 |
| `pl.col("price").implode()` | 2,174 | 480 | 367 | 0.80 | 0.23 | 0.24 |
| `pl.corr("price", "qty")` | 2,019 | 39 | 25 | 0.86 | 0.11 | 0.13 |
| `pl.corr("price", "qty", method="spearman")` | 3,304 | 1,706 | 297 | 4.00 | 3.47 | 1.15 |
| `pl.cov("price", "qty")` | 2,022 | 40 | 25 | 0.85 | 0.13 | 0.12 |

</details>

<details>
<summary><b>Expressions: order and selection, <code>df.select(…)</code></b> (38)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").sort()` | 2,019 | 519 | 57 | 1.01 | 0.33 | 0.24 |
| `pl.col("user").sort()` | 2,453 | 1,449 | 352 | 5.72 | 3.36 | 1.76 |
| `pl.col("price").sort_by("key_high", "id")` | 3,450 | 2,378 | 236 | 3.69 | 3.94 | 1.18 |
| `pl.col("price").arg_sort()` | 2,465 | 828 | 174 | 1.70 | 1.09 | 0.70 |
| `pl.col("price").rank()` | 2,399 | 757 | 193 | 3.54 | 3.18 | 0.96 |
| `pl.col("price").rank("dense")` | 2,400 | 757 | 194 | 3.57 | 3.00 | 0.97 |
| `pl.col("price").top_k(100)` | 2,161 | 34 | 24 | 0.96 | 0.12 | 0.14 |
| `pl.col("price").bottom_k(100)` | 2,162 | 34 | 25 | 0.85 | 0.13 | 0.13 |
| `pl.col("id").top_k_by(["price", "id"], 100)` | 2,939 | 53 | 43 | 1.82 | 0.21 | 0.21 |
| `pl.col("id").bottom_k_by(["price", "id"], 100)` | 3,089 | 57 | 42 | 1.72 | 0.21 | 0.20 |
| `pl.col("key_high").unique()` | 2,042 | 434 | 124 | 1.06 | 0.50 | 0.42 |
| `pl.col("user").unique()` | 2,093 | 1,319 | 291 | 5.28 | 2.24 | 1.33 |
| `pl.col("user").unique(maintain_order=True)` | 2,024 | 831 | 230 | 5.36 | 5.88 | 1.23 |
| `pl.col("key_high").arg_unique()` | 1,999 | 838 | 140 | 1.70 | 0.89 | 0.39 |
| `pl.col("key_high").unique_counts()` | 2,158 | 1,050 | 143 | 4.25 | 1.04 | 0.43 |
| `pl.col("category").value_counts()` | 2,382 | 34 | 31 | 1.50 | 0.08 | 0.10 |
| `pl.col("key_high").value_counts()` | 2,311 | 477 | 128 | 3.48 | 0.60 | 0.36 |
| `pl.col("price").filter(pl.col("qty") > 50)` | 1,947 | 112 | 94 | 0.73 | 0.17 | 0.17 |
| `(pl.col("price") > 50).arg_true()` | 1,885 | 45 | 38 | 0.78 | 0.13 | 0.11 |
| `pl.col("price").head(1000)` | 1,867 | 10 | 10 | 0.72 | 0.01 | 0.01 |
| `pl.col("price").tail(1000)` | 1,869 | 10 | 9 | 0.67 | 0.02 | 0.01 |
| `pl.col("price").limit(1000)` | 1,868 | 10 | 10 | 0.70 | 0.02 | 0.02 |
| `pl.col("price").slice(1000, 1_000_000)` | 1,872 | 26 | 23 | 0.65 | 0.03 | 0.03 |
| `pl.col("price").get(1000)` | 1,871 | 329 | 23 | 0.62 | 0.16 | 0.03 |
| `pl.col("price").gather(pl.col("key_high"))` | 2,043 | 529 | 203 | 2.44 | 0.43 | 0.51 |
| `pl.col("price").gather_every(3)` | 1,941 | 86 | 34 | 0.88 | 0.14 | 0.13 |
| `pl.col("price").reverse()` | 2,017 | 269 | 89 | 0.89 | 0.27 | 0.34 |
| `pl.col("price").sample(fraction=0.1, seed=1)` | 1,951 | 268 | 155 | 0.89 | 0.37 | 0.25 |
| `pl.col("price").shuffle(seed=1)` | 2,034 | 400 | 192 | 3.06 | 2.55 | 1.03 |
| `pl.col("price").append(pl.col("qty").cast(pl.Float64))` | 2,026 | 471 | 37 | 0.79 | 0.26 | 0.23 |
| `pl.col("price").extend_constant(0.0, 1000)` | 1,871 | 178 | 32 | 0.62 | 0.15 | 0.15 |
| `pl.col("qty").repeat_by(3)` | 2,316 | 472 | 55 | 1.01 | 0.29 | 0.30 |
| `pl.col("id").reshape((-1, 4))` | 2,022 | 330 | 324 | 0.78 | 0.21 | 0.19 |
| `pl.col("qty").rle()` | 2,070 | 185 | 91 | 1.11 | 0.19 | 0.21 |
| `pl.col("qty").rle_id()` | 1,948 | 122 | 25 | 0.83 | 0.18 | 0.12 |
| `pl.col("price").peak_max()` | 2,035 | 38 | 33 | 0.88 | 0.12 | 0.17 |
| `pl.col("price").peak_min()` | 2,038 | 43 | 33 | 0.89 | 0.14 | 0.18 |
| `pl.col("qty").implode().explode()` | 1,947 | 167 | 109 | 0.78 | 0.11 | 0.16 |

</details>

<details>
<summary><b>Expressions: running and moving values, <code>df.select(…)</code></b> (39)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").cum_sum()` | 2,014 | 190 | 44 | 0.94 | 0.22 | 0.20 |
| `pl.col("price").cum_min()` | 2,018 | 189 | 48 | 0.93 | 0.25 | 0.22 |
| `pl.col("price").cum_max()` | 2,013 | 189 | 48 | 0.95 | 0.24 | 0.22 |
| `pl.col("price").cum_count()` | 1,945 | 113 | 38 | 0.85 | 0.14 | 0.14 |
| `pl.col("price").cum_prod()` | 2,020 | 190 | 46 | 0.95 | 0.20 | 0.18 |
| `pl.col("qty").head(10_000).cumulative_eval(pl.element().max())` | 1,870 | 11 | 11 | 0.72 | 0.01 | 0.01 |
| `pl.col("price").diff()` | 2,181 | 192 | 157 | 0.93 | 0.20 | 0.20 |
| `pl.col("price").pct_change()` | 2,332 | 646 | 210 | 0.86 | 0.40 | 0.28 |
| `pl.col("price").shift(1)` | 1,872 | 178 | 42 | 0.69 | 0.19 | 0.20 |
| `pl.col("price").max().rolling("ts", period="1m")` | 2,461 | 267 | 90 | 1.68 | 0.83 | 0.79 |
| `pl.col("price").rolling_sum(10, min_samples=1)` | 2,159 | 187 | 43 | 1.10 | 0.22 | 0.19 |
| `pl.col("price").rolling_mean(10, min_samples=1)` | 2,164 | 189 | 44 | 1.06 | 0.23 | 0.19 |
| `pl.col("price").rolling_median(10, min_samples=1)` | 2,113 | 195 | 41 | 4.40 | 1.08 | 1.22 |
| `pl.col("price").rolling_min(10, min_samples=1)` | 2,170 | 190 | 44 | 0.90 | 0.17 | 0.16 |
| `pl.col("price").rolling_max(10, min_samples=1)` | 2,169 | 188 | 43 | 0.96 | 0.20 | 0.17 |
| `pl.col("price").rolling_std(10, min_samples=1)` | 2,159 | 190 | 42 | 1.05 | 0.25 | 0.23 |
| `pl.col("price").rolling_var(10, min_samples=1)` | 2,143 | 188 | 44 | 1.22 | 0.28 | 0.24 |
| `pl.col("price").rolling_quantile(0.9, window_size=10, min_samples=1)` | 2,113 | 191 | 43 | 4.31 | 0.96 | 1.14 ▲ |
| `pl.col("price").rolling_skew(10, min_samples=1)` | 2,123 | 192 | 43 | 1.43 | 0.38 | 0.35 |
| `pl.col("price").rolling_kurtosis(10, min_samples=1)` | 2,136 | 191 | 43 | 1.23 | 0.31 | 0.29 |
| `pl.col("price").rolling_rank(10, min_samples=1)` | 2,113 | 194 | 42 | 4.56 | 1.20 | 1.23 |
| `pl.col("price").head(1_000_000).rolling_map(lambda s: s.max(), 10)` | 1,877 | 28 | 24 | 3.22 | 25.43 | 2.75 |
| `pl.col("price").rolling_sum_by("ts", "1m")` | 2,273 | 801 | 198 | 1.47 | 1.01 | 0.67 |
| `pl.col("price").rolling_mean_by("ts", "1m")` | 2,277 | 800 | 201 | 1.45 | 1.10 | 0.66 |
| `pl.col("price").rolling_median_by("ts", "1m")` | 2,264 | 784 | 168 | 6.89 | 5.80 | 2.20 |
| `pl.col("price").rolling_min_by("ts", "1m")` | 2,270 | 796 | 166 | 1.77 | 1.22 | 0.76 |
| `pl.col("price").rolling_max_by("ts", "1m")` | 2,272 | 797 | 165 | 1.61 | 1.14 | 0.71 |
| `pl.col("price").rolling_std_by("ts", "1m")` | 2,272 | 798 | 205 | 1.63 | 1.14 | 0.72 |
| `pl.col("price").rolling_var_by("ts", "1m")` | 2,272 | 798 | 214 | 1.58 | 1.22 | 0.73 |
| `pl.col("price").rolling_quantile_by("ts", "1m", quantile=0.9)` | 2,263 | 782 | 164 | 5.82 | 5.40 | 2.06 |
| `pl.col("price").rolling_rank_by("ts", "1m")` | 2,266 | 786 | 168 | 6.83 | 7.60 | 2.22 |
| `pl.col("price").ewm_mean(span=10)` | 2,018 | 213 | 35 | 0.83 | 0.23 | 0.20 |
| `pl.col("price").ewm_std(span=10)` | 2,016 | 220 | 34 | 1.00 | 0.34 | 0.29 |
| `pl.col("price").ewm_var(span=10)` | 2,011 | 214 | 35 | 0.90 | 0.31 | 0.28 |
| `pl.col("price").ewm_sum(span=10)` | 2,020 | 218 | 35 | 0.89 | 0.23 | 0.19 |
| `pl.col("price").ewm_mean_by("ts", half_life="1m")` | 2,005 | 498 | 189 | 1.06 | 0.57 | 0.59 |
| `pl.col("price").ewm_sum_by("ts", half_life="1m")` | 2,004 | 493 | 184 | 1.08 | 0.66 | 0.58 |
| `pl.rolling_corr("price", "qty", window_size=10)` | 2,446 | 206 | 50 | 1.07 | 0.24 | 0.24 |
| `pl.rolling_cov("price", "qty", window_size=10)` | 2,466 | 208 | 51 | 1.08 | 0.30 | 0.27 |

</details>

<details>
<summary><b>Expressions: missing values, conversions and own functions, <code>df.select(…)</code></b> (24)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("price").fill_null(0)` | 2,029 | 184 | 33 | 0.71 | 0.16 | 0.16 |
| `pl.col("price").fill_null(pl.col("price").mean())` | 2,028 | 225 | 33 | 0.78 | 0.17 | 0.22 |
| `pl.col("price").fill_nan(0)` | 1,874 | 179 | 36 | 0.62 | 0.16 | 0.16 |
| `pl.col("price").forward_fill()` | 2,025 | 185 | 37 | 0.76 | 0.18 | 0.16 |
| `pl.col("price").backward_fill()` | 2,022 | 183 | 52 | 0.80 | 0.18 | 0.16 |
| `pl.col("price").interpolate()` | 2,022 | 185 | 54 | 0.77 | 0.20 | 0.16 |
| `pl.col("price").interpolate_by("ts")` | 2,168 | 650 | 166 | 0.90 | 0.45 | 0.47 |
| `pl.col("price").drop_nulls()` | 2,022 | 180 | 39 | 0.74 | 0.16 | 0.16 |
| `pl.col("price").drop_nans()` | 1,884 | 178 | 37 | 0.70 | 0.17 | 0.16 |
| `pl.col("price").cast(pl.Float32)` | 1,951 | 118 | 29 | 0.64 | 0.13 | 0.14 |
| `pl.col("id").cast(pl.String)` | 2,133 | 346 | 43 | 1.35 | 0.31 | 0.25 |
| `pl.col("category").cast(pl.Categorical)` | 1,944 | 98 | 42 | 0.92 | 0.21 | 0.22 |
| `pl.col("ts").to_physical()` | 1,872 | 180 | 36 | 0.65 | 0.15 | 0.16 |
| `pl.col("id").reinterpret(signed=False)` | 1,875 | 175 | 33 | 0.66 | 0.15 | 0.14 |
| `pl.col("key_low").replace({1: 1000, 2: 2000})` | 1,964 | 108 | 34 | 0.71 | 0.10 | 0.14 |
| `pl.col("key_low").replace_strict({1: 10, 2: 20}, default=0)` | 2,044 | 195 | 40 | 0.68 | 0.15 | 0.16 |
| `pl.col("price").cut([10, 20, 50])` | 1,891 | 55 | 33 | 0.83 | 0.21 | 0.28 |
| `pl.col("price").qcut([0.25, 0.5, 0.75])` | 2,067 | 412 | 271 | 1.36 | 0.73 | 0.84 |
| `pl.col("price").bin_intervals([10, 20, 50], labels=False)` | 1,951 | 121 | 32 | 0.67 | 0.17 | 0.18 |
| `pl.col("price").bin_quantiles(4, labels=False)` | 2,106 | 412 | 269 | 0.92 | 0.31 | 0.36 |
| `pl.col("price").bin_ranks(4, labels=False)` | 2,111 | 416 | 269 | 0.84 | 0.28 | 0.36 |
| `pl.col("user").hash()` | 2,026 | 214 | 50 | 0.80 | 0.30 | 0.27 |
| `pl.col("price").map_batches(lambda s: s * 2, return_dtype=pl.Float64)` | 2,028 | 332 | 35 | 0.78 | 0.23 | 0.16 |
| `pl.col("qty").map_elements(lambda n: n * 2 + 1, return_dtype=pl.Int64)` | 1,983 | 219 | 87 | 2.58 | 1.89 | 1.45 |

</details>

<details>
<summary><b>Text: <code>.str</code>, <code>text.select(…)</code></b> (49)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("words").str.contains("ab.c")` | 2,184 | 119 | 50 | 0.92 | 0.27 | 0.24 |
| `pl.col("words").str.contains("lemon", literal=True)` | 2,186 | 98 | 49 | 0.79 | 0.19 | 0.20 |
| `pl.col("words").str.contains_any(["lemon", "olive"])` | 2,181 | 110 | 52 | 0.86 | 0.21 | 0.20 |
| `pl.col("words").str.starts_with("lemon")` | 2,181 | 75 | 41 | 0.79 | 0.13 | 0.17 |
| `pl.col("words").str.ends_with("lemon")` | 2,186 | 77 | 44 | 0.81 | 0.15 | 0.16 |
| `pl.col("words").str.find("lemon")` | 2,221 | 129 | 51 | 0.71 | 0.20 | 0.23 |
| `pl.col("words").str.find_many(["lemon", "olive"])` | 2,264 | 216 | 67 | 0.92 | 0.25 | 0.25 |
| `pl.col("words").str.count_matches("[aeiou]")` | 2,208 | 143 | 56 | 1.20 | 0.76 | 0.72 |
| `pl.col("words").str.extract("([a-z]+)$")` | 2,334 | 238 | 65 | 0.81 | 0.43 | 0.39 |
| `pl.col("words").str.extract_all("[a-z]+")` | 3,005 | 937 | 159 | 1.49 | 1.09 | 1.20 |
| `pl.col("words").str.extract_groups("([a-z]+) ([a-z]+)")` | 2,482 | 388 | 83 | 1.15 | 0.53 | 0.42 |
| `pl.col("words").str.extract_many(["lemon", "olive"])` | 2,289 | 222 | 73 | 1.00 | 0.28 | 0.26 |
| `pl.col("words").str.replace("lemon", "lime")` | 2,536 | 448 | 86 | 1.08 | 0.39 | 0.35 |
| `pl.col("words").str.replace_all("[aeiou]", "_")` | 2,514 | 461 | 96 | 1.81 | 1.08 | 1.15 |
| `pl.col("words").str.replace_many({"lemon": "lime", "olive": "oil"})` | 2,538 | 453 | 89 | 0.89 | 0.34 | 0.36 |
| `pl.col("words").str.split(" ")` | 3,020 | 964 | 168 | 1.37 | 0.70 | 0.56 |
| `pl.col("words").str.split_exact(" ", 2)` | 2,665 | 548 | 97 | 1.04 | 0.49 | 0.40 |
| `pl.col("words").str.splitn(" ", 2)` | 2,667 | 559 | 98 | 1.04 | 0.43 | 0.35 |
| `pl.col("code").str.join(",")` | 2,872 | 801 | 718 | 1.02 | 0.40 | 0.32 |
| `pl.col("words").str.head(5)` | 2,341 | 430 | 73 | 0.81 | 0.26 | 0.21 |
| `pl.col("words").str.tail(5)` | 2,334 | 432 | 70 | 0.85 | 0.27 | 0.23 |
| `pl.col("words").str.slice(3, 10)` | 2,336 | 433 | 74 | 0.95 | 0.29 | 0.24 |
| `pl.col("words").str.len_bytes()` | 2,226 | 98 | 47 | 0.70 | 0.15 | 0.15 |
| `pl.col("words").str.len_chars()` | 2,222 | 97 | 48 | 0.82 | 0.18 | 0.16 |
| `pl.col("words").str.to_lowercase()` | 2,535 | 445 | 85 | 1.10 | 0.36 | 0.32 |
| `pl.col("words").str.to_uppercase()` | 2,531 | 446 | 86 | 1.01 | 0.37 | 0.32 |
| `pl.col("words").str.to_titlecase()` | 2,529 | 462 | 87 | 1.11 | 0.56 | 0.53 |
| `pl.col("words").str.reverse()` | 2,508 | 445 | 90 | 2.31 | 1.44 | 1.50 |
| `pl.col("words").str.normalize()` | 2,510 | 450 | 91 | 1.70 | 1.10 | 1.25 |
| `pl.col("json").str.escape_regex()` | 2,578 | 483 | 89 | 1.08 | 0.39 | 0.36 |
| `pl.col("code").str.pad_start(20)` | 2,534 | 400 | 78 | 0.83 | 0.25 | 0.23 |
| `pl.col("code").str.pad_end(20)` | 2,533 | 398 | 76 | 0.91 | 0.24 | 0.22 |
| `pl.col("number").str.zfill(10)` | 2,335 | 192 | 47 | 0.74 | 0.21 | 0.25 |
| `pl.col("words").str.strip_chars("aeiou")` | 2,532 | 436 | 87 | 0.91 | 0.31 | 0.29 |
| `pl.col("words").str.strip_chars_start("aeiou")` | 2,537 | 436 | 86 | 0.78 | 0.26 | 0.26 |
| `pl.col("words").str.strip_chars_end("aeiou")` | 2,537 | 434 | 88 | 0.83 | 0.29 | 0.25 |
| `pl.col("words").str.strip_prefix("lemon ")` | 2,536 | 428 | 85 | 0.91 | 0.29 | 0.25 |
| `pl.col("words").str.strip_suffix(" lemon")` | 2,535 | 430 | 87 | 1.01 | 0.29 | 0.28 |
| `pl.col("words").str.encode("base64")` | 2,613 | 500 | 92 | 1.01 | 0.34 | 0.39 |
| `pl.col("hex").str.decode("hex")` | 2,331 | 188 | 49 | 0.97 | 0.18 | 0.27 ▲ |
| `pl.col("number").str.to_integer()` | 2,261 | 120 | 64 | 0.74 | 0.14 | 0.17 |
| `pl.col("amount").str.to_decimal(scale=2)` | 2,337 | 192 | 50 | 0.83 | 0.22 | 0.19 |
| `pl.col("day").str.to_date()` | 2,195 | 65 | 43 | 1.67 | 0.44 | 0.49 |
| `pl.col("stamp").str.to_datetime()` | 2,229 | 169 | 103 | 2.85 | 0.85 | 0.99 ▲ |
| `pl.col("clock").str.to_time()` | 2,235 | 122 | 95 | 1.65 | 0.45 | 0.49 |
| `pl.col("day").str.strptime(pl.Date, "%Y-%m-%d")` | 2,228 | 59 | 32 | 0.61 | 0.06 | 0.08 |
| `pl.col("json").str.json_decode(pl.Struct({"a": pl.Int64, "b": pl.String}))` | 2,633 | 555 | 124 | 1.47 | 1.01 | 1.02 |
| `pl.col("json").str.json_path_match("$.b")` | 2,314 | 235 | 69 | 1.65 | 1.10 | 0.55 |
| `pl.col("point").str.from_code_point()` | 2,339 | 186 | 44 | 0.90 | 0.12 | 0.13 |

</details>

<details>
<summary><b>Dates and times: <code>.dt</code>, <code>types.select(…)</code></b> (47)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("ts").dt.millennium()` | 1,729 | 110 | 29 | 0.81 | 0.20 | 0.20 |
| `pl.col("ts").dt.century()` | 1,732 | 110 | 30 | 0.85 | 0.21 | 0.20 |
| `pl.col("ts").dt.year()` | 1,729 | 112 | 30 | 0.91 | 0.19 | 0.20 |
| `pl.col("ts").dt.iso_year()` | 1,724 | 114 | 29 | 0.97 | 0.26 | 0.26 |
| `pl.col("ts").dt.quarter()` | 1,670 | 54 | 27 | 0.83 | 0.17 | 0.19 |
| `pl.col("ts").dt.month()` | 1,666 | 53 | 27 | 0.88 | 0.17 | 0.19 |
| `pl.col("ts").dt.week()` | 1,663 | 61 | 26 | 0.91 | 0.24 | 0.27 |
| `pl.col("ts").dt.weekday()` | 1,668 | 49 | 27 | 0.88 | 0.14 | 0.16 |
| `pl.col("ts").dt.day()` | 1,669 | 53 | 26 | 0.89 | 0.18 | 0.19 |
| `pl.col("ts").dt.ordinal_day()` | 1,692 | 73 | 27 | 0.89 | 0.20 | 0.21 |
| `pl.col("ts").dt.hour()` | 1,665 | 53 | 27 | 0.90 | 0.23 | 0.24 |
| `pl.col("ts").dt.minute()` | 1,666 | 56 | 27 | 0.87 | 0.22 | 0.25 |
| `pl.col("ts").dt.second()` | 1,671 | 54 | 27 | 0.91 | 0.22 | 0.24 |
| `pl.col("ts").dt.millisecond()` | 1,723 | 111 | 30 | 0.97 | 0.23 | 0.24 |
| `pl.col("ts").dt.microsecond()` | 1,723 | 114 | 28 | 0.91 | 0.23 | 0.24 |
| `pl.col("ts").dt.nanosecond()` | 1,730 | 110 | 29 | 0.93 | 0.22 | 0.23 |
| `pl.col("ts").dt.date()` | 1,731 | 117 | 30 | 0.90 | 0.19 | 0.18 |
| `pl.col("ts").dt.time()` | 1,804 | 190 | 35 | 0.96 | 0.23 | 0.16 |
| `pl.col("ts").dt.epoch("s")` | 1,811 | 187 | 38 | 0.87 | 0.20 | 0.18 |
| `pl.col("ts").dt.timestamp("ms")` | 1,804 | 188 | 37 | 0.82 | 0.19 | 0.16 |
| `pl.col("ts").dt.truncate("1h")` | 1,806 | 190 | 35 | 0.91 | 0.19 | 0.17 |
| `pl.col("ts").dt.round("1h")` | 1,807 | 190 | 36 | 0.91 | 0.19 | 0.17 |
| `pl.col("ts").dt.offset_by("1mo")` | 1,803 | 202 | 36 | 1.05 | 0.35 | 0.34 |
| `pl.col("ts").dt.month_start()` | 1,801 | 201 | 35 | 0.95 | 0.32 | 0.32 |
| `pl.col("ts").dt.month_end()` | 1,780 | 199 | 35 | 1.28 | 0.50 | 0.56 |
| `pl.col("ts").dt.days_in_month()` | 1,673 | 53 | 26 | 0.88 | 0.18 | 0.19 |
| `pl.col("ts").dt.is_leap_year()` | 1,655 | 42 | 26 | 0.81 | 0.18 | 0.21 |
| `pl.col("day").dt.is_business_day()` | 1,653 | 30 | 23 | 0.80 | 0.07 | 0.09 |
| `pl.col("day").dt.add_business_days(5, roll="forward")` | 1,734 | 107 | 28 | 0.91 | 0.13 | 0.17 |
| `pl.col("day").dt.combine(pl.col("clock"))` | 1,818 | 193 | 43 | 0.91 | 0.19 | 0.19 |
| `pl.col("ts").dt.replace(day=1)` | 1,761 | 193 | 40 | 1.46 | 0.78 | 0.81 |
| `pl.col("ts").dt.strftime("%Y-%m")` | 1,935 | 354 | 47 | 1.10 | 0.53 | 0.50 |
| `pl.col("ts").dt.to_string("%d.%m.%Y")` | 1,924 | 354 | 49 | 1.27 | 0.59 | 0.62 |
| `pl.col("ts").dt.cast_time_unit("ms")` | 1,807 | 189 | 34 | 0.87 | 0.18 | 0.17 |
| `pl.col("ts").dt.replace_time_zone("UTC")` | 1,654 | 181 | 36 | 0.77 | 0.16 | 0.14 |
| `pl.col("zoned").dt.convert_time_zone("Asia/Taipei")` | 1,657 | 180 | 34 | 0.80 | 0.17 | 0.15 |
| `pl.col("zoned").dt.base_utc_offset()` | 1,800 | 191 | 34 | 0.89 | 0.31 | 0.32 |
| `pl.col("zoned").dt.dst_offset()` | 1,800 | 190 | 35 | 1.03 | 0.33 | 0.31 |
| `pl.col("wait").dt.total_days()` | 1,805 | 185 | 39 | 0.85 | 0.17 | 0.16 |
| `pl.col("wait").dt.total_hours()` | 1,807 | 186 | 40 | 0.84 | 0.16 | 0.15 |
| `pl.col("wait").dt.total_minutes()` | 1,809 | 185 | 40 | 0.86 | 0.17 | 0.16 |
| `pl.col("wait").dt.total_seconds()` | 1,806 | 185 | 37 | 0.81 | 0.18 | 0.16 |
| `pl.col("wait").dt.total_milliseconds()` | 1,806 | 184 | 40 | 0.86 | 0.18 | 0.15 |
| `pl.col("wait").dt.total_microseconds()` | 1,654 | 184 | 39 | 0.82 | 0.17 | 0.15 |
| `pl.col("wait").dt.total_nanoseconds()` | 1,809 | 185 | 38 | 0.85 | 0.17 | 0.14 |
| `pl.date_diff("day", pl.date(2025, 1, 1), "day")` | 1,813 | 182 | 38 | 0.85 | 0.11 | 0.16 |
| `pl.business_day_count(pl.date(2025, 1, 1), "day")` | 1,728 | 97 | 27 | 0.85 | 0.13 | 0.17 |

</details>

<details>
<summary><b>Lists: <code>.list</code>, <code>nested.select(…)</code></b> (44)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("numbers").list.len()` | 2,459 | 106 | 60 | 1.11 | 0.22 | 0.19 |
| `pl.col("numbers").list.sum()` | 2,487 | 142 | 63 | 1.29 | 0.24 | 0.22 |
| `pl.col("numbers").list.mean()` | 2,499 | 146 | 63 | 1.33 | 0.24 | 0.24 |
| `pl.col("numbers").list.median()` | 2,487 | 200 | 62 | 1.70 | 0.75 | 0.62 |
| `pl.col("numbers").list.min()` | 2,493 | 154 | 66 | 1.37 | 0.27 | 0.26 |
| `pl.col("numbers").list.max()` | 2,489 | 148 | 64 | 1.37 | 0.27 | 0.26 |
| `pl.col("numbers").list.std()` | 2,486 | 198 | 66 | 1.52 | 0.73 | 0.56 |
| `pl.col("numbers").list.var()` | 2,493 | 184 | 65 | 1.52 | 0.71 | 0.57 |
| `pl.col("numbers").list.arg_min()` | 2,451 | 144 | 61 | 1.57 | 0.60 | 0.52 |
| `pl.col("numbers").list.arg_max()` | 2,446 | 135 | 59 | 1.55 | 0.69 | 0.52 |
| `pl.col("numbers").list.n_unique()` | 2,476 | 133 | 66 | 1.41 | 0.34 | 0.36 |
| `pl.col("flags").list.any()` | 2,428 | 43 | 38 | 1.28 | 0.11 | 0.10 |
| `pl.col("flags").list.all()` | 2,430 | 37 | 38 | 1.25 | 0.10 | 0.09 |
| `pl.col("numbers").list.first()` | 2,513 | 149 | 63 | 1.28 | 0.22 | 0.23 |
| `pl.col("numbers").list.last()` | 2,503 | 151 | 64 | 1.31 | 0.24 | 0.22 |
| `pl.col("numbers").list.get(0)` | 2,502 | 148 | 65 | 1.34 | 0.24 | 0.26 |
| `pl.col("numbers").list.head(1).list.item()` | 2,514 | 168 | 72 | 1.24 | 0.28 | 0.31 |
| `pl.col("numbers").list.head(2)` | 2,652 | 295 | 81 | 1.44 | 0.33 | 0.29 |
| `pl.col("numbers").list.tail(2)` | 2,656 | 292 | 82 | 1.45 | 0.32 | 0.30 |
| `pl.col("numbers").list.slice(1, 2)` | 2,616 | 267 | 76 | 1.36 | 0.29 | 0.27 |
| `pl.col("numbers").list.gather([0, -1])` | 2,667 | 304 | 94 | 1.36 | 0.31 | 0.36 |
| `pl.col("numbers").list.gather_every(2)` | 2,730 | 405 | 163 | 2.96 | 1.79 | 2.15 ▲ |
| `pl.col("numbers").list.sample(1, seed=1)` | 2,654 | 330 | 154 | 2.77 | 1.92 | 2.15 |
| `nested.head(500_000).select(pl.col("numbers").list.sort())` | 2,529 | 145 | 153 | 1.38 | 0.14 | 0.14 |
| `pl.col("numbers").list.reverse()` | 2,808 | 449 | 113 | 1.61 | 0.48 | 0.43 |
| `pl.col("numbers").list.unique(maintain_order=True)` | 2,810 | 447 | 114 | 1.56 | 0.59 | 0.52 |
| `pl.col("numbers").list.shift(1)` | 2,864 | 531 | 192 | 3.11 | 2.27 | 2.39 |
| `pl.col("numbers").list.diff()` | 2,748 | 420 | 106 | 4.29 | 3.34 | 0.34 |
| `pl.col("numbers").list.drop_nulls()` | 2,811 | 477 | 140 | 2.16 | 1.11 | 1.13 |
| `pl.col("numbers").list.contains(5)` | 2,423 | 94 | 60 | 1.25 | 0.24 | 0.26 |
| `pl.col("numbers").list.count_matches(5)` | 2,455 | 106 | 64 | 1.21 | 0.22 | 0.22 |
| `pl.col("numbers").list.concat(pl.col("numbers"))` | 3,040 | 699 | 147 | 1.43 | 0.41 | 0.34 |
| `pl.col("names").list.join(",")` | 2,730 | 408 | 95 | 1.67 | 0.65 | 0.58 |
| `pl.col("numbers").list.set_union([1, 2, 3])` | 2,986 | 687 | 150 | 1.72 | 0.67 | 0.66 |
| `pl.col("numbers").list.set_intersection([1, 2, 3])` | 2,501 | 248 | 83 | 1.49 | 0.48 | 0.43 |
| `pl.col("numbers").list.set_difference([1, 2, 3])` | 2,751 | 408 | 96 | 1.62 | 0.57 | 0.49 |
| `pl.col("numbers").list.set_symmetric_difference([1, 2, 3])` | 2,983 | 674 | 145 | 1.73 | 0.68 | 0.61 |
| `pl.col("numbers").list.eval(pl.element() * 2)` | 2,687 | 414 | 93 | 1.41 | 0.27 | 0.27 |
| `pl.col("numbers").list.agg(pl.element().max())` | 2,501 | 174 | 68 | 1.66 | 0.56 | 0.54 |
| `pl.col("numbers").list.filter(pl.element() > 50)` | 2,677 | 358 | 101 | 1.47 | 0.46 | 0.40 |
| `pl.col("numbers").list.explode()` | 2,763 | 304 | 69 | 1.45 | 0.24 | 0.29 |
| `pl.col("numbers").list.gather([0, 0]).list.to_array(2)` | 2,590 | 240 | 106 | 1.39 | 0.28 | 0.53 ▲ |
| `pl.col("numbers").list.to_struct(["a", "b"])` | 2,582 | 229 | 68 | 1.34 | 0.29 | 0.26 |
| `pl.col("pairs").list.to_map()` | 2,427 | 577 | 154 | 1.60 | 0.49 | 0.64 ▲ |

</details>

<details>
<summary><b>Arrays: <code>.arr</code>, <code>nested.select(…)</code></b> (32)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `pl.col("vector").arr.len()` | 2,421 | 69 | 51 | 1.26 | 0.19 | 0.19 |
| `pl.col("vector").arr.sum()` | 2,504 | 131 | 56 | 1.30 | 0.21 | 0.22 |
| `pl.col("vector").arr.mean()` | 2,484 | 163 | 58 | 1.53 | 0.60 | 0.53 |
| `pl.col("vector").arr.median()` | 2,485 | 158 | 55 | 1.63 | 0.81 | 0.62 |
| `pl.col("vector").arr.min()` | 2,495 | 129 | 60 | 1.40 | 0.26 | 0.25 |
| `pl.col("vector").arr.max()` | 2,494 | 139 | 57 | 1.37 | 0.24 | 0.23 |
| `pl.col("vector").arr.std()` | 2,488 | 173 | 60 | 1.64 | 0.62 | 0.62 |
| `pl.col("vector").arr.var()` | 2,490 | 167 | 57 | 1.58 | 0.69 | 0.56 |
| `pl.col("vector").arr.arg_min()` | 2,454 | 135 | 51 | 1.52 | 0.79 | 0.53 |
| `pl.col("vector").arr.arg_max()` | 2,445 | 146 | 52 | 1.62 | 0.57 | 0.54 |
| `pl.col("vector").arr.n_unique()` | 2,472 | 122 | 57 | 1.27 | 0.29 | 0.33 |
| `pl.col("bits").arr.any()` | 2,425 | 23 | 24 | 1.24 | 0.07 | 0.08 |
| `pl.col("bits").arr.all()` | 2,428 | 22 | 24 | 1.16 | 0.06 | 0.08 |
| `pl.col("vector").arr.first()` | 2,499 | 132 | 55 | 1.22 | 0.21 | 0.21 |
| `pl.col("vector").arr.last()` | 2,507 | 138 | 56 | 1.17 | 0.21 | 0.20 |
| `pl.col("vector").arr.get(0)` | 2,504 | 134 | 55 | 1.09 | 0.20 | 0.22 |
| `pl.col("vector").arr.head(2)` | 2,673 | 307 | 79 | 1.25 | 0.31 | 0.26 |
| `pl.col("vector").arr.tail(2)` | 2,667 | 300 | 80 | 1.30 | 0.27 | 0.29 |
| `pl.col("vector").arr.slice(1, 2)` | 2,671 | 300 | 80 | 1.41 | 0.30 | 0.28 |
| `nested.head(500_000).select(pl.col("vector").arr.sort())` | 2,573 | 184 | 178 | 1.15 | 0.12 | 0.15 |
| `pl.col("vector").arr.reverse()` | 2,772 | 395 | 105 | 1.47 | 0.43 | 0.39 |
| `pl.col("vector").arr.unique(maintain_order=True)` | 2,855 | 480 | 117 | 1.57 | 0.51 | 0.54 |
| `pl.col("vector").arr.shift(1)` | 2,897 | 522 | 92 | 3.37 | 2.98 | 0.27 |
| `pl.col("vector").arr.contains(5.0)` | 2,423 | 88 | 50 | 1.19 | 0.20 | 0.26 |
| `pl.col("vector").arr.count_matches(5.0)` | 2,456 | 97 | 54 | 1.27 | 0.23 | 0.22 |
| `pl.col("vector").arr.dot(pl.col("vector"))` | 2,505 | 131 | 58 | 1.17 | 0.19 | 0.22 |
| `pl.col("letters").arr.join(",")` | 2,567 | 246 | 66 | 1.29 | 0.68 | 0.48 |
| `pl.col("vector").arr.eval(pl.element() * 2)` | 2,729 | 356 | 83 | 1.18 | 0.24 | 0.24 |
| `pl.col("vector").arr.agg(pl.element().max())` | 2,501 | 171 | 61 | 1.34 | 0.57 | 0.52 |
| `pl.col("vector").arr.explode()` | 2,789 | 334 | 71 | 1.37 | 0.27 | 0.26 |
| `pl.col("vector").arr.to_list()` | 2,505 | 417 | 81 | 1.18 | 0.26 | 0.25 |
| `pl.col("vector").arr.to_struct()` | 2,739 | 363 | 75 | 1.45 | 0.31 | 0.28 |

</details>

<details>
<summary><b>Structs, maps, categories and binary data: <code>.struct</code>, <code>.map</code>, <code>.cat</code>, <code>.bin</code></b> (33)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `nested.select(pl.col("point").struct.field("x"))` | 2,416 | 100 | 34 | 1.30 | 0.09 | 0.08 |
| `nested.select(pl.col("point").struct.unnest())` | 2,418 | 336 | 66 | 1.38 | 0.24 | 0.19 |
| `nested.select(pl.col("point").struct.drop(["x"]))` | 2,418 | 267 | 60 | 1.15 | 0.24 | 0.18 |
| `nested.select(pl.col("point").struct.eval(pl.field("x") * 2))` | 2,502 | 105 | 36 | 1.07 | 0.09 | 0.08 |
| `nested.select(pl.col("point").struct.with_fields(z=1))` | 2,473 | 384 | 68 | 1.21 | 0.23 | 0.20 |
| `nested.select(pl.col("point").struct.rename_fields(["a", "b", "c"]))` | 2,416 | 337 | 66 | 0.99 | 0.23 | 0.18 |
| `nested.select(pl.col("point").struct.json_encode())` | 2,965 | 608 | 111 | 1.37 | 0.53 | 0.49 |
| `nested.select(pl.col("pairs").list.to_map().map.get("a"))` | 2,502 | 216 | 90 | 1.28 | 0.42 | 0.34 |
| `nested.select(pl.col("pairs").list.to_map().map.contains_key("a"))` | 2,423 | 168 | 81 | 1.37 | 0.42 | 0.37 |
| `nested.select(pl.col("pairs").list.to_map().map.keys())` | 2,431 | 477 | 161 | 1.17 | 0.39 | 0.51 ▲ |
| `nested.select(pl.col("pairs").list.to_map().map.values())` | 2,422 | 349 | 106 | 1.27 | 0.38 | 0.39 |
| `nested.select(pl.col("pairs").list.to_map().map.entries())` | 2,431 | 576 | 160 | 1.51 | 0.47 | 0.66 ▲ |
| `nested.select(pl.col("pairs").list.to_map().map.len())` | 2,467 | 191 | 74 | 1.30 | 0.36 | 0.33 |
| `types.select(pl.col("grade").cat.physical())` | 1,654 | 94 | 26 | 0.76 | 0.09 | 0.07 |
| `types.select(pl.col("grade").cat.starts_with("grade 1"))` | 1,655 | 28 | 21 | 0.79 | 0.07 | 0.08 |
| `types.select(pl.col("grade").cat.ends_with("1"))` | 1,651 | 25 | 21 | 0.77 | 0.07 | 0.08 |
| `types.select(pl.col("grade").cat.slice(6))` | 1,959 | 336 | 50 | 0.81 | 0.18 | 0.11 |
| `types.select(pl.col("grade").cat.len_bytes())` | 1,732 | 97 | 27 | 0.68 | 0.09 | 0.08 |
| `types.select(pl.col("grade").cat.len_chars())` | 1,731 | 96 | 26 | 0.73 | 0.08 | 0.08 |
| `types.select(pl.col("grade").cat.physical().cat.to(pl.Categorical))` | 1,654 | 96 | 39 | 0.95 | 0.21 | 0.24 |
| `types.select(pl.col("raw").bin.size())` | 1,731 | 118 | 38 | 0.77 | 0.18 | 0.18 |
| `types.select(pl.col("raw").bin.get(0))` | 1,676 | 62 | 35 | 0.69 | 0.22 | 0.21 |
| `types.select(pl.col("raw").bin.head(4))` | 1,960 | 350 | 56 | 0.91 | 0.32 | 0.25 |
| `types.select(pl.col("raw").bin.tail(4))` | 1,958 | 349 | 56 | 0.92 | 0.35 | 0.27 |
| `types.select(pl.col("raw").bin.slice(1, 4))` | 1,959 | 353 | 54 | 0.92 | 0.33 | 0.27 |
| `types.select(pl.col("raw").bin.contains(b"\x00"))` | 1,655 | 49 | 35 | 0.85 | 0.20 | 0.22 |
| `types.select(pl.col("raw").bin.starts_with(b"\x00"))` | 1,656 | 47 | 37 | 0.81 | 0.19 | 0.21 |
| `types.select(pl.col("raw").bin.ends_with(b"\x00"))` | 1,655 | 53 | 35 | 0.78 | 0.20 | 0.21 |
| `types.select(pl.col("raw").bin.find(b"\x00"))` | 1,730 | 121 | 39 | 0.82 | 0.22 | 0.23 |
| `types.select(pl.col("raw").bin.find_many([b"\x00", b"\x01"]))` | 1,953 | 435 | 58 | 1.11 | 0.53 | 0.58 |
| `types.select(pl.col("raw").bin.encode("hex"))` | 2,271 | 658 | 70 | 1.03 | 0.43 | 0.42 |
| `types.select(pl.col("raw").bin.encode("hex").cast(pl.Binary).bin.decode("hex"))` | 1,917 | 362 | 71 | 1.40 | 0.43 | 0.84 ▲ |
| `types.select(pl.col("raw").bin.reinterpret(dtype=pl.Int64))` | 1,804 | 210 | 42 | 0.79 | 0.24 | 0.20 |

</details>

<details>
<summary><b>Single columns: <code>df["price"]</code></b> (32)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `(df["price"] * df["qty"]).sum()` | 2,176 | – | 29 | 0.74 | – | 0.13 |
| `df["price"] > 50` | 1,874 | – | 24 | 0.56 | – | 0.13 |
| `df["price"].sum()` | 1,872 | – | 26 | 0.62 | – | 0.11 |
| `df["price"].mean()` | 1,869 | – | 28 | 0.58 | – | 0.10 |
| `df["price"].median()` | 1,891 | – | 57 | 0.65 | – | 0.13 |
| `df["price"].std()` | 1,870 | – | 26 | 0.62 | – | 0.11 |
| `df["price"].max()` | 1,872 | – | 21 | 0.56 | – | 0.09 |
| `df["user"].n_unique()` | 2,007 | – | 178 | 5.74 | – | 0.86 |
| `df["category"].unique()` | 1,869 | – | 42 | 0.76 | – | 0.13 |
| `df["category"].value_counts()` | 2,402 | – | 42 | 1.19 | – | 0.14 |
| `df["price"].sort()` | 2,021 | – | 62 | 0.87 | – | 0.22 |
| `df["price"].rank()` | 2,403 | – | 195 | 3.26 | – | 0.90 |
| `df["price"].filter(df["qty"] > 50)` | 1,949 | – | 109 | 0.71 | – | 0.20 |
| `df["price"].fill_null(0)` | 2,030 | – | 34 | 0.71 | – | 0.16 |
| `df["price"].shift(1)` | 1,873 | – | 43 | 0.67 | – | 0.19 |
| `df["price"].cum_sum()` | 2,024 | – | 47 | 0.81 | – | 0.19 |
| `df["price"].rolling_mean(10, min_samples=1)` | 2,167 | – | 43 | 0.95 | – | 0.19 |
| `df["price"].cast(pl.Float32)` | 1,951 | – | 28 | 0.81 | – | 0.15 |
| `df["category"].str.to_uppercase()` | 2,117 | – | 37 | 1.79 | – | 0.11 |
| `df["ts"].dt.month()` | 1,885 | – | 25 | 0.89 | – | 0.18 |
| `df["ts"].dt.min()` | 1,869 | – | 23 | 0.66 | – | 0.11 |
| `df["ts"].dt.max()` | 1,871 | – | 24 | 0.63 | – | 0.11 |
| `df["price"].describe()` | 2,028 | – | 67 | 0.76 | – | 0.13 |
| `df["price"].equals(df["qty"])` | 1,868 | – | 28 | 0.54 | – | 0.10 |
| `df["price"].extend(df["price"])` | 2,180 | – | 178 | 0.74 | – | 0.23 |
| `df["price"].zip_with(df["qty"] > 50, df["price"] * 2)` | 2,187 | – | 41 | 0.66 | – | 0.16 |
| `df["price"].set(df["qty"] > 50, 0.0)` | 2,034 | – | 38 | 0.60 | – | 0.15 |
| `df["price"].scatter([1, 2, 3], 0.0)` | 2,024 | – | 100 | 0.69 | – | 0.21 |
| `df["qty"].shrink_dtype()` | 1,893 | – | 18 | 0.67 | – | 0.09 |
| `df["category"].to_dummies()` | 5,722 | – | 451 | 2.69 | – | 2.31 |
| `df["price"].to_frame()` | 1,874 | – | 33 | 0.62 | – | 0.14 |
| `df["price"].new_from_index(7, 20_000_000)` | 2,025 | – | 29 | 0.63 | – | 0.08 |

</details>

<details>
<summary><b>Functions</b> (45)</summary>

| Operation | DataFrame MB | LazyFrame MB | Peregrine MB | DataFrame s | LazyFrame s | Peregrine s |
|---|--:|--:|--:|--:|--:|--:|
| `df.select(pl.all_horizontal(pl.col("price", "qty") > 50))` | 1,881 | 40 | 32 | 0.68 | 0.13 | 0.15 |
| `df.select(pl.any_horizontal(pl.col("price", "qty") > 50))` | 1,880 | 41 | 32 | 0.68 | 0.13 | 0.15 |
| `df.select(pl.sum_horizontal("price", "qty"))` | 2,033 | 190 | 38 | 0.62 | 0.19 | 0.16 |
| `df.select(pl.mean_horizontal("price", "qty"))` | 2,049 | 198 | 45 | 0.63 | 0.22 | 0.21 |
| `df.select(pl.min_horizontal("price", "qty"))` | 2,030 | 191 | 39 | 0.72 | 0.17 | 0.16 |
| `df.select(pl.max_horizontal("price", "qty"))` | 2,035 | 189 | 41 | 0.69 | 0.15 | 0.16 |
| `df.select(pl.cum_sum_horizontal("price", "qty"))` | 2,026 | 339 | 50 | 0.72 | 0.20 | 0.20 |
| `df.select(pl.fold(pl.lit(0.0), lambda a, b: a + b, [pl.col("price", "qty")]))` | 2,182 | 627 | 35 | 0.79 | 0.30 | 0.15 |
| `df.select(pl.reduce(lambda a, b: a + b, [pl.col("price", "qty")]))` | 2,174 | 628 | 33 | 0.79 | 0.31 | 0.17 |
| `df.select(pl.cum_fold(pl.lit(0.0), lambda a, b: a + b, [pl.col("price", "qty")]))` | 2,177 | 643 | 47 | 0.90 | 0.37 | 0.21 |
| `df.select(pl.cum_reduce(lambda a, b: a + b, [pl.col("price", "qty")]))` | 2,179 | 642 | 49 | 0.85 | 0.34 | 0.18 |
| `df.select(pl.map_batches(["price", "qty"], lambda s: s[0] * s[1], return_dtype=pl.Float64))` | 2,180 | 625 | 38 | 0.82 | 0.33 | 0.18 |
| `df.group_by("key_low").agg(pl.map_groups(["price", "qty"], lambda s: (s[0] * s[1]).max(), return_dtype=pl.Float64, returns_scalar=True))` | 3,552 | 997 | 779 | 1.58 | 0.91 | 0.87 |
| `df.select(pl.coalesce("price", "qty"))` | 2,036 | 190 | 38 | 0.75 | 0.17 | 0.17 |
| `df.select(pl.arctan2("price", "qty"))` | 2,035 | 198 | 38 | 0.80 | 0.28 | 0.26 |
| `df.select(pl.arg_sort_by("key_low", "id"))` | 3,446 | 1,696 | 148 | 2.23 | 2.87 | 0.66 |
| `df.select(pl.arg_where(pl.col("price") > 50))` | 1,883 | 45 | 39 | 0.82 | 0.12 | 0.14 |
| `df.select(pl.concat_str("category", "qty", separator="-"))` | 2,433 | 639 | 82 | 1.39 | 0.49 | 0.53 |
| `df.select(pl.format("{}: {}", "category", "qty"))` | 2,453 | 654 | 83 | 1.37 | 0.51 | 0.51 |
| `df.select(pl.concat_list("price", "qty"))` | 2,354 | 520 | 73 | 0.93 | 0.55 | 0.34 |
| `df.select(pl.list("price", "qty"))` | 2,349 | 521 | 72 | 1.00 | 0.54 | 0.35 |
| `df.select(pl.concat_arr("key_low", "qty"))` | 2,027 | 193 | 36 | 0.77 | 0.16 | 0.14 |
| `df.select(pl.struct("price", "qty"))` | 1,873 | 318 | 42 | 0.73 | 0.19 | 0.18 |
| `df.select(pl.from_epoch("id", time_unit="s"))` | 2,026 | 179 | 32 | 0.79 | 0.16 | 0.18 |
| `types.select(pl.date(2025, pl.col("ts").dt.month(), 1))` | 1,728 | 136 | 42 | 1.08 | 0.42 | 0.45 |
| `types.select(pl.datetime(2025, pl.col("ts").dt.month(), 1))` | 1,801 | 200 | 46 | 1.09 | 0.36 | 0.41 |
| `types.select(pl.time(pl.col("ts").dt.hour(), 30))` | 1,819 | 206 | 50 | 1.02 | 0.36 | 0.51 ▲ |
| `df.select(pl.duration(hours="qty"))` | 2,041 | 186 | 63 | 0.64 | 0.10 | 0.17 ▲ |
| `df.select(pl.row_index())` | 1,950 | 90 | 79 | 0.61 | 0.06 | 0.09 |
| `df.select(pl.int_range(pl.len()))` | 2,026 | 171 | 82 | 0.76 | 0.09 | 0.12 |
| `df.select(pl.int_ranges(0, pl.col("qty") % 5))` | 2,348 | 500 | 70 | 0.90 | 0.25 | 0.25 |
| `df.select(pl.linear_space(0, 1, pl.len()))` | 2,026 | 164 | 89 | 0.79 | 0.12 | 0.12 |
| `df.select(pl.linear_spaces(0, "qty", 3))` | 2,430 | 646 | 84 | 1.94 | 1.25 | 0.25 |
| `df.select(pl.repeat(1, pl.len()))` | 1,872 | 13 | 10 | 0.70 | 0.05 | 0.04 |
| `df.select(pl.ones(pl.len()))` | 1,871 | 18 | 12 | 0.77 | 0.06 | 0.05 |
| `df.select(pl.zeros(pl.len()))` | 1,873 | 17 | 11 | 0.71 | 0.08 | 0.07 |
| `pl.date_range(pl.date(1, 1, 1), pl.date(9999, 1, 1), eager=True)` | 77 | – | 27 | 0.06 | – | 0.04 |
| `types.head(1_000_000).select(pl.date_ranges("day", pl.col("day") + pl.duration(days=3)))` | 1,712 | 82 | 64 | 0.82 | 0.11 | 0.11 |
| `pl.datetime_range(pl.datetime(2025, 1, 1), pl.datetime(2025, 8, 1), "1s", eager=True)` | 147 | – | 79 | 0.10 | – | 0.10 |
| `types.head(1_000_000).select(pl.datetime_ranges("ts", pl.col("ts") + pl.duration(hours=3), "1h"))` | 1,694 | 74 | 91 | 0.87 | 0.10 | 0.13 |
| `pl.time_range(interval="10ms", eager=True)` | 75 | – | 73 | 0.08 | – | 0.08 |
| `types.head(1_000_000).select(pl.time_ranges(pl.time(0), "clock", "1h"))` | 1,814 | 193 | 162 | 0.94 | 0.19 | 0.18 |
| `pl.select(pl.int_range(20_000_000).alias("n"))` | 160 | – | 80 | 0.09 | – | 0.11 |
| `pl.sql("SELECT key_low, SUM(qty) FROM df GROUP BY key_low ORDER BY key_low", eager=True)` | 1,876 | 54 | 35 | 0.76 | 0.09 | 0.10 |
| `df.select(pl.sql_expr("price * qty AS total"))` | 2,028 | 189 | 36 | 0.72 | 0.18 | 0.16 |

</details>

<details>
<summary><b>Lazy queries</b> (19)</summary>

| Operation | Polars MB | Peregrine MB | Polars s | Peregrine s |
|---|--:|--:|--:|--:|
| `pl.scan_parquet("fact.parquet").collect()` | 1,890 | 391 | 1.20 | 1.51 ▲ |
| `pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50).collect()` | 363 | 140 | 0.57 | 0.66 |
| `pl.scan_parquet("fact.parquet").sort("price", "id").collect()` | 3,464 | 766 | 5.97 | 3.80 |
| `pl.scan_parquet("fact.parquet").group_by("key_high").agg(pl.col("price").max()).collect()` | 629 | 215 | 0.77 | 0.82 |
| `pl.scan_parquet("fact.parquet").join(pl.scan_parquet("dim.parquet"), on="key_high").collect()` | 1,994 | 596 | 1.84 | 2.14 ▲ |
| `pl.scan_csv("fact.csv").filter(pl.col("price") > 50).collect()` | 1,184 | 184 | 0.95 | 0.95 |
| `pl.scan_ndjson("fact.ndjson").filter(pl.col("price") > 50).collect()` | 1,140 | 171 | 1.25 | 0.88 |
| `pl.scan_ipc("fact.arrow").filter(pl.col("price") > 50).collect()` | 1,379 | 177 | 0.81 | 0.94 ▲ |
| `pl.scan_lines("fact.csv").select(pl.len()).collect()` | 303 | 35 | 0.24 | 0.19 |
| `pl.collect_all([df.lazy().select(pl.col("price").max()), df.lazy().select(pl.col("qty").max())])` | 1,873 | 26 | 0.69 | 0.11 |
| `df.lazy().filter(pl.col("price") > 50).collect()` | 2,067 | 140 | 0.88 | 0.68 |
| `sum(part.height for part in pl.scan_parquet("fact.parquet").collect_batches())` | 140 | 67 | 0.54 | 0.54 |
| `df.lazy().map_batches(lambda part: part.head(1000)).collect()` | 1,869 | 13 | 0.72 | 0.02 |
| `df.lazy().filter(pl.col("price") > 50).cache().select(pl.len()).collect()` | 1,872 | 22 | 0.70 | 0.10 |
| `pl.scan_parquet("fact.parquet").sink_batches(lambda part: None)` | 134 | 54 | 0.49 | 0.53 |
| `pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50).sink_parquet("out.parquet")` | 78 | 62 | 0.80 | 0.91 |
| `pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50).sink_csv("out.csv")` | 66 | 48 | 0.79 | 0.84 |
| `pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50).sink_ndjson("out.ndjson")` | 71 | 54 | 0.96 | 0.98 |
| `pl.scan_parquet("fact.parquet").filter(pl.col("price") > 50).sink_ipc("out.arrow")` | 72 | 49 | 0.65 | 0.60 |

</details>

<details>
<summary><b>Whole programs</b> (36)</summary>

| Program | DataFrame MB | LazyFrame MB | Peregrine MB | Peregrine, lazy MB | DataFrame s | LazyFrame s | Peregrine s | Peregrine, lazy s |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| `read_all` | 1,891 | 1,887 | 109 | 398 | 1.22 | 1.20 | 0.88 | 1.51 |
| `filter_sum` | 2,558 | 34 | 26 | 24 | 0.74 | 0.12 | 0.14 | 0.14 |
| `filter_rows` | 1,932 | 117 | 53 | 101 | 0.75 | 0.47 | 0.55 | 0.56 |
| `with_columns` | 2,323 | 691 | 59 | 237 | 1.28 | 0.58 | 0.44 | 0.70 |
| `group_low` | 1,880 | 145 | 52 | 45 | 0.80 | 0.26 | 0.26 | 0.21 |
| `group_high` | 3,728 | 727 | 189 | 244 | 2.40 | 0.82 | 0.74 | 0.88 |
| `group_high_string` | 4,391 | 1,615 | 306 | 435 | 3.90 | 2.54 | 1.51 | 4.01 |
| `group_median` | 3,356 | 679 | 97 | 96 | 1.12 | 0.48 | 0.32 | 0.32 |
| `sort_float` | 4,631 | 3,686 | 448 | 765 | 5.58 | 5.53 | 3.13 | 3.85 |
| `sort_string` | 4,631 | 3,781 | 451 | 865 | 8.94 | 6.66 | 3.70 | 4.62 |
| `top_k` | 4,842 | 269 | 76 | 73 | 7.39 | 0.42 | 0.41 | 0.40 |
| `join_group` | 3,553 | 428 | 118 | 119 | 2.83 | 0.59 | 0.53 | 0.51 |
| `join_left` | 2,888 | 2,392 | 243 | 723 | 2.52 | 2.32 | 1.63 | 2.40 |
| `window_mean` | 2,204 | 529 | 88 | 254 | 1.22 | 0.36 | 0.40 | 0.41 |
| `unique` | 3,285 | 437 | 152 | 155 | 1.58 | 0.43 | 0.43 | 0.41 |
| `duplicates` | 4,419 | 1,665 | 193 | 479 | 5.73 | 8.89 | 1.83 | 6.96 |
| `by_day` | 3,232 | 163 | 45 | 48 | 0.97 | 0.31 | 0.25 | 0.22 |
| `files_filter` | 1,929 | 131 | 48 | 114 | 0.85 | 0.56 | 0.53 | 0.55 |
| `files_concat` | 2,921 | 131 | 204 ▲ | 105 | 1.31 | 0.22 | 0.28 | 0.24 |
| `lazy_from_eager` | 2,559 | 54 | 101 ▲ | 38 | 0.92 | 0.26 | 0.35 ▲ | 0.25 |
| `csv_group` | 2,471 | 451 | 207 | 54 | 1.27 | 0.44 | 1.19 ▲ | 0.36 |
| `csv_session` | 2,662 | 593 | 205 | 156 | 5.07 | 3.44 | 4.28 ▲ | 3.96 |
| `ipc_session` | 2,428 | 1,114 | 164 | 805 | 1.81 | 0.99 | 0.86 | 0.71 |
| `session` | 3,904 | 1,584 | 233 | 297 | 2.49 | 1.81 | 2.10 ▲ | 2.04 |
| `session_derived` | 3,454 | 1,493 | 335 | 345 | 2.85 | 1.39 | 1.36 | 1.08 |
| `in_memory` | 2,779 | – | 1,468 | – | 4.79 | – | 3.05 | – |
| `cleanup` | 4,558 | 1,215 | 132 | 334 | 1.47 | 0.67 | 1.23 ▲ | 1.11 |
| `features` | 4,820 | 1,565 | 504 | 535 | 5.56 | 3.81 | 2.22 | 2.14 |
| `first_rows` | 2,752 | 304 | 46 | 139 | 1.18 | 0.21 | 0.20 | 0.29 |
| `describe` | 2,007 | 1,642 | 108 | 551 | 1.20 | 1.06 | 1.01 | 2.38 |
| `pivot` | 2,787 | – | 250 | – | 4.92 | – | 0.89 | – |
| `reshape` | 7,332 | – | 137 | – | 2.69 | – | 1.11 | – |
| `groups` | 2,970 | – | 504 | – | 4.75 | – | 3.10 | – |
| `chunks` | 2,098 | – | 234 | – | 0.68 | – | 0.38 | – |
| `series_filter` | 2,565 | 278 | 48 | 120 | 1.07 | 0.47 | 0.47 | 0.59 |
| `series_values` | 3,001 | 1,918 | 185 | 486 | 8.43 | 2.36 | 1.80 | 2.09 |

</details>

<details>
<summary><b>The 22 queries of TPC-H</b> (22)</summary>

| Query | DataFrame MB | LazyFrame MB | Peregrine MB | Peregrine, lazy MB | DataFrame s | LazyFrame s | Peregrine s | Peregrine, lazy s |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| `tpch_1` | 4,651 | 201 | 185 | 185 | 1.33 | 0.47 | 0.51 | 0.51 |
| `tpch_2` | 389 | 35 | 51 | 27 | 0.15 | 0.04 | 0.17 ▲ | 0.05 |
| `tpch_3` | 4,294 | 62 | 45 | 43 | 1.41 | 0.15 | 0.21 | 0.19 |
| `tpch_4` | 4,418 | 92 | 59 | 60 | 1.10 | 0.12 | 0.10 | 0.11 |
| `tpch_5` | 10,026 | 79 | 70 | 59 | 3.13 | 0.14 | 0.20 | 0.19 |
| `tpch_6` | 2,942 | 46 | 33 | 33 | 0.75 | 0.09 | 0.14 | 0.12 |
| `tpch_7` | 3,593 | 446 | 157 | 71 | 1.27 | 0.35 | 0.37 | 0.31 |
| `tpch_8` | failed | 72 | 84 | 75 | failed | 0.17 | 0.20 | 0.20 |
| `tpch_9` | failed | 143 | 107 | 100 | failed | 0.25 | 0.33 ▲ | 0.26 |
| `tpch_10` | 13,280 | 138 | 121 | 116 | 4.53 | 0.23 | 0.35 ▲ | 0.24 |
| `tpch_11` | 1,033 | 91 | 48 | 44 | 0.34 | 0.07 | 0.12 | 0.04 |
| `tpch_12` | 7,391 | 40 | 32 | 32 | 2.80 | 0.10 | 0.13 | 0.13 |
| `tpch_13` | 1,641 | 161 | 178 | 138 | 0.77 | 0.24 | 0.27 | 0.25 |
| `tpch_14` | 7,386 | 59 | 53 | 50 | 3.18 | 0.12 | 0.14 | 0.13 |
| `tpch_15` | 2,742 | 58 | 50 | 45 | 0.62 | 0.09 | 0.14 | 0.12 |
| `tpch_16` | 1,002 | 52 | 79 | 41 | 0.38 | 0.07 | 0.09 | 0.08 |
| `tpch_17` | 3,234 | 256 | 77 | 75 | 0.89 | 0.17 | 0.21 | 0.16 |
| `tpch_18` | 5,482 | 346 | 399 | 170 | 1.52 | 0.31 | 0.37 | 0.30 |
| `tpch_19` | 7,462 | 43 | 35 | 35 | 3.49 | 0.11 | 0.14 | 0.15 |
| `tpch_20` | 3,792 | 169 | 91 | 112 | 1.08 | 0.19 | 0.28 ▲ | 0.20 |
| `tpch_21` | 11,642 | 476 | 237 | 237 | 4.62 | 0.56 | 0.95 ▲ | 0.57 |
| `tpch_22` | 650 | 42 | 51 | 33 | 0.26 | 0.05 | 0.12 ▲ | 0.04 |

</details>

<!-- results: end -->
