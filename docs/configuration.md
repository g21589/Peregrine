# Configuration

The defaults suit most programs. The settings of Polars work as well, from `pl.Config` and from the
environment, except `POLARS_OOC_SPILL_DIR` and `POLARS_OOC_DISK_BUDGET_MB`, as Peregrine writes no
temporary files. Peregrine reads the `POLARS_*` variables, so that settings such as `POLARS_MAX_THREADS`
keep working. Its own `Config` writes to `PEREG_*` variables, which take precedence, and does not
change the `Config` of Polars in the same program.

## Memory compression

`auto` uses the size thresholds below. `always` compresses eligible results even when small.
`never` keeps those results uncompressed and skips the compressed cache for repeatedly read file
columns. Large local files can stay deferred in all three modes.

```python
import pereg as pl

pl.Config.set_memory_compression("always")
df = pl.read_parquet("sales.parquet", memory_compression="never")
with pl.Config(memory_compression="auto"):
    other = pl.read_parquet("other.parquet")
pl.Config.set_memory_compression(None)  # Restore the default.
```

The configuration applies to new reads and results that Peregrine can store compressed.
A `read_parquet` argument overrides it only for that read and its file cache, even if the file
is read later. Passing `"auto"` explicitly selects the thresholds. Omitting the argument or
passing `None` inherits the current setting. With PyArrow, `always` compresses after conversion.
Empty or single-row batches and unsupported data types can stay plain. This setting leaves already
stored data and temporary storage inside operators such as sorts and joins unchanged.

### Format and algorithm

Data in memory has the format `native` by default, which is [made for
speed](how-it-works.md#how-the-data-is-compressed). `parquet` stores the same blocks as pages of a
Parquet file instead, with the encodings and the algorithms of Parquet:

```python
pl.Config.set_memory_compression_format("parquet")
pl.Config.set_memory_compression_algorithm("zstd", level=3)
with pl.Config(memory_compression_algorithm="snappy"):  # Selects Parquet too.
    df = pl.read_parquet(buffer)
pl.Config.set_memory_compression_format(None)  # Restore the default.
pl.Config.set_memory_compression_algorithm(None)
```

| Algorithm | Levels | |
|---|---|---|
| `uncompressed` | | Only the encodings of Parquet, which make text hardly smaller |
| `snappy`, `lz4` | | The fastest to read after `uncompressed` |
| `zstd` | 1 to 22 | The default of `parquet`, with level 3. Takes the least memory |
| `gzip` | 0 to 9 | Larger and slower than `zstd` |
| `brotli` | 0 to 11 | As small as `zstd`, but the slowest |

`native` suits most programs: it is the fastest, and only text that repeats a lot takes less memory as
Parquet with Zstandard. This is how much memory three tables take, 400,000 rows of a [web
log](https://github.com/ClickHouse/ClickBench), 3 million taxi trips and 3 million order lines of TPC-H,
and how much data per second one thread compresses and decompresses:

| | Web log | Taxi trips | Order lines | Compress | Decompress |
|---|---:|---:|---:|---:|---:|
| Not compressed | 309 MB | 396 MB | 446 MB | | |
| `native` | 24 MB | 44 MB | 66 MB | 1.10 GB/s | 4.36 GB/s |
| `parquet`, `uncompressed` | 54 MB | 60 MB | 131 MB | 0.48 GB/s | 2.37 GB/s |
| `parquet`, `snappy` | 32 MB | 55 MB | 85 MB | 0.42 GB/s | 1.91 GB/s |
| `parquet`, `lz4` | 31 MB | 55 MB | 85 MB | 0.41 GB/s | 2.04 GB/s |
| `parquet`, `zstd` 1 | 25 MB | 50 MB | 73 MB | 0.37 GB/s | 1.57 GB/s |
| `parquet`, `zstd` 3 | 23 MB | 50 MB | 71 MB | 0.33 GB/s | 1.54 GB/s |
| `parquet`, `gzip` 1 | 30 MB | 55 MB | 83 MB | 0.28 GB/s | 1.40 GB/s |
| `parquet`, `brotli` 1 | 26 MB | 50 MB | 74 MB | 0.24 GB/s | 0.87 GB/s |

Whole programs do other work too, so that they differ less. These use TPC-H with 12 million order
lines, which they read from a buffer, on 4 cores
([`memory_formats.py`](../acceptance/memory_formats.py)):

| | Memory after reading | Read | Ten aggregations | Medians of 400,000 groups | Join | Sort |
|---|---:|---:|---:|---:|---:|---:|
| `native` | 305 MB | 2.0 s | 2.9 s | 3.9 s | 10.4 s | 5.4 s |
| `parquet`, `uncompressed` | 567 MB | 3.0 s | 4.1 s | 4.4 s | 10.8 s | 7.7 s |
| `parquet`, `snappy` | 380 MB | 3.5 s | 4.2 s | 5.5 s | 11.2 s | 6.9 s |
| `parquet`, `lz4` | 381 MB | 3.5 s | 4.4 s | 5.1 s | 10.9 s | 7.0 s |
| `parquet`, `zstd` 1 | 337 MB | 4.0 s | 4.5 s | 5.9 s | 12.9 s | 7.8 s |
| `parquet`, `zstd` 3 | 332 MB | 4.4 s | 4.8 s | 6.7 s | 13.3 s | 7.6 s |
| `parquet`, `gzip` 1 | 375 MB | 4.6 s | 5.0 s | 7.6 s | 15.9 s | 8.0 s |
| `parquet`, `brotli` 1 | 341 MB | 6.0 s | 6.3 s | 9.0 s | 19.8 s | 9.3 s |

- Both options apply to data that is stored from then on. A DataFrame keeps its format, and results
  are the same with every format.
- `native` has no algorithm to choose. To set an algorithm therefore selects `parquet`, unless the
  format is set to `native`.
- Sorts, `gather`, `join_where` and quantiles always use `native` while they run, as they read single
  rows in any order. Parquet can only read whole pages: 50 rows from the middle of a block take it 70
  to 350 microseconds, and `native` 1 to 6. The stored results have the chosen format.
- A page has 128 KB before compression. Columns get a dictionary if that is smaller, and otherwise
  `DELTA_BINARY_PACKED` for integers, `DELTA_LENGTH_BYTE_ARRAY` for strings, `BYTE_STREAM_SPLIT` for
  floats and `RLE` for booleans. The structure of lists and structs stays in the native format.
- Files that `write_parquet` writes do not change. They have the argument `compression`.

## Environment variables

| Variable | |
|---|---|
| `PEREG_MEMORY_COMPRESSION` | Storage policy for reads and retained results. One of `auto` (default), `always`, `never`. |
| `PEREG_MEMORY_COMPRESSION_FORMAT` | Format of the data that is kept compressed, `native` (default) or `parquet`. |
| `PEREG_MEMORY_COMPRESSION_ALGORITHM` | Algorithm for `parquet`, also with a level: `uncompressed`, `snappy`, `lz4`, `zstd` (default), `gzip` or `brotli:5`. |
| `PEREG_DEFER_MIN_MB` | Read files at once that take less memory than this. Default 64; `inf` reads all files at once. Files that take 4 MB or more are no longer read at once when a program has read this much from such files. |
| `PEREG_COMPRESS_MIN_MB` | Keep results that take less memory than this as they are. Default 16. |
| `POLARS_PARTITIONED_GROUP_BY_MIN_BYTES` | Aggregations that need all values of a group split their rows into parts from this size on. Default 32 MB. |
| `POLARS_GROUP_BY_SAMPLE_ROWS` | Estimate the number of groups from this many rows. Default 131072; 0 splits rows into parts only for aggregations that need all values of a group. |
| `POLARS_OOC_MEMORY_BUDGET_MB` | Compress intermediate data when the process uses more memory than this. If not set, when a query uses 500 MB on top of what was in use before it, or 300 MB if it only groups rows. |
