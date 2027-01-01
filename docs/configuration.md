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
Empty or single-row batches and unsupported data types can stay plain. The setting leaves
Parquet encoding, already stored data and temporary storage inside operators such as sorts and
joins unchanged.

## Environment variables

| Variable | |
|---|---|
| `PEREG_MEMORY_COMPRESSION` | Storage policy for reads and retained results. One of `auto` (default), `always`, `never`. |
| `PEREG_DEFER_MIN_MB` | Read files at once that take less memory than this. Default 64; `inf` reads all files at once. Files that take 4 MB or more are no longer read at once when a program has read this much from such files. |
| `PEREG_COMPRESS_MIN_MB` | Keep results that take less memory than this as they are. Default 16. |
| `POLARS_PARTITIONED_GROUP_BY_MIN_BYTES` | Aggregations that need all values of a group split their rows into parts from this size on. Default 32 MB. |
| `POLARS_GROUP_BY_SAMPLE_ROWS` | Estimate the number of groups from this many rows. Default 131072; 0 splits rows into parts only for aggregations that need all values of a group. |
| `POLARS_OOC_MEMORY_BUDGET_MB` | Compress intermediate data when the process uses more memory than this. If not set, when a query uses 500 MB on top of what was in use before it, or 300 MB if it only groups rows. |
