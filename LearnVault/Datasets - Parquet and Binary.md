---
title: Datasets - Parquet and Binary
aliases: [Parquet, Streaming datasets, bin tensors]
tags: [datasets, parquet, streaming]
verified: 2026-11-29
---

# Datasets - Parquet and Binary

## Parquet

```csy
t = bc::load_parquet("data.parquet");
x = t["columns"]["height"];
names = t["names"];
rows = t["rows"];

some = bc::load_parquet("data.parquet", ["height", "label"]);
head = bc::load_parquet("data.parquet", none, 1000);
bc::save_parquet("out.parquet", t);
bc::save_parquet("out2.parquet", {"a": [1,2,3], "b": ["x","y","z"]});
```

`load_parquet` returns `names` (file order), `rows`, and `columns` (name → column). Float/double columns become `f64_array`; int, bool and string columns become vectors. A null is `none` in a vector and `NaN` in an `f64_array`. The third argument loads only enough row groups to reach that many rows, cut to exactly that count.

`save_parquet` takes the same table shape or a plain dict of columns (written in sorted name order). A column is an `f64_array` or a vector of one kind of value; ints mixed with floats become doubles. Files are uncompressed, one row group per 1,048,576 rows.

**Reads:** flat tables; UNCOMPRESSED, SNAPPY, GZIP, ZSTD; PLAIN, dictionary (`PLAIN_DICT`/`RLE_DICT`), BYTE_STREAM_SPLIT, RLE data pages for booleans, and RLE/bit-packed hybrid encoding for levels and dictionary indices; data page versions 1 and 2. Dates/timestamps/decimals come back as raw numbers; struct fields become path-named columns (`person.age`); list columns become one vector per row.

> [!warning] Not supported (clear error): nested lists, LZ4, Brotli, DELTA encodings, INT96, fixed-length byte columns, encrypted files. Rewrite unsupported files with an external tool using a supported codec/encoding.

The built-in ZSTD decoder handles the frame features it implements, verifies content checksums when present, and rejects dictionary frames. ZSTD decoding adds processing time; profile your files if it matters.

## .bin tensors

```csy
bc::save_bin("images.bin", [[1,2,3],[4,5,6]]);
r = bc::load_bin("images.bin");
r["shape"]; r["data"];
bc::save_bin("w.bin", weights, [2,3]);
bc::save_bin("w32.bin", weights, [2,3], "f32");
```

Self-describing file: dtype, shape, values, checksum. `dtype`: `f64` (default for float data), `f32`, `i64` (default for int vectors), `i32`, `u8`. `load_bin` returns `dtype`, `shape`, `data` (flat row-major `f64_array`). Damaged/truncated files are refused; `i64` values not exactly representable as doubles are an error.

Headerless files:

```csy
x = bc::load_bin_raw("features.bin", "f32");
y = bc::load_bin_raw("with_header.bin", "u8", 16);  # skip 16-byte header
bc::save_bin_raw("out.bin", x, "f32");
```

All values are little-endian.

## Streaming readers and writers

```csy
h = bc::open_dataset("train.parquet", {"columns": ["x", "label"]});
total = 0;
while true:
    batch = bc::next_batch(h, 4096);
    if batch == none:
        stop;
    ::ext
    total += batch["rows"];
::ext
bc::close_dataset(h);

out = bc::create_dataset("features.parquet");
bc::write_batch(out, {"names": ["x"], "columns": {"x": values}});
bc::close_dataset(out);
```

- Streaming keeps only batch/row-group sized data in memory; actual footprint depends on batch size, row width and format.
- `reset_dataset(h)` restarts; `dataset_info(h)` describes; `close_dataset(h)` releases. At most 64 open datasets.
- Batch shapes: Parquet/CSV/TSV → table; JSONL/text → vector of rows/lines; `.bin` → `{dtype, shape, data}` with rows in `shape[0]`.
- CSV streaming fixes column types from the first 10,000 rows; pass `types` to override.
- `.bin` raw: `{"raw": "f32", "row_len": 784, "offset": 0}`.
- Parquet writer: first batch fixes names/types; column types must match (ints may be added to a float column), all nullable.
- `.bin` writer: first batch fixes dtype and dimensions after the first.
- CSV/TSV writer: first batch fixes the header.
- `.json` is a single value and cannot be streamed.

> [!warning] A writer that is never closed saves nothing and prints a warning at program end.

## ML split helpers

```csy
parts = ai::split_indices(1000, 0.8, 0.1, 42);
train_order = ai::shuffle_indices(parts["train"], 9);
stats = ai::standardizer_new(width);
stats = ai::standardizer_update(stats, flat, rows, width);
stats = ai::standardizer_finalize(stats);
x = ai::standardizer_apply(flat, rows, width, stats);
encoder = ai::label_encoder_fit(labels);
ids = ai::label_encoder_encode(labels, encoder);  # i64_array, -1 for unknown
batches = ai::batch_indices(indices, batch_size[, drop_last]);
```

Split helpers cap index vectors at 10,000,000 entries; fit standardization only on training rows. Batch adapters: `ai::batch_from_table`, `ai::batch_from_bin`, `ai::batch`, `ai::indices_in_range`, `ai::batch_select_rows`. The helpers can be used with batches from streaming readers; batch selection is explicit.

## Related

- [[Datasets - JSON and CSV]]
- [[Data Analysis]]
- [[Cookbook - Parquet Training]]
- [[11 - Packed Arrays]]
