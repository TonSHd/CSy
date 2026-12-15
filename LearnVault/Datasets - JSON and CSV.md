---
title: Datasets - JSON and CSV
aliases: [JSON, JSONL, CSV, Datasets]
tags: [datasets, json, csv, files]
verified: 2026-11-29
---

# Datasets - JSON and CSV

All dataset functions live in `bc`.

> [!warning] Saves write to a temporary file and rename it on success, so an ordinary failed save does not leave a half-written target. There is **no `fsync` durability guarantee**, and a hard kill (`SIGKILL`), `abort` or segfault can leave a `.tmp.<pid>` file behind or fail to preserve the newest checkpoint. Cleanup covers normal exit, `SIGINT`, `SIGTERM` and `SIGHUP`.

Errors are catchable. **JSON/JSONL** errors include the path and line/column. **CSV** errors include the line and column *name*, but not the file path. See [[Reading Diagnostics]] and [[16 - Error Handling]].

## JSON

```csy
v = bc::json_parse("{\"a\": [1, 2.5, true, null]}");
text = bc::json_stringify(v);
pretty = bc::json_stringify(v, true);
data = bc::load_json("config.json");
bc::save_json("out.json", data, true);   # third arg = pretty
```

- Objects → dicts, arrays → vectors, `null` → `none`.
- A number with no fraction/exponent that fits in 64 bits is an int; otherwise a float.
- Strict parser: no trailing commas, comments, leading zeros; strings must be valid UTF-8.
- Extension: `NaN`, `Infinity`, `-Infinity` are accepted because Python writes them.
- Nesting deeper than 256 levels is refused.
- Dict keys are written in **insertion order**, so the same data with the same insertion order produces the same file.
- `NaN`/infinity are written as `null`; floats keep a `.0` or exponent so they read back as floats.

JSON output follows the same insertion order as ordinary dict printing and iteration; see [[10 - Dictionaries]].

## JSONL

```csy
rows = bc::load_jsonl("train.jsonl");
first_100 = bc::load_jsonl("train.jsonl", 100);
bc::save_jsonl("copy.jsonl", rows);
```

One JSON value per line; blank lines skipped; `\r\n` and a leading BOM accepted. A bad line is reported with its line number.

## CSV / TSV

```csy
t = bc::load_csv("data.csv");
t["names"]; t["rows"];
x = t["columns"]["height"];
bc::save_csv("out.csv", t);
bc::save_csv("out2.csv", {"a": [1, 2, 3], "b": ["x", "y", "z"]});
bc::save_csv("semi.csv", t, {"delimiter": ";"});
```

`load_csv` returns a table dict with `names`, `rows` and `columns` - the same shape as `load_parquet`.

Whole-file loads infer types from the requested rows. A positive `max_rows` limits inference to those rows. Streaming infers from the first 10,000 rows. Explicitly typed columns skip inference.

| Column content | Result |
|---|---|
| all `true`/`false` (any case) | vector of bools |
| all whole numbers fitting 64 bits | vector of ints |
| other numbers, including `nan`/`inf` | `f64_array` (ready for `ai::`) |
| anything else | vector of strings |

Empty cell → `none` (bool/int vector), `NaN` (`f64_array`), or empty string (string vector).

**Load options** (second argument dict): `delimiter` (one character; `.tsv` defaults to tab), `header` (`false` → columns `col0`, `col1`, …), `columns` (names to load), `types`, `max_rows`.

`types` maps column names to `int`/`i64`, `f64`/`float`/`double`, `bool`, or `str`/`string`.

Quoted fields, doubled quotes, newlines inside quotes, `\r\n` and BOM are handled. Wrong field count or a cell that does not fit its type is an error naming the line and column name - but not the file path.

`save_csv(path, table[, options])` also accepts an options dict; `delimiter` is the only save option.

> [!warning] `save_csv` writes `"007"` as text and reads it back as `7` unless you pass `types`.

## One call for everything

```csy
lines = bc::load_text("corpus.txt");
bc::save_text("copy.txt", lines);
data = bc::load_dataset("train.jsonl");
bc::save_dataset("train.parquet", table);
```

Format picked from the extension: `.parquet`/`.pq`, `.csv`/`.tsv`, `.jsonl`/`.ndjson`, `.json`, `.bin`, else plain text. Extra arguments are **forwarded verbatim** to the format-specific function; they only work when they match that signature (for example CSV options or the JSON pretty flag).

`bc::to_f64(nested_vector)` flattens rectangular numeric vectors into one `f64_array`.

> [!warning] Whole-file limits are format-dependent. JSON/JSONL/bin/text are limited by the 1 GiB raw-file cap; CSV/Parquet use cell, page, footer and memory-budget caps; `f64` checkpoints cap at 134,217,728 values. Use batch readers when those limits are reached; see [[Datasets - Parquet and Binary]].

## Related

- [[Datasets - Parquet and Binary]]
- [[Data Analysis]]
- [[File Operations]]
- [[Cookbook - Parquet Training]]
