---
title: Limits and Caps
aliases: [Compiler Limits, Caps]
tags: [compiler, reference, troubleshooting]
verified: 2026-11-29
---

# Limits and Caps

The compiler enforces these safety limits. Errors are reported with file, line and column; see [[Reading Diagnostics]].

## Source and project limits

| Limit | Value |
|---|---|
| Source file size | 32 MiB |
| Total source across a project | 256 MiB |
| Number of files | 4096 |
| `#connect` nesting levels | 256 |
| Tokens per file | 48 million |
| Parenthesis / expression nesting | 256 levels; error at 257 |
| Statement nesting | 256 levels; error at 257 |
| Expression chain length | 1000 terms accepted; fails at 1001 |
| Builtin argument count | 999 (`nargs >= 1000` is rejected) |

## Data limits

| Limit | Value |
|---|---|
| Tensor elements | 134,217,728 |
| Whole-file read | 1 GiB |
| Dataset values per table | 134,217,728 |
| Checkpoint array values | 134,217,728 |
| Old text `f64` checkpoint | 16 million values |
| Object file size | 512 MiB |
| External command captured output | 64 MiB total |
| Open streaming datasets | 64 |
| JSON nesting depth | 256 |

## Runtime limits

| Limit | Value | Result |
|---|---|---|
| `bc::range(...)` elements | 50,000,000 | Error suggesting `thru` or a counter loop |
| String repetition | 1 GiB | `string repetition is too large (limit 1 GiB)` |
| Vector repetition | 134,217,728 elements | Runtime limit error |
| Call depth | Derived from the stack budget; minimum 256 | `maximum recursion depth exceeded (...)` |

The call-depth cap is computed from the configured stack budget and a per-call estimate, so it is not a single fixed number on every machine. See [[03 - Control Flow]] for non-allocating loops and [[16 - Error Handling]] for catchable runtime errors.

## Diagnostics

Each diagnostic bag caps at **100 errors** and **200 warnings**; the final line counts that bag. Builds create separate bags per file/stage, so a full build can print more. Use `csyc build --log build.log` for the complete record; see [[Reading Diagnostics]].

> [!tip] If a large dataset exceeds the whole-file limit, use [[Datasets - Parquet and Binary|streaming batch readers]]. They keep only one batch and one Parquet row group in memory.

## Related

- [[17 - Compiler Usage]]
- [[11 - Packed Arrays]]
- [[Datasets - Parquet and Binary]]
- [[MOC - Troubleshooting]]
