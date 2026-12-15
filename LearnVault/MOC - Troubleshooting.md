---
title: MOC - Troubleshooting
aliases: [Troubleshooting, Debug CSy]
tags: [moc, troubleshooting]
verified: 2026-12-06
---

# MOC - Troubleshooting

Find a row that matches the message or symptom, then read the linked note. For how to read the diagnostic itself, see [[Reading Diagnostics]].

## Compile-time errors

| Symptom / message | Likely cause | Read |
|---|---|---|
| `'x' is being read before it has a value` | Use before first assignment (top level is an error, loops a warning) | [[02 - Variables]], [[20 - Common Errors|Common Errors]] |
| `module 'basic' has no member '…'` / `unknown builtin` | Misspelled or non-existent `bc::` name | [[12 - Built-in Functions]], [[Compiler Internals]] |
| `expected a method ('func ...') inside class` | `var`/assignment at class level | [[05 - Classes]], [[20 - Common Errors|Common Errors]] |
| `expected an expression but got 'func'` | Passed the `func` keyword instead of a function value | [[Functional Operations]], [[20 - Common Errors|Common Errors]] |
| `'name' is private in ...` / `'name' is not exposed by connection` | `#connect` allowlist or `_` private name | [[14 - Projects and Modules]] |
| `connection cycle detected` | Connected files form a cycle | [[14 - Projects and Modules]] |
| `#connect expects a .csy source file` | Connected a `.cso` or non-source path | [[14 - Projects and Modules]] |
| `cannot be used as a namespace name` | File name is not an identifier; add `as name` | [[14 - Projects and Modules]] |
| Wrong argument count on `name(...)` | Compile-time arity error | [[04 - Functions]] |
| Linker warning then runtime arity error | Connected `ns::f(...)` arity is not checked semantically | [[14 - Projects and Modules]] |
| `unknown name 'double'` | Used a connected name without `namespace::` | [[14 - Projects and Modules]] |
| `match`/`case`/`lambda` behaves like a name | Only special in specific syntactic positions | [[Reserved Keywords]], [[Match]], [[Lambdas and Comprehensions]] |
| `tensor nesting is too deep` | Nesting over the limit | [[Limits and Caps]], [[01 - Data Types]] |
| Syntax error near `if` on the next line | Missing `;` before a conditional expression | [[Known Quirks]] |
| `unexpected token` with no obvious bad character | Check the lexer's token categories and reserved/context-sensitive words | [[18 - Reserved Keywords]], [[15 - Special Syntax]] |

## Runtime errors

| Symptom / message | Likely cause | Read |
|---|---|---|
| `vector index … out of bounds` | Index outside `0..len-1` or invalid negative index | [[09 - Vector Operations]], [[20 - Common Errors|Common Errors]] |
| `cannot compare numbers with strings` | Ordered comparison of mixed types; use `==` or convert | [[07 - Operators]], [[20 - Common Errors|Common Errors]] |
| `range expects one to three numbers` | Bad `bc::range` call; use `thru` for loops | [[03 - Control Flow]], [[Built-in Functions]] |
| `range(...) would build a vector of ... elements` | 50,000,000-element runtime cap; use `thru` or a counter loop | [[Limits and Caps]], [[03 - Control Flow]] |
| `maximum recursion depth exceeded` | Call depth exceeded; add a base case or iterate | [[Limits and Caps]], [[16 - Error Handling]] |
| `string repetition is too large` / vector repetition limit | Repetition exceeds 1 GiB or 134,217,728 elements | [[Limits and Caps]], [[08 - String Operations]] |
| `integer overflow` / shift error | 64-bit overflow, shift ≥ 64 or oversized result | [[07 - Operators]], [[Numbers and Literals]] |
| `bc::push` on array error | `f64_array`/`i64_array` has fixed size | [[11 - Packed Arrays]] |
| `NaN` results everywhere | Nulls from Parquet/CSV are `NaN`; test with `isnan` and fill | [[Datasets - Parquet and Binary]], [[Cookbook - Recipes]] |
| `bc::mean` of empty collection | No elements; check length first | [[Math Functions]] |
| Assertion failure | `bc::assert` with false condition; catchable | [[16 - Error Handling]] |
| Unexpected line in native error | Native array write reports call-site line; use `CSY_NO_NATIVE_JIT=1` | [[Native JIT]], [[Known Quirks]] |

## Output and parsing traps

| Symptom | Likely cause | Read |
|---|---|---|
| `o>x > 4` prints only `x` | Bare `>` starts the next print item; wrap `>` comparisons | [[15 - Special Syntax]], [[Known Quirks]] |
| Printed conditional / `in` / lambda looks wrong | Wrap in parentheses after `>` | [[Known Quirks]] |
| `f"{x:...}"` parsed oddly | Bare `:` starts a format spec; parenthesize conditionals/lambdas | [[F-Strings and Formatting]] |
| `#**********` not treated as block comment | `#*` needs following whitespace and later `*#`; EOF does not count | [[15 - Special Syntax]] |
| Vector unpack ignores extra items | `a, b = v` silently drops the rest | [[02 - Variables]], [[Known Quirks]] |

## Data and file issues

| Symptom | Likely cause | Read |
|---|---|---|
| Missing dataset file / half written output | Atomic saves, missing paths return `none` for some functions | [[File Operations]], [[Datasets - JSON and CSV]] |
| Parquet codec/encoding refused | Unsupported codec; rewrite with SNAPPY/GZIP/ZSTD/UNCOMPRESSED | [[Datasets - Parquet and Binary]] |
| CSV column type wrong for `"007"` | Type guessing; pass `types` option | [[Datasets - JSON and CSV]] |
| Streaming writer saved nothing | `close_dataset` never called | [[Datasets - Parquet and Binary]] |
| Checkpoint load rejects file | Header/size/checksum mismatch; old text limits | [[11 - Packed Arrays]] |

## AI and training issues

| Symptom | Likely cause | Read |
|---|---|---|
| Loss explodes with row count | `mlp_train` sums gradients by default; pass `"mean"` | [[13 - AI Operations - Basics]] |
| Constructor aliases missing | `#inc nvidia`/`#inc cuda` deprecated | [[19 - Deprecated Features]] |
| `ai::matmul` with nested vectors | Needs packed `f64_array` buffers and shape args | [[13 - AI Operations - Basics]] |
| CUDA compile rejects layer | `batch_norm`, `dropout` or a recompute segment unsupported on CUDA trainers | [[AI - Neural Layers]], [[AI - GPU Training]] |
| Fixed batch mismatch in `train_step` | Batch rows must equal compiled batch; use `batch_indices(..., true)` | [[AI - Compiled Models]] |
| `ai::forward` unavailable on CUDA trainer | Use `evaluate_batch(...)["predictions"]` | [[AI - GPU Training]] |
| fp16 skips updates / loss scale changes | Dynamic loss scaling and overflow retries | [[AI - Compiled Models]] |
| Restore fails after rebuild | Model signature must match; checkpoint version/state | [[AI - Compiled Models]] |
| Early stopping never stops | Check `patience`, `min_delta`, `mode`, and that the metric is finite | [[AI - Compiled Models]] |
| Cross-attention context error | Check `tap`, `shape: [tokens, features]`, `offset`, and fusion-branch restrictions | [[AI - Neural Layers]] |
| Token id / embedding id error | Id outside `0..vocab-1` or fractional | [[AI - Neural Layers]], [[AI - Language Models]] |

## Compiler and environment

| Symptom | Likely cause | Read |
|---|---|---|
| Native JIT slower or disabled | Function writes module variables, string/vector work, shadowed builtin | [[Native JIT]] |
| Cache reused after moving files | Cache key is generated C source, not paths/lines | [[Native JIT]] |
| Build log missing on failure | `--log` file path restrictions | [[Reading Diagnostics]] |
| Extra "voice" line in output | Cooler Compiler enabled and output is a terminal | [[17 - Compiler Usage]] |
| Program arguments become compiler inputs | Need `--` separator | [[12 - Built-in Functions]] |
| `--deep` deprecation warning | Still accepted as a debug dump; use `--verbose` for the build log | [[19 - Deprecated Features]] |
| CCM has no color or reports a missing table | `NO_COLOR`/`TERM=dumb`, or `CSYC_DATA_DIR` points away from `ccm_table.bin` | [[17 - Compiler Usage]] |
| CUDA library not found or load is silent | `CSY_AI_CUDA_LIBRARY` path, `CSY_CUDA_DEBUG`, or `CSY_LLM_PROFILE` | [[AI - GPU Training]], [[17 - Compiler Usage]] |
| Tuning file appears in an unexpected location | `XDG_CACHE_HOME` changes the default AI tuning cache | [[17 - Compiler Usage]] |
| `csyc run file.cso` recompiles or asks for approval again | A newer sibling `.csy`/`project.csp` or source triggered freshness rebuild | [[17 - Compiler Usage]], [[Process and Shell]] |
| Approval prompt returns after editing a `proc::run` call | Site key includes source fingerprint, line, column and builtin | [[Process and Shell]], [[Compiler Internals]] |
| Build fails in a named stage | Use the stage map to find the responsible compiler source | [[Compiler Internals]], [[Reading Diagnostics]] |

## Escalation checklist

1. Reproduce with the smallest possible `.csy` file.
2. Note the exact header from [[Reading Diagnostics]]: file, line, column, and kind (`error` or `warning`).
3. Check [[Known Quirks]] and the relevant note's warning callouts.
4. Compare to a verified example in [[Local Examples Map]] or the `tests/cases` directory.
5. If the note disagrees with the compiler, trust the local compiler and update the note.
6. If the failure names a build stage, use [[Compiler Internals]] to jump to the responsible source area.
