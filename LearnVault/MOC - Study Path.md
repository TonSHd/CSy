---
title: MOC - Study Path
aliases: [Study Path, Learning Path]
tags: [moc, study]
verified: 2026-11-29
---

# MOC - Study Path

A dependency-ordered route through the vault.

1. Run the example in [[00 - Getting Started]].
2. Read the foundations below, then try the first three [[Study Exercises]].
3. Run the [[Complete Example]] and use [[14 - Projects and Modules]] to split a program into multiple files.

For datasets and models, continue with Stage 4. For a slow numeric loop, begin with [[Native JIT]] and `--explain-native`.

## Stage 1 - Syntax foundations

1. [[00 - Getting Started]] - file types, first program, run commands.
2. [[01 - Data Types]] - values, literals, packed arrays and tensors.
3. [[Numbers and Literals]] - integer bases, underscores, float rules.
4. [[02 - Variables]] - declaration, assignment targets, unpacking.
5. [[03 - Control Flow]] - `if`/`orf`/`else`, loops, `skip`/`stop`.
6. [[04 - Functions]] - `func`, `rt`, defaults, `*rest`, lambdas.
7. [[05 - Classes]] - `class`, `me::`, inheritance.
8. [[15 - Special Syntax]] - `::ext`, `>` output, `::`, comments.

## Stage 2 - Working with data

9. [[07 - Operators]] - arithmetic, comparisons, logic, bitwise, precedence.
10. [[Math Functions]] - numeric builtins and activation helpers.
11. [[08 - String Operations]] - Unicode, escapes, formatting.
12. [[F-Strings and Formatting]] - interpolation and format specs.
13. [[09 - Vector Operations]] - indexing, mutation, functional helpers.
14. [[Slices and Unpacking]] - bounds, negative indices, multi-assign.
15. [[10 - Dictionaries]] - insertion order, keys, merge.
16. [[Lambdas and Comprehensions]] - closures and comprehension scope.
17. [[Match]] - `match`/`case`/`else`.

## Stage 3 - Programs and modules

18. [[06 - Module Imports]] - `bc`, `ai`, `path`, `fs`, `process`, `shell`, `tui`, `data`.
19. [[14 - Projects and Modules]] - `.csp`, `#connect`, `#explain`.
20. [[12 - Built-in Functions]] - core `bc::` API.
21. [[File Operations]] - paths, temp files, environment.
22. [[Hashing, Regex and Time]] - digest, regex engine, dates.
23. [[16 - Error Handling]] - `try`/`catch`, assertions, diagnostics.
- Also read [[Using Aliasing]] for directive and builtin aliases, and [[Process and Shell]] for external-command approvals.

## Stage 4 - Data and AI

24. [[11 - Packed Arrays]] - `f64_array`, `i64_array`, checkpoints.
25. [[Datasets - JSON and CSV]] - JSON/JSONL/CSV/table shape.
26. [[Datasets - Parquet and Binary]] - Parquet, `.bin`, streaming.
27. [[Data Analysis]] - tables, statistics, and charts through the data module.
28. [[13 - AI Operations - Basics]] - dense, matmul, backward, MLP.
- Also read [[Tensor Operations]] for shaped tensors, autograd and nested-vector helpers.
29. [[AI - Compiled Models]] - trainer API, optimizers, checkpoints.
30. [[AI - Neural Layers]] - conv/attention/normalization/sequential.
31. [[AI - Language Models]] - token training and inference.
32. [[AI - Classical ML]] - fit/predict/evaluate models.
33. [[AI - Interop and Media]] - safetensors, images, audio, video.
34. [[AI - GPU Training]] - CUDA paths and limits.

## Stage 5 - Performance and hardening

35. [[Native JIT]] - eligibility, whitelist, cache, env vars.
36. [[Limits and Caps]] - compiler safety limits.
37. [[Type Coercion and Display]] - conversions and printed values.
38. [[Known Quirks]] - syntax traps and workarounds.
39. [[19 - Deprecated Features]] - old APIs and replacements.
40. [[20 - Common Errors]] - frequent mistakes.

## Hands-on cookbooks

- [[Cookbook - Parquet Training]] - end-to-end train/save/predict.
- [[Cookbook - Recipes]] - one-hot, NaN filling, Adam, shuffled indices.
- [[Complete Example]] - a compact program using functions, classes and control flow.

## Practice and source map

- [[Study Exercises]] - short predict/run/explain drills with verified outputs.
- [[Local Examples Map]] - canonical tests and larger examples from the repository.
- [[Compiler Internals]] - source map and the six build stages.

## Troubleshooting route

When something fails, switch to [[MOC - Troubleshooting]].
