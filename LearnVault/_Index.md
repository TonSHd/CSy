---
title: CSy Language - Index
aliases: [Index, Vault Index]
tags: [index, meta]
verified: 2026-12-06
---

# CSy Language - Index

Small linked notes for learning CSy and finding its behavior. The compiler source in `src/` is the implementation reference.

## Entry points

- [[MOC - Study Path]] - learn in order.
- [[MOC - Troubleshooting]] - fix a problem now.
- [[Quick Reference]] - one-page cheat sheet.
- [[Study Exercises]] - short practice drills with verified outputs.
- [[Local Examples Map]] - canonical tests and larger examples from the repository.

## Core language

- [[00 - Getting Started]] - overview, first program, file extensions.
- [[01 - Data Types]] - primitives, composites, tensors.
- [[Numbers and Literals]] - bases, underscores, floats.
- [[02 - Variables]] - assignment, unpacking, scope.
- [[03 - Control Flow]] - `if`/`orf`/`else`, loops, `skip`/`stop`.
- [[04 - Functions]] - definitions, defaults, `*rest`, lambdas.
- [[05 - Classes]] - methods, `me::`, inheritance.
- [[06 - Module Imports]] - built-in modules, `using` aliases.
- [[Using Aliasing]] - compile-time directive and builtin aliases.
- [[07 - Operators]] - arithmetic, logic, bitwise, precedence.
- [[08 - String Operations]] - Unicode, escapes, string builtins.
- [[F-Strings and Formatting]] - interpolation, `bc::format` specs.
- [[09 - Vector Operations]] - indexing, mutation, functional ops.
- [[Slices and Unpacking]] - slice bounds, multi-assignment.
- [[10 - Dictionaries]] - order, keys, merge.
- [[Lambdas and Comprehensions]] - closures, comprehensions.
- [[Match]] - `match`/`case`.
- [[15 - Special Syntax]] - `::ext`, `>`, `::`, comments.
- [[18 - Reserved Keywords]] - reserved and context-sensitive words.
- [[Type Coercion and Display]] - conversions, printed values.

## Builtins and modules

- [[12 - Built-in Functions]] - core `bc::` functions.
- [[Math Functions]] - numeric math and activations.
- [[File Operations]] - file and directory helpers.
- [[Hashing, Regex and Time]] - hashing, encoding, regex, dates.
- [[Functional Operations]] - `map`, `filter`, `reduce`.
- [[TUI Module]] - terminal control.
- [[Process and Shell]] - external commands, approvals, privilege prompts.
- [[19 - Deprecated Features]] - old APIs and replacements.
- [[Migration Guide]] - moving from older packed-array and API forms.

## Data and files

- [[11 - Packed Arrays]] - `f64_array`, `i64_array`, checkpoints.
- [[Datasets - JSON and CSV]] - JSON/JSONL/CSV, table shape.
- [[Datasets - Parquet and Binary]] - Parquet, `.bin`, streaming.
- [[Data Analysis]] - `df::` tables, stats, charts.
- [[Cookbook - Parquet Training]] - train/save/predict example.
- [[Cookbook - Recipes]] - small helper functions.

## AI and ML

- [[13 - AI Operations - Basics]] - dense, matmul, MLP.
- [[Tensor Operations]] - shaped tensors, autograd and nested-vector helpers.
- [[AI - Compiled Models]] - trainer, optimizers, checkpoints.
- [[AI - Neural Layers]] - layers, sequential, initialization.
- [[AI - Language Models]] - training/inference LMs.
- [[AI - Classical ML]] - classical estimators.
- [[AI - Interop and Media]] - safetensors, images, audio, video.
- [[AI - GPU Training]] - CUDA support and limits.

## Tooling and diagnostics

- [[14 - Projects and Modules]] - `.csp`, `#connect`, `#explain`.
- [[17 - Compiler Usage]] - commands, flags, environment.
- [[Compiler Internals]] - build stages, source map, repo build.
- [[Reading Diagnostics]] - error layout, build logs.
- [[Native JIT]] - eligibility and performance.
- [[Limits and Caps]] - compiler limits.
- [[Known Quirks]] - syntax traps.
- [[16 - Error Handling]] - `try`/`catch`, assertions.
- [[20 - Common Errors]] - frequent mistakes.
- [[Complete Example]] - compact full program.

## Meta

- [[README]] - how to use this vault.
