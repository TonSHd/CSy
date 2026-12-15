---
title: Local Examples Map
aliases: [Examples Map, Test Corpus]
tags: [study, reference, tooling]
source: tests/cases/, tests/process/, examples/ml/
verified: 2026-11-29
---

# Local Examples Map

The repository already contains small, compiler-verified programs. Use them when a vault example is too short or when you want to see how a feature is used in a full program. Source and tests in this checkout outrank the prose reference; see [[Compiler Internals]].

```bash
make                                  # build ./csyc from this checkout
./csyc tests/cases/classes.csy        # run a positive case
./csyc tests/cases/lang_errors.csy    # intentional compile errors
bash tests/source_workflow/run.sh     # init, build, run and rebuild a project
bash tests/process/run.sh             # process approval tests
bash tests/object_integrity/run.sh    # compiled object integrity tests
```

> [!warning] Some tests are intentionally invalid. Read the matching `.expected` file before concluding that the compiler is broken.

## Language foundation

| File | What it demonstrates | Vault note |
|---|---|---|
| `tests/cases/lang_comments.csy` | Line and block comment forms | [[15 - Special Syntax]] |
| `tests/cases/lang_operators_literals.csy` | Literals, operators, precedence | [[Numbers and Literals]], [[07 - Operators]] |
| `tests/cases/lang_params.csy` | Parameters, defaults, `*rest`, keywords | [[04 - Functions]] |
| `tests/cases/classes.csy` | Class fields, methods, inheritance | [[05 - Classes]] |
| `tests/cases/loops.csy`, `int_loops.csy` | `for`/`while`, `thru`, `skip`/`stop` | [[03 - Control Flow]] |
| `tests/cases/dict_order.csy` | Dict insertion order and keys | [[10 - Dictionaries]] |
| `tests/cases/lang_lambda_comprehension_match.csy` | Lambdas, closures, comprehensions, `match` | [[Lambdas and Comprehensions]], [[Match]] |
| `tests/cases/function_values.csy` | Passing function values | [[Functional Operations]] |
| `tests/cases/strings_dicts.csy`, `utf8_strings.csy` | Strings, dicts, Unicode | [[08 - String Operations]] |
| `tests/cases/compound_ops.csy` | `+=`, `-=`, `*=`, `/=`, `%=` on scalars, arrays and dicts | [[07 - Operators]] |
| `tests/cases/errors.csy`, `lang_errors.csy` | Negative cases and diagnostic text | [[Reading Diagnostics]], [[16 - Error Handling]] |

## Builtins, files and data

| File | What it demonstrates | Vault note |
|---|---|---|
| `tests/cases/strict_numeric_builtins.csy` | Numeric type checks and overloads | [[12 - Built-in Functions]], [[Math Functions]] |
| `tests/cases/rounding.csy`, `float_display.csy` | Rounding modes and printed floats | [[Math Functions]], [[Type Coercion and Display]] |
| `tests/cases/array_len.csy`, `i64_array.csy` | Collection and packed-array length/copy behavior | [[11 - Packed Arrays]] |
| `tests/cases/std_strings.csy`, `std_collections.csy` | Extended string/collection helpers | [[Functional Operations]], [[08 - String Operations]] |
| `tests/cases/std_files.csy` | File and directory helpers | [[File Operations]] |
| `tests/cases/lang_regex.csy` | Regex matching and replacement | [[Hashing, Regex and Time]] |
| `tests/cases/data_tables.csy`, `data_stats.csy`, `data_charts.csy` | `df::` tables, stats and charts | [[Data Analysis]] |
| `tests/process/options.csy`, `shell.csy`, `argv.csy` | `process::run`, shell use, arguments | [[Process and Shell]] |
| `tests/process/denied.csy`, `elevated.csy`, `interactive.csy` | Approval and privilege behavior | [[Process and Shell]], [[Reading Diagnostics]] |

## AI and ML

| File | What it demonstrates | Vault note |
|---|---|---|
| `tests/cases/ai_tensor.csy` | Tensor creation and shapes | [[Tensor Operations]] |
| `tests/cases/ai_autodiff.csy`, `ai_gradcheck.csy` | Gradients and gradient checks | [[13 - AI Operations - Basics]] |
| `tests/cases/ai_matmul.csy`, `ai_precision.csy` | Matmul and precision paths | [[13 - AI Operations - Basics]], [[AI - Compiled Models]] |
| `tests/cases/ai_layers_model.csy`, `ai_layers_train.csy` | `ai::sequential`, layer info, compiled training | [[AI - Neural Layers]], [[AI - Compiled Models]] |
| `tests/cases/ai_graph_equiv.csy`, `ai_graph_fused.csy` | Graph equivalence and fusion | [[AI - Compiled Models]], [[AI - GPU Training]] |
| `tests/cases/ai_ml_linear.csy`, `ai_ml_trees.csy` | Classical fit/predict/evaluate | [[AI - Classical ML]] |
| `tests/cases/ai_lm_data.csy`, `ai_lm_export.csy` | Language-model data and export | [[AI - Language Models]] |
| `tests/cases/ai_model_artifact.csy` | Safetensors save/load/import | [[AI - Interop and Media]] |
| `examples/ml/train_small_classifier.csy` | `ai::early_stopping_new` / `ai::early_stopping_update` in a validation loop | [[AI - Compiled Models]] |
| `examples/ml/train_persistent_gpu_mlp.csy` | Persistent `ai::gpu_mlp_*` handle, evaluate, train and close | [[AI - GPU Training]] |
| `tests/cases/ai_media_decode.csy` | Image/audio/video decoding | [[AI - Interop and Media]] |
| `tests/cases/native_i64_array.csy`, `native_vector_specialize.csy` | Native JIT eligibility and specialization | [[Native JIT]] |
| `tests/native_aot/run.sh` | Experimental AOT path | [[17 - Compiler Usage]] |
| `tests/cuda_emu/build.sh` | CUDA emulation setup | [[AI - GPU Training]] |

## Larger examples

| File | What it demonstrates | Vault note |
|---|---|---|
| `examples/ml/train_small_classifier.csy` | CSV streaming, compiled trainer, early stopping, checkpoint restore | [[Cookbook - Parquet Training]], [[AI - Compiled Models]] |
| `examples/ml/stream_csv_batches.csy` | Batched CSV reads, split indices, standardization | [[Datasets - JSON and CSV]], [[AI - Classical ML]] |
| `examples/ml/train_language_model.csy` | End-to-end token training | [[AI - Language Models]] |
| `examples/ml/train_multimodal_fusion.csy` | Fusion model training | [[AI - Interop and Media]] |
| `examples/ml/train_image_classifier.csy` | Image pipeline with neural layers | [[AI - Neural Layers]], [[AI - Interop and Media]] |
| `examples/ml/classical_models.csy` | Several classical estimators in one file | [[AI - Classical ML]] |

## Suggested use

1. Read the matching vault note first.
2. Run the test with the freshly built compiler.
3. Compare output with the `.expected` file when present.
4. Change one line and predict the new result.
5. If the test and note disagree, trust the local compiler and record the correction in the note.

For short guided practice, start with [[Study Exercises]]. To understand which compiler stage produced a failure, see [[Compiler Internals]].

## Next

Return to [[MOC - Study Path]] or [[MOC - Troubleshooting]].
