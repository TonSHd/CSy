---
title: 19 - Deprecated Features
aliases: [Deprecated Features, Deprecated APIs]
tags: [reference, migration]
verified: 2026-11-29
---

# 19 - Deprecated Features

Deprecated forms still work in this version, but new code should use the replacements. Warnings are informational.

## 1. NVIDIA/CUDA module imports

```csy
# Deprecated
#inc nvidia as nv;
#inc cuda as nv;

# Current
#inc ai as ai;
```

`nv::matmul(a, b)` → `ai::matmul(a, b, rows, inner, cols)`. For GPU work prefer `ai::compile(model, loss, reduction, "cuda")`; see [[AI - GPU Training]] and [[AI - GPU Training|GPU legacy queries]].

## 2. `bc::matmul` on nested vectors

```csy
# Slower / compatibility
result = bc::matmul(A, B);

# Preferred: packed row-major buffers
W = bc::f64_array(rows * inner);
X = bc::f64_array(inner * cols);
result = ai::matmul(W, X, rows, inner, cols);
```

See [[13 - AI Operations - Basics]] and [[11 - Packed Arrays]].

## 3. `--deep` flag

```bash
csyc build --deep     # accepted, deprecated debug dump
csyc build --verbose  # build log/progress
```

`--deep` still enables a token/AST/bytecode dump and prints a deprecation warning. `--verbose` only enables the build log/progress; it is **not** a behavior-for-behavior replacement. See [[17 - Compiler Usage]].

## 4. Direct `nv::` MLP training

```csy
loss = ai::mlp_train_gpu(X, Y, W1, b1, W2, b2,
                         batch, input_width, hidden_width, output_width,
                         epochs, learning_rate, "sigmoid");
```

For new projects, prefer the compiled trainer in [[AI - Compiled Models]].

## Migration strategy

1. Write all new code against the current APIs.
2. Migrate old code when you touch it.
3. Test behavior after each step.
4. Treat warnings as migration hints; see [[Reading Diagnostics]].

Full guidance: [[Migration Guide]].

## Troubleshooting cue

- `--deep` deprecation warning → still accepted as a debug dump; use `--verbose` for build progress.
- `nv::` alias missing → import `ai` and use `ai::` functions.
- Slow matmul → switch from nested vectors to packed `f64_array`.

## Next

Continue with [[20 - Common Errors]], then [[MOC - Troubleshooting]].
