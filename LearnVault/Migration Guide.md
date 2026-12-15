---
title: Migration Guide
aliases: [Packed vs Nested, Migrating to ai::]
tags: [reference, migration]
verified: 2026-11-29
---

# Migration Guide

## Upgrading to 3.0

1. Build the compiler from source. Compare `csyc --version` with the checkout’s
   `VERSION` before rebuilding your projects.
2. Rebuild saved `.cso` files with `csyc build`. New objects carry a checksum
   that detects accidental damage. The current compiler also reads older
   unsealed objects. If the target runtime predates sealing, build with
   `--legacy-object --no-native` and verify the program with that target runtime.
3. Review code that modifies the result of `bc::copy(i64_array)`. The result has
   an independent buffer. Use ordinary assignment if you intend to share it.
4. When loading CSV with a positive `max_rows`, inference uses rows within
   that limit. Specify column types when later loads must keep a fixed schema.
   See [[Datasets - JSON and CSV]].

Objects and standalone executables may contain native code. Run artifacts from
sources you trust. See [[17 - Compiler Usage]] for builds and diagnostics.

## Packed arrays vs nested vectors

Use **packed `f64_array`/`i64_array`** for:

- performance-critical AI/ML work;
- neural network weights and gradients;
- large matrix operations;
- GPU computation.

Use **nested vectors** for:

- small, non-critical operations;
- readability and quick prototypes;
- heterogeneous data.

## Replace deprecated matmul

```csy
#inc basic as bc;
#inc ai as ai;

A = bc::f64_array(4);   # 2x2 row-major
A[0] = 1.0; A[1] = 2.0; A[2] = 3.0; A[3] = 4.0;
B = bc::f64_array(4);
B[0] = 5.0; B[1] = 6.0; B[2] = 7.0; B[3] = 8.0;

result = ai::matmul(A, B, 2, 2, 2);
```

`bc::matmul` on nested vectors still works but is slower. `nv::matmul` is deprecated along with the `nvidia` module; use `ai::matmul` or the compiled model API.

## Replace old GPU training

```csy
loss = ai::mlp_train_gpu(X, Y, W1, b1, W2, b2,
                         batch, input_width, hidden_width, output_width,
                         epochs, learning_rate, "sigmoid");
```

For new code prefer `ai::compile(model, loss, reduction[, "cuda"])` and the trainer API in [[AI - Compiled Models]].

## Compatibility

All deprecated forms remain supported in this version; warnings are informational. Migrate incrementally and test behavior after each step. See [[19 - Deprecated Features]] for the full list.

## Related

- [[11 - Packed Arrays]]
- [[13 - AI Operations - Basics]]
- [[AI - GPU Training]]
