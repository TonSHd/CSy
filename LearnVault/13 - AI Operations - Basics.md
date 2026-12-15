---
title: 13 - AI Operations - Basics
aliases: [AI Operations - Basics, AI Basics, Dense Layers]
tags: [ai, reference, study]
verified: 2026-11-29
---

# 13 - AI Operations: Basics

Flat AI operations work on packed row-major `f64_array` buffers. Higher-level APIs are in [[AI - Compiled Models]] and [[AI - Neural Layers]].

## Dense layer

```csy
#inc ai as ai;

# X: [batch * input_width]
# W: [input_width * output_width]
# b: [output_width]
Y = ai::dense(X, W, b, batch, input_width, output_width, "relu");
```

Activations: `"linear"`, `"relu"`, `"sigmoid"`, `"tanh"`.

## Matrix multiplication

```csy
Z = ai::matmul(a, b, rows, inner, cols);
```

Inputs are packed `f64_array`s. Kernels select AVX-512, AVX2/FMA or a portable fallback and can be tuned with `csyc tune`. See [[17 - Compiler Usage]].

> [!warning] `ai::matmul` needs shape arguments and packed buffers. Nested vectors belong to `bc::matmul`, which is slower; see [[19 - Deprecated Features]].

## Backward pass

```csy
# returns [dW, db, dInput]
gradients = ai::dense_backward(
    X, W, output, error, batch, input_width, output_width, "sigmoid");

ai::sgd_step(W, gradients[0], learning_rate);
ai::sgd_step(b, gradients[1], learning_rate);
```

`error` is the loss gradient with respect to this layer's output. The function applies the activation derivative using `output`.

## Fused two-layer MLP

```csy
loss = ai::mlp_train(X, Y, W1, b1, W2, b2,
                     batch, input_width, hidden_width, output_width,
                     epochs, learning_rate, "sigmoid");

loss = ai::mlp_train(X, Y, W1, b1, W2, b2,
                     batch, input_width, hidden_width, output_width,
                     epochs, learning_rate, "sigmoid", "mean");
```

> [!warning] Without `"mean"`, gradients are **summed** over the batch, so the effective step grows with row count. Pass `"mean"` when changing batch size, or divide the learning rate by `batch`.

Both layers use the same activation and the loss is always MSE. For softmax/cross-entropy or mixed activations, write the manual loop with `ai::dense`, `ai::dense_backward` and [[Math Functions|softmax]].

## Shaped tensors and autograd

```csy
x = ai::tensor(bc::to_f64([[1, 2, 3], [4, 5, 6]]), [2, 3]);
y = ai::tensor_transpose(x);   # [3, 2]
z = ai::tensor_matmul(x, y);   # [2, 2]
flat = ai::tensor_reshape(z, [4]);

x = ai::tensor(bc::to_f64([[1, 2], [3, 4]]), [2, 2], true);
w = ai::tensor(bc::to_f64([[5, 6], [7, 8]]), [2, 2], true);
loss = ai::tensor_sum(ai::tensor_relu(ai::tensor_matmul(x, w)));
grads = ai::tensor_grads(loss, [x, w]);
```

`ai::tensor` wraps an `f64_array` with `data`, `shape`, `dtype`, `device` and `requires_grad`, plus internal autograd keys. Differentiation supports add, multiply, ReLU, sum, reshape, transpose and matmul; requested tensors must be trainable leaves. See [[Tensor Operations]].

## Performance knobs

- Kernels are generated at startup for the current CPU.
- `csyc tune` measures and stores the fastest settings.
- Work is split across threads: `--run-threads` or `CSY_RUN_THREADS`.
- Env: `CSY_AI_ISA`, `CSY_AI_TUNE_FILE`, `CSY_AI_THREAD_MIN_WORK`, `CSY_AI_PROFILE`.
- `CSY_AI_ISA=portable` stays portable; `avx2` selects only AVX2; `avx512` prefers AVX512 but falls back to AVX2 if unavailable.
- Narrow GEMM kernels are used only when `n < 8`, `m*n*k >= 16384`, and layout conditions match (`csa == 1 && k >= 16` for the dot path, or `rsa == 1 && m >= 8` for the axpy path). Other small shapes use `gemm_simple`; larger shapes use the packed kernel.

## Troubleshooting cue

- Loss scales with batch size → use `"mean"`.
- `ai::dense` shape error → check row-major sizes `batch * width`.
- Gradient is `nan` → check for nulls/NaN in input; see [[Cookbook - Recipes]].
- `tensor_grads` rejects a target → it must have `requires_grad = true` and be a leaf; see [[Tensor Operations]].

## Next

Continue with [[AI - Compiled Models]], [[AI - Neural Layers]], or [[Cookbook - Parquet Training]].
