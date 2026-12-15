---
title: Tensor Operations
aliases: [ai::tensor, Shaped Tensors]
tags: [ai, tensors, reference]
verified: 2026-11-29
---

# Tensor Operations

The shaped tensor API is an additive wrapper around flat `f64_array` buffers. Flat AI functions keep their existing signatures.

## Create and reshape

```csy
#inc basic as bc;
#inc ai as ai;

x = ai::tensor(bc::to_f64([[1, 2, 3], [4, 5, 6]]), [2, 3]);
y = ai::tensor_transpose(x);          # shape [3, 2]
z = ai::tensor_matmul(x, y);          # shape [2, 2]
flat = ai::tensor_reshape(z, [4]);    # shares data
```

`ai::tensor(data, shape[, requires_grad])` returns a dict with `data`, `shape`, `dtype` (`"f64"`), `device` (`"cpu"`), `requires_grad` (false by default), plus internal/autograd keys `_id`, `_op` and `_parents`. Treat those internal keys as read-only. Dimensions must be positive integers whose product equals the data length. Reshape shares the underlying data; transpose and matmul return new CPU tensors and require rank 2.

## Autograd

```csy
x = ai::tensor(bc::to_f64([[1, 2], [3, 4]]), [2, 2], true);
w = ai::tensor(bc::to_f64([[5, 6], [7, 8]]), [2, 2], true);
loss = ai::tensor_sum(ai::tensor_relu(ai::tensor_matmul(x, w)));
grads = ai::tensor_grads(loss, [x, w]);
```

Supported for differentiation: add, multiply, ReLU, sum, reshape, transpose and matmul. `tensor_add` and `tensor_mul` use standard **right-aligned N-dimensional broadcasting**: shapes are padded with `1` on the left, and each dimension must be equal or one of them must be `1`. Leading dimensions participate, not just trailing ones. `tensor_sum` produces shape `[1]`. CPU `f64` only.

`ai::tensor_grads(loss, targets)` requires:

- the loss tensor itself to have `requires_grad = true`;
- every requested target to have `requires_grad = true` and be a leaf (`_op == "leaf"`);
- every operation on the path to have registered differentiation metadata - unsupported op metadata throws.

> [!warning] Do not mutate input data between the forward calls and `ai::tensor_grads`.

## Nested-vector tensor helpers

These `bc::` helpers work on **nested vectors**, not on shaped `ai::tensor` dicts:

```csy
#inc basic as bc;

A = bc::zeros(2, 3);                       # rows of floats
I = bc::eye(3);                            # identity matrix
W = bc::rand_mat(2, 3, -0.5, 0.5);         # random floats in [lo, hi)
bc::tprint(bc::transpose([[1, 2, 3], [4, 5, 6]]));
cols = bc::sum_cols([[1, 2], [3, 4]]);     # [4.0, 6.0]
row_max = bc::argmax([1, 5, 2]);           # 1
by_row = bc::argmax(flat, cols);           # flat is rows*cols values; one index per row
probs = bc::softmax(scores);               # row-by-row on a 2D nested vector
```

> [!warning] `bc::transpose` and `bc::sum_cols` require a 2D nested vector. An `f64_array` is one-dimensional and is rejected by those two calls. Other helpers here accept vectors or packed arrays as noted in [[11 - Packed Arrays]].

For autograd and shape-checked operations, use the `ai::tensor_*` API above. For `ai::matmul`, use packed `f64_array` buffers; [[13 - AI Operations - Basics]].

## Related

- [[13 - AI Operations - Basics]]
- [[11 - Packed Arrays]]
- [[AI - Compiled Models]]
