---
title: AI - Neural Layers
aliases: [Neural Layers, ai::sequential, AI Operations - Neural Layers]
tags: [ai, neural-networks, reference]
verified: 2026-11-29
---

# AI - Neural Layers

Layers are appended to an `ai::model` and trained with the same compiled-trainer API as dense layers.

## Shape model

Every layer sees a flat `[batch, width]` matrix, but the model also tracks a logical shape:

```csy
model = ai::model(32, 784);
ai::input_shape(model, [1, 28, 28]);          # [channels, height, width]
ai::conv2d(model, weights, bias, 8, 3, 1, 1, "relu");
ai::max_pool2d(model, 2);
ai::flatten(model);
ai::dense_layer(model, dense_w, dense_b, 10, "linear");
trainer = ai::compile(model, "softmax_ce", "mean");
```

- Image shape: `[channels, height, width]`. Sequence shape: `[tokens, features]`.
- `ai::reshape(model, shape)` reinterprets values with the same element count and adds no computation.
- `ai::transpose(model)` swaps `[rows, columns]`.
- `ai::patchify(model, patch[, patch_w[, patch_t]])` cuts image/audio/video grids into tokens in raster order.
- `ai::dense_layer` always uses the whole flat vector; `ai::linear` applies to the last axis.

## Initializers

All are deterministic from their seed and return a new `f64_array`.

```csy
ai::init_zeros(n); ai::init_ones(n);
ai::init_uniform(n, limit, seed);
ai::init_normal(n, std, seed);
ai::init_weights(scheme, fan_in, fan_out, seed[, count]);
```

Schemes: `xavier_uniform`, `xavier_normal`, `he_uniform`, `he_normal`, `lecun_uniform`, `lecun_normal`. For convolution use `fan_in = in_channels * k * k`, `fan_out = out_channels * k * k`.

## Layer functions

Each call adds one layer and returns the new layer count. Parameter arrays must be `f64_array`s with their own storage.

| Function | Notes |
|---|---|
| `ai::activation(model, name)` | `relu`, `sigmoid`, `tanh`, `gelu`, `silu`, `leaky_relu` (slope 0.01) |
| `ai::linear(model, w, b, out[, act])` | Applied to last axis; shares weights across tokens |
| `ai::layer_norm(model, gamma, beta[, eps[, dim]])` | Groups of `dim`; defaults to feature axis |
| `ai::rms_norm(model, gamma[, eps[, dim[, centered]]])` | No centering unless `centered` is true |
| `ai::batch_norm(model, gamma, beta[, eps[, momentum]])` | Per channel/feature; **not** for sequences |
| `ai::dropout(model, rate, seed)` | `rate` in `[0, 1)`; inverted scaling |
| `ai::embedding(model, table, vocab, dim)` | Must be first layer; ids in `0..vocab-1` |
| `ai::positional_encoding(model[, grid_width])` | Fixed sinusoidal encodings |
| `ai::learned_positions(model, table)` | Trainable position table |
| `ai::conv2d(model, w, b, out_channels, k[, stride[, padding[, act]]])` | Square kernel, zero padding |
| `ai::max_pool2d`, `ai::avg_pool2d` | Stride defaults to kernel size |
| `ai::sequence_pool(model, mode)` | `mean`, `first`, `last` over tokens |
| `ai::causal_attention(model, params, heads, kv_heads, head_dim[, ...])` | Grouped-query causal attention; 6 parameter arrays |
| `ai::attention(model, params, heads[, causal])` | 8 arrays: Wq, Wk, Wv, Wo and their biases |
| `ai::cross_attention(model, params, heads, context)` | Attends to an earlier layer tap |
| `ai::swiglu(model, params, hidden)` | Gate, up, down weights |
| `ai::lm_head(model, w, vocab)` | Bias-free per-token logits |
| `ai::recompute(model, first, last)` | Mark a recompute segment |
| `ai::reshape`, `ai::transpose`, `ai::patchify` | Shape operations |

## Building from a list

```csy
net = ai::sequential(model, [
    {"layer": "conv2d", "out_channels": 8, "kernel": 3, "padding": 1, "act": "relu"},
    {"layer": "max_pool2d", "kernel": 2},
    {"layer": "global_avg_pool"},
    {"layer": "dense", "units": 10}
], 42);
```

Returns `{"params", "layers", "width", "shape"}`. The model changes only if every layer is accepted.

Common layer keys: `dense`/`linear` (`units`, `act`, `init`), `conv2d` (`out_channels`, `kernel`, `stride`, `padding`, `act`, `init`), `conv3d` (`out_channels`, `kernel`, `kernel_t`, `stride`, `stride_t`, `padding`, `padding_t`, `act`, `init`), pooling (`kernel`, `stride`), `layer_norm`/`rms_norm` (`eps`, `dim`, `centered`), `batch_norm` (`eps`, `momentum`), `dropout` (`rate`), `embedding` (`vocab`, `dim`), `positional_encoding` (`grid_width`), `attention` (`heads`, `causal`), `cross_attention` (`heads`, `tap`, `tokens`, `features`, `offset`), `causal_attention` (`heads`, `kv_heads`, `head_dim`, `rope_theta`, `partial_rotary`, `eps`, `causal`, `prefix`), `swiglu` (`hidden`), `lm_head` (`vocab`), `recompute` (`layers`). Conv3d needs a rank-4 `[channels, frames, height, width]` shape.

Blocks: `decoder_block`, `mlp_block`, `transformer_block`, `residual`. Blocks may nest up to 8 levels. Unknown keys are errors. Weights default to He uniform for relu-like activations and Xavier uniform otherwise.

`ai::model_info(model)` reports batch, widths, shape, parameter counts and the layer list.

## Attention parameters and taps

Parameter order matters:

- `ai::causal_attention(model, params, heads, kv_heads, head_dim[, rope_theta[, partial_rotary[, eps[, prefix]]]])` takes six arrays: query (with output gate), key, value, output, query norm and key norm.
- `ai::attention(model, params, heads[, causal])` takes eight arrays in order: Wq, Wk, Wv, Wo, then their biases.
- `ai::cross_attention(model, params, heads, context)` also takes eight arrays in Wq/Wk/Wv/Wo + bias order. Query and output weights are `features * features`; key and value weights are `context_features * features`.

The direct `cross_attention` context is a dict:

```csy
context = {"tap": 2, "shape": [tokens, features], "offset": 0};
ai::cross_attention(model, params, heads, context);
```

`tap` selects an earlier layer's output (`0` is the model input), and `offset` says where the context stream starts inside that output. In `ai::sequential`, use the equivalent keys `{"layer": "cross_attention", "heads": 2, "tap": 2, "tokens": 8, "features": 64, "offset": 0}`. Gradients flow back into the tapped layer. Cross-attention is not available inside a fusion branch; see [[AI - Compiled Models]] and [[AI - GPU Training]].

## Train vs eval mode

- Training: `ai::step`, `ai::grads`, `ai::adam_step`, `ai::train_momentum_step`, `ai::train_step`, `ai::accumulate_batch`.
- Evaluation: `ai::loss`, `ai::forward`, `ai::evaluate_batch`. Dropout does nothing; batch norm uses running statistics.
- `ai::loss_train` gives training-mode loss without changing state.

Dropout masks come from the layer seed and a step counter that advances only on updates/accumulations, so the same seed and data reproduce exactly. Checkpoints save the counter and running statistics.

> [!warning] CUDA compilation rejects `batch_norm`, `dropout` and recompute segments; use `layer_norm` or train on CPU for rejected layers. Recompute segments remain CPU-only. Batch norm also needs at least two values per channel per batch.

## Related

- [[AI - Compiled Models]]
- [[AI - Language Models]]
- [[AI - GPU Training]]
- [[13 - AI Operations - Basics]]
