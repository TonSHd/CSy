---
title: AI - GPU Training
aliases: [CUDA Training, GPU]
tags: [ai, gpu, reference]
verified: 2026-11-29
---

# AI - GPU Training

GPU execution requires CUDA hardware and drivers. The release check uses an
emulated CUDA device for graph, layer, language-model and multimodal parity.
Use a machine with a working NVIDIA driver to test physical CUDA.

## Quick paths

```csy
#inc ai as ai;

# Same signature as mlp_train, summed gradients, no reduction argument.
loss = ai::mlp_train_gpu(X, Y, W1, b1, W2, b2,
                         batch, input_width, hidden_width, output_width,
                         epochs, learning_rate, "sigmoid");
```

For the persistent compiled path, pass `"cuda"` as the fourth argument:

```csy
model = ai::model(batch_size, input_width);
ai::dense_layer(model, W1, b1, hidden_width, "relu");
ai::dense_layer(model, W2, b2, output_width, "relu");
trainer = ai::compile(model, "mse", "mean", "cuda");

update = ai::train_step(trainer, training_batch, 0.001, 0.0001);
evaluation = ai::evaluate_batch(trainer, validation_batch);
state = ai::checkpoint(trainer);
ai::restore(trainer, state);
ai::release(trainer);
```

## Persistent CUDA MLP runtime

For a small two-layer MLP whose state stays on the device across updates, use the persistent handle API:

```csy
t = ai::gpu_mlp_new(batch, input_width, hidden_width, output_width,
                    W1, b1, W2, b2, "linear");
info = ai::gpu_mlp_info(t);                       # backend/device information
loss = ai::gpu_mlp_train_step(t, batch, lr);
result = ai::gpu_mlp_evaluate(t, batch);          # {"loss", "predictions"}
ai::gpu_mlp_close(t);
```

This is an environment-dependent path: unlike `ai::compile(..., "cuda")`, it keeps dense graph state in a persistent CUDA context between steps. The complete example is `examples/ml/train_persistent_gpu_mlp.csy`; GPU behavior here is source-derived, not hardware-tested in this checkout. See [[Local Examples Map]] and [[Compiler Internals]].

## What is supported

- Losses: `"mse"`, `"softmax_ce"` and `"token_ce"`. CUDA requires **mean** reduction; `"softmax_ce"` requires linear output logits, and `"token_ce"` requires a terminal linear `lm_head` with at least 2 outputs. See [[AI - Compiled Models]].
- Layer kinds: embedding, RMS norm, token linear, causal attention, SwiGLU, activation, layer norm, positional encoding, Conv2d, max/average pool, sequence pool, attention, Conv3d, fusion, permute, learned positional embedding and cross-attention.
- Optimizers: AdamW and momentum SGD. Gradient accumulation via `ai::accumulate_batch` / `ai::apply_accumulated` works on CUDA; clipping is accepted by `train_step`, `train_momentum_step` and `apply_accumulated`.
- Weights, AdamW moments and work buffers stay on device; only each minibatch is uploaded.
- Shared `ai::checkpoint` / `ai::restore`, with `ai::trainer_info` reporting device bytes and step.
- Language-model graphs: embedding, centered `rms_norm`, `causal_attention`, `swiglu`, residuals, bias-free `lm_head`, `"token_ce"` loss, AdamW, accumulation, clipping and `ai::lm_save`/`ai::lm_load`.
- Fusion models train on CUDA, but `ai::forward` is unavailable: read `ai::evaluate_batch(trainer, batch)["predictions"]`.
- CUDA trainers compute in single precision and reject `ai::precision`.

> [!warning] CUDA compilation rejects recompute segments (activation checkpointing), `batch_norm`, `dropout`, and kernel kinds outside the supported list. Use `layer_norm` or train on CPU for rejected layers. Recompute segments remain CPU-only.

## Legacy `nv::` queries

```csy
#inc nvidia as nv;   # deprecated; use #inc ai as ai for GPU work

nv::available();           # true/false
nv::device_count();        # 0 when CUDA is not loaded
nv::name();                # "none" when none
nv::info(); nv::driver_version(); nv::compute_capability();
nv::memory_total(); nv::memory_free(); nv::memory_used();
nv::temperature(); nv::utilization(); nv::power();
```

`nv_name`, `nv_info`, `nv_compute_capability`, memory, temperature, utilization and power queries accept an optional device index (default 0). `nv_available`, `nv_device_count` and `nv_driver_version` ignore arguments. CUDA is optional: queries return fallback values when CUDA/NVML is absent, and `nv::matmul` falls back to the CPU `matmul` builtin. Auto-setup is opt-in with `CSY_AUTO_CUDA_SETUP=1` (there is no `CSY_NO_AUTO_CUDA` switch in this source). It downloads the CUDA runtime and cuBLAS wheels from PyPI (roughly 800 MiB) into `third_party/cuda` and then loads those native libraries, so enable it only on a machine and network you trust. The `nv::` queries describe the CUDA runtime library that `nv::` itself loaded; `ai::` GPU training uses its own bundled library and can run on the GPU while `nv::available()` is false. The module is deprecated for compute; see [[19 - Deprecated Features]].

## Diagnostics

`ai::trainer_info(trainer)` returns `{backend, device, device_bytes, step}`. A CUDA trainer holds 16 bytes per parameter; the 4-byte accumulation buffer is allocated on first `ai::accumulate_batch`.

`ai::estimate_device(model, loss)` returns `{device_bytes, parameter_bytes, accumulation_bytes, free_bytes, total_bytes, fits}` before allocation. `ai::compile(..., "cuda")` refuses with those numbers when the plan does not fit. `free_bytes` and `total_bytes` are `-1` when the device cannot report them.

## Related

- [[AI - Compiled Models]]
- [[AI - Neural Layers]]
- [[AI - Language Models]]
- [[19 - Deprecated Features]]
