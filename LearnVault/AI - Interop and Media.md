---
title: AI - Interop and Media
aliases: [safetensors, Media Loaders, Fusion]
tags: [ai, interop, media, reference]
verified: 2026-11-29
---

# AI - Interop and Media

Media loaders and `fusion_pack` run on the CPU. Fusion models can also be compiled, trained and evaluated on CUDA; see [[AI - GPU Training]].

## Model artifacts (safetensors)

```csy
ai::model_save(trainer, "net.safetensors", {
    "meta": {"classes": ["cat", "dog"], "image": {"size": [32, 32]}}
});
loaded = ai::model_load("net.safetensors");
again = ai::compile(loaded["model"], "softmax_ce", "mean");
ai::model_import(model, "pytorch_weights.safetensors", {
    "layout": "torch",
    "names": {"layers.0.dense.weight": "fc1.weight"}
});
```

| Function | Result |
|---|---|
| `ai::model_save(model_or_trainer, path[, options])` | `{path, version, tensors, bytes, dtype, layout}`; options `dtype` (`f64`\|`f32`), `layout` (`csy`\|`torch`), `meta` |
| `ai::model_load(path[, {"batch": n}])` | Rebuilds model and returns model, params, meta, version, layers, widths, shape, dtype, has_state |
| `ai::model_import(model_or_trainer, path[, options])` | Copies weights from any safetensors file; options `names`, `prefix`, `layout`, `strict` |
| `ai::model_tensors(model_or_trainer[, layout])` | `[{name, shape, elements}]` |
| `ai::safetensors_info(path)` | Tensors with dtype/shape/bytes, metadata, total bytes |

Tensor names look like `layers.0.dense.weight`. Files with a newer format, damaged architecture, missing tensor, wrong shape or non-finite values are refused whole. `model_import` checks every tensor before copying any.

## Images

PNG, baseline JPEG, GIF (first frame), BMP and PNM decode without external libraries. Progressive JPEG is refused.

```csy
ai::image_info("cat.png");                       # format, width, height, channels, frames
img = ai::image_load("cat.png", {"size": [224, 224], "channels": 3});
# img = {data, shape: [channels, height, width], format}; raw pixels in [0, 1]
```

Options: `size: [height, width]`, `resize` (`area` default, `bilinear`, `nearest`), `channels` (1 or 3), `mean`, `std`, `layout` (`chw` default or `hwc`). Raw pixels are scaled to `[0, 1]`; `mean`/`std` then standardize them, so returned values can fall outside `[0, 1]`.

## Audio

WAV with 8/16/24/32-bit PCM or 32/64-bit float samples.

```csy
ai::audio_info("clip.wav");          # format, rate, channels, frames, seconds
a = ai::audio_load("clip.wav", {"rate": 16000, "mono": true});
f = ai::audio_features(a, {"mels": 40});  # log-mel {data, shape:[1,mels,frames], rate, frames}
```

`audio_features` options: `rate` (16000), `n_fft` (400), `hop` (160), `mels` (40), `f_min`, `f_max`, `eps`, `center`, `frames`, `normalize`.

## Video

`.y4m` and animated GIF, or a list of frame image paths. MP4/WebM are **not** decoded; convert with `ffmpeg -i in.mp4 out.y4m`.

```csy
ai::video_info("clip.y4m");          # format, frames, width, height, channels, fps
v = ai::video_load("clip.y4m", {"frames": 16, "size": [112, 112]});
# {data, shape: [channels, frames, height, width], fps, source_frames}
```

## Encoders and fusion

`ai::image_encoder`, `ai::audio_encoder`, `ai::video_encoder` and `ai::text_encoder` return layer lists for `ai::sequential` or a fusion branch. `video_encoder` accepts `shape`, `features`, `widths`, `act` and `batch_norm` (default `false`; when true, conv3d uses linear activation and is followed by batch norm plus the chosen activation). `text_encoder` accepts `vocab`, `dim`, `heads`, `layers`, `hidden`, `features` and `act`.

```csy
branches = [
    {"name": "text", "width": 6, "layers": ai::text_encoder({"vocab": 10, "dim": 8, "features": 8})},
    {"name": "image", "shape": [3, 8, 8], "layers": ai::image_encoder({"shape": [3, 8, 8], "features": 8})}
];
model = ai::model(8, 6 + 192 + 3);
ai::sequential(model, [
    {"layer": "fusion", "branches": branches},
    {"layer": "dense", "units": 12, "act": "relu"},
    {"layer": "dense", "units": 3}
], 31);
rows = ai::fusion_pack(model, {"text": ids, "image": pixels});
```

`fusion` must be the first layer. Each branch has a unique name and its own shape/width and layers. Model input is all branch inputs followed by one 0/1 mask column per branch. Masked features are zero and get no gradient. `ai::fusion_pack(model_or_trainer, inputs[, masks])` builds rows; masks may be booleans or per-row 0/1 arrays.

> [!warning] Embedding ids in a branch are checked even when its mask is 0, so pad absent text with id 0. CUDA fusion trainers do not support `ai::forward`; use `ai::evaluate_batch(trainer, batch)["predictions"]`.

## Related

- [[AI - Neural Layers]]
- [[AI - Language Models]]
- [[AI - GPU Training]]
- [[Datasets - Parquet and Binary]]
