---
title: AI - Language Models
aliases: [LLM, Language Models, token_ce]
tags: [ai, nlp, reference]
verified: 2026-11-29
---

# AI - Language Models

Two paths: **inference** with `ai::llm_*` over Hugging Face style folders, and **training** with `ai::language_model` plus the `"token_ce"` loss.

## Inference

```csy
#inc basic as bc;
#inc ai as ai;

m = ai::llm_load("models/Qwen3.5-4B");
prompt = ai::llm_chat_prompt(m, "You are a helpful assistant.", "Name three primes.", false);
reply = ai::llm_generate(m, prompt, 64, {"temperature": 0.0, "stream": true});
bc::out>ai::llm_stats(m)["tokens_per_second"];
```

| Function | Result |
|---|---|
| `ai::llm_load(directory[, options])` | Model handle; folder needs `config.json`, `tokenizer.json`, `.safetensors` files |
| `ai::llm_release(model)` | Free handle |
| `ai::llm_encode(model, text)` | `i64_array` of token ids |
| `ai::llm_decode(model, ids)` | String; invalid bytes become U+FFFD |
| `ai::llm_chat_prompt(model, system, user, thinking)` | Chat-formatted prompt |
| `ai::llm_reset(model)` | Clear context |
| `ai::llm_logits(model, ids)` | `f64_array` of next-token logits |
| `ai::llm_generate(model, prompt, max_new_tokens[, options])` | Generated text from a fresh context |
| `ai::llm_stats(model)` | Prompt/new tokens, timings, tokens/s, weight bytes, vocab size, `device`, `load_ms` |

`options`: `temperature` (0 = greedy, default), `top_k`, `top_p`, `seed`, `stream`. Generation stops at `<|im_end|>` or `<|endoftext|>`. `CSY_LLM_THREADS` sets thread count.

### GPU and quantized files

```csy
m = ai::llm_load("models/Qwen3.5-4B", {"device": "gpu", "bits": 8, "context": 8192});
ai::llm_quantize("models/Qwen3.5-4B", "models/qwen35-4b-q8.csyq", {"bits": 8});
m = ai::llm_load("models/qwen35-4b-q8.csyq");
```

| Option | Meaning |
|---|---|
| `device` | `"cpu"` (default), `"gpu"`, `"emulate"` |
| `bits` | `16` (bf16), `8` (default), `4` |
| `context` | Maximum context tokens. GPU and emulation default to 8192. CPU defaults to the model limit. The engine caps the request at the model limit. |

GPU needs compute capability 8.0+ and an NVIDIA driver, not the CUDA toolkit. A `.csyq` file carries config and tokenizer, loads on GPU by default, cannot be loaded on CPU, and its precision is fixed by the file.

> [!tip] GPU options: `CSY_LLM_BATCH` **requests** a prompt block size of 1–16; the effective size falls back to 1 when dimensions are not suitably aligned. `CSY_LLM_GPU_CHECK=1` compares against CPU and requires the original checkpoint folder; it throws on a `.csyq` file. `CSY_LLM_GPU_CHECK_TOL` sets relative tolerance (default `0.05`).

> [!note] Embedding/logit precision: the head is Q8 for `bits` 4/8 and BF16 for `bits` 16. If the checkpoint has a separate `head` tensor, logits come from it; otherwise they are tied to the embedding. An often-quoted ≈32 KiB/token cache figure depends on layer geometry and is not guaranteed by source. See [[Compiler Internals]].

To ship a single binary:

```bash
csyc build chat.csy --exe --embed-model models/qwen35-4b-q8.csyq -o chat
```

Call `ai::llm_load_embedded(options)` from that program.

## Training

```csy
config = {"vocab": 320, "seq_len": 64, "hidden": 128, "layers": 4, "heads": 8,
          "kv_heads": 2, "intermediate": 256, "partial_rotary": 0.5};
lm = ai::language_model(16, config, 1);
trainer = ai::compile(lm["model"], "token_ce", "mean");
```

Required keys: `vocab`, `seq_len`, `hidden`, `layers`, `heads`. Defaults: `kv_heads = heads`, `head_dim = hidden/heads`, `intermediate = 4*hidden`, `rope_theta = 10000`, `partial_rotary = 1`, `eps = 1e-6`.

Returns `{"model", "params", "parameters", "layers", "width", "shape"}`. The layout is decoder blocks with centered RMS norm, grouped-query causal attention with rotary positions and an output gate, residual, centered RMS norm, SwiGLU, residual, then final norm and bias-free `lm_head`.

### Sequences and batches

| Function | Result |
|---|---|
| `ai::lm_pack(ids, seq_len[, stride[, pad_id]])` | `{"inputs", "targets", "rows", "seq_len", "tokens"}` |
| `ai::lm_concat(documents, separator_id)` | One id array with separators |
| `ai::lm_batch(pack, row_indices)` | Batch for `ai::train_step`; bad indices give all-skipped rows |
| `ai::lm_perplexity(trainer, pack)` | Loss, perplexity, tokens, accuracy, sequences, batches |

Targets use `-1` to skip a position. Attention is causal, so padding at the end changes nothing before it. `ai::evaluate_batch` reports `tokens`, `correct`, `accuracy` and `perplexity` in `metrics`.

### Tokenizer and artifacts

```csy
spec = ai::tokenizer_train(corpus, 320);
tok = ai::tokenizer_load(spec);
ids = ai::tokenizer_encode(tok, corpus);
pack = ai::lm_pack(ids, 64);
ai::train_step(trainer, ai::lm_batch(pack, [step % pack["rows"]]), 0.003);
ai::lm_save(trainer, "tiny-lm", {"tokenizer": spec});
m = ai::llm_load("tiny-lm");
bc::out>ai::llm_generate(m, "the cat", 24);
```

`ai::tokenizer_load` accepts a folder, file or JSON text; use `tokenizer_decode`, `tokenizer_info` and `tokenizer_release`. `ai::lm_save` writes `config.json`, `model.safetensors` and optionally `tokenizer.json`; weights are f32 by default or BF16 with `{"dtype": "bf16"}`. The trainer computes in f64, so exported logits differ according to export precision. `ai::lm_load` fine-tunes into the same geometry. `ai::lm_config(folder)` returns the `language_model` config keys for full-attention folders; linear-attention folders are rejected. Model vocabulary must be at least tokenizer vocab.

> [!tip] A folder from `ai::lm_save` works directly with `ai::llm_load` and `ai::llm_quantize`. Pass `"cuda"` as the fourth argument of `ai::compile` to train on GPU.

## Related

- [[AI - Neural Layers]]
- [[AI - Compiled Models]]
- [[AI - Interop and Media]]
- [[AI - GPU Training]]
