---
title: AI - Compiled Models
aliases: [Compiled Models, ai::compile, Trainer API, AI Operations - Compiled Models]
tags: [ai, training, reference]
verified: 2026-11-29
---

# AI - Compiled Models

A compiled model fixes the batch size and derives a fused forward/backward/optimizer plan. It is the fastest path for repeated training steps.

## Build and train

```csy
#inc basic as bc;
#inc ai as ai;

W1 = bc::f64_array(64 * 128);
b1 = bc::f64_array(128);
W2 = bc::f64_array(128 * 10);
b2 = bc::f64_array(10);
# ... fill weights ...

model = ai::model(512, 64);                    # batch, input_width
ai::dense_layer(model, W1, b1, 128, "relu");   # returns layer index
ai::dense_layer(model, W2, b2, 10, "linear");
ai::residual(model, 0);                        # optional skip from an earlier layer
trainer = ai::compile(model, "softmax_ce", "mean");

for epoch in thru 100:
    loss = ai::step(trainer, X, labels, 0.5);
::ext

scores = ai::forward(trainer, X);              # batch * 10 values
```

- Weight and bias buffers must have their own storage; `ai::step` updates them in place.
- Losses:
  - `"mse"` - targets shaped like the output.
  - `"softmax_ce"` - an `f64_array` of `batch` class indices; the last layer must have at least 2 outputs.
  - `"token_ce"` - requires the model to end with a linear per-token `lm_head` of at least 2 outputs; see [[AI - Language Models]].
- Reduction: `"sum"` or `"mean"`; `"mean"` divides loss and gradients by batch size.
- Batch size is fixed at `ai::model`. Use `ai::batch_indices(..., true)` to drop an incomplete final batch.

## Trainer API

| Call | Result |
|---|---|
| `ai::step(trainer, input, target, lr)` | SGD step; returns loss measured before update |
| `ai::sgd_momentum_step(trainer, input, target, lr, momentum[, wd[, clip]])` | Stateful momentum SGD |
| `ai::adam_step(trainer, input, target, lr[, wd[, clip]])` | AdamW step |
| `ai::train_step(trainer, batch, lr[, wd[, clip]])` | AdamW with batch dict; returns `{loss, step, rows}` |
| `ai::train_momentum_step(trainer, batch, lr, momentum)` | Momentum batch step; returns `{loss, step, rows}` |
| `ai::accumulate_batch(trainer, batch)` | Add one microbatch; returns `{loss, microbatches}` |
| `ai::apply_accumulated(trainer, optimizer, lr, ...)` | Average and apply with `"adamw"` or `"sgd_momentum"`; returns `{loss, step, microbatches}` |
| `ai::loss(trainer, input, target)` | Loss only |
| `ai::loss_train(trainer, input, target)` | Training-mode loss without changing state |
| `ai::forward(trainer, input)` | New `f64_array` of outputs |
| `ai::grads(trainer, input, target)` | Gradients in parameter order |
| `ai::evaluate_batch(trainer, batch)` | `{loss, predictions, rows, metrics}` in evaluation mode |
| `ai::precision(trainer, format[, options])` | Switch CPU trainer to `"bf16"`, `"fp16"` or `"f64"`; returns the format string |
| `ai::precision_info(trainer)` | `format`, `loss_scale`, `dynamic`, `overflow_retries`, `skipped_steps` |
| `ai::round_to(array, format)` | Copy rounded to nearest bf16/fp16 |
| `ai::plan(trainer)` | `[nodes, steps, buffers, arena_bytes, bytes_without_reuse]` |
| `ai::checkpoint(trainer)` | Parameters plus active optimizer state as `f64_array` |
| `ai::restore(trainer, state)` | Validate and restore; model signature must match |
| `ai::trainer_info(trainer)` | `{backend, device, device_bytes, step}` |
| `ai::estimate_device(model, loss)` | Memory estimate before allocating |
| `ai::release(handle)` | Free a model or trainer handle |

`ai::evaluate_batch` metrics depend on the loss: `"softmax_ce"` yields `correct` and `accuracy`, `"token_ce"` yields token metrics, and `"mse"` yields `mse` and `mae`.

### Early stopping

```csy
stopper = ai::early_stopping_new(5, 0.0001, "min");
decision = ai::early_stopping_update(stopper, evaluation["loss"]);
if decision["improved"]:
    best = ai::checkpoint(trainer);
::ext
if decision["stop"]:
    stop;
::ext
```

`early_stopping_new(patience, min_delta[, mode])` keeps state in a dict; `mode` is `"min"` by default and may be `"max"`. `early_stopping_update(state, metric)` returns `{improved, stop, best, bad_epochs}` and mutates the same state. `min_delta` must be finite and non-negative; the metric must be finite. A canonical loop is in `examples/ml/train_small_classifier.csy`; see [[Local Examples Map]].

`ai::adam_step` uses β₁ = 0.9, β₂ = 0.999, ε = 1e-8. Weight decay defaults to zero and affects all arrays, including biases. `max_grad_norm` clips the global gradient norm before updating moments. Pass a different learning rate each call for a schedule.

> [!warning] While accumulated gradients are pending, call `ai::apply_accumulated` before using a direct step API. A trainer cannot switch between AdamW and momentum.

## Mixed precision (CPU)

- `"bf16"` defaults to loss scale 1 with dynamic scaling off. Passing `loss_scale > 0` or `dynamic > 0` explicitly enables scaling; with dynamic scaling, overflow halves the scale and retries, and a non-finite gradient at scale 1 skips and counts the step.
- `"fp16"` defaults to scale 65536, dynamic. Overflow halves the scale and repeats the pass; after 2000 clean steps it doubles, up to 16777216. If scale reaches 1 and gradients are still not finite, the step is skipped and counted.
- Matrix products still accumulate in double precision; updates apply to full-precision weights.
- Scale is **not** saved in `ai::checkpoint`.
- CUDA trainers compute in single precision and reject `ai::precision`; language-model trainers are not covered. See [[AI - GPU Training]].

## Checkpoints

```csy
state = ai::checkpoint(trainer);
bc::save_f64("classifier.csytrain", state);

# Later: rebuild and compile the same model first.
state = bc::load_f64("classifier.csytrain");
ai::restore(trainer, state);
```

Version 1 holds AdamW state; version 2 adds momentum; version 3 also stores pending microbatch gradients. The compiled batch size is part of the signature.

## Recomputation

`ai::recompute(model, first, last)` marks an inclusive layer range as a recompute segment. Activations are recomputed in backward instead of stored. Results, dropout masks and batch-norm statistics are identical; memory drops only when the model has several segments. CPU trainers only; see [[AI - Neural Layers]].

## Related

- [[13 - AI Operations - Basics]]
- [[AI - Neural Layers]]
- [[AI - GPU Training]]
- [[11 - Packed Arrays]]
