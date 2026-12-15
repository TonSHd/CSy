---
title: Cookbook - Recipes
aliases: [Recipes, ML Helper Functions]
tags: [cookbook, ai, datasets]
verified: 2026-11-29
---

# Cookbook - Recipes

Small functions for things that are not builtins. Loops over arrays and numbers run natively when inside a function; see [[Native JIT]].

## Shuffled indices

```csy
order = bc::shuffle(bc::range(rows));
```

`bc::seed(n)` makes the order repeatable.

## One-hot labels

```csy
func one_hot(labels, rows, classes):
    Y = bc::f64_array(rows * classes);
    for i in thru rows:
        Y[i * classes + labels[i]] = 1.0;
    ::ext
    rt Y;
::ext
```

## Count and fill missing values

Nulls from Parquet/CSV become `NaN` in `f64_array`. A single NaN reaching `ai::dense` or `bc::mean` makes every result NaN.

```csy
func count_nan(X, n):
    c = 0;
    for i in thru n:
        if isnan(X[i]):
            c += 1;
        ::ext
    ::ext
    rt c;
::ext

func fill_nan_mean(X, rows, width):
    for j in thru width:
        s = 0.0; n = 0;
        for i in thru rows:
            if isnan(X[i * width + j]):
                skip;
            ::ext
            s += X[i * width + j];
            n += 1;
        ::ext
        m = 0.0;
        if n > 0:
            m = s / n;
        ::ext
        for i in thru rows:
            if isnan(X[i * width + j]):
                X[i * width + j] = m;
            ::ext
        ::ext
    ::ext
    rt 0;
::ext
```

## Adam optimizer

```csy
func adam(W, g, m, v, lr, step, n):
    beta1 = 0.9; beta2 = 0.999;
    c1 = 1.0 - pow(beta1, step);
    c2 = 1.0 - pow(beta2, step);
    for k in thru n:
        m[k] = beta1 * m[k] + (1.0 - beta1) * g[k];
        v[k] = beta2 * v[k] + (1.0 - beta2) * g[k] * g[k];
        W[k] -= lr * (m[k] / c1) / (sqrt(v[k] / c2) + 0.00000001);
    ::ext
    rt 0;
::ext
```

Call once per parameter tensor after `ai::dense_backward`, e.g. `adam(W1, g1[0], mW1, vW1, 0.01, step, bc::len(W1));`.

> [!tip] Pass `n` in. Calling `bc::len(W)` inside the function keeps it interpreted; see [[Native JIT]]. For compiled models prefer the built-in `ai::adam_step` in [[AI - Compiled Models]].

## Other helpers

- `bc::std(v)` / `bc::var(v)` work on one vector or `f64_array`.
- Per-column mean and standard deviation of a flat matrix: `fit_scaler` in [[Cookbook - Parquet Training]].
- Standardization helpers: `ai::standardizer_new`, `standardizer_update`, `standardizer_finalize`, `standardizer_apply` in [[Datasets - Parquet and Binary]].

## Related

- [[Cookbook - Parquet Training]]
- [[13 - AI Operations - Basics]]
- [[Math Functions]]
