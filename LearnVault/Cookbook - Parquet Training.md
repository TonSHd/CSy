---
title: Cookbook - Parquet Training
aliases: [Parquet Training Cookbook]
tags: [cookbook, ai, datasets]
verified: 2026-11-29
---

# Cookbook - Training from Parquet

End-to-end pattern: load a table, flatten numeric columns into one `f64_array`, split, standardize using training statistics only, train, evaluate, save weights **and** scaler **and** layer sizes.

## Shape of the data

`bc::load_parquet` returns `{names, rows, columns}`. Numeric columns are `f64_array`s, so copy each into a flat row-major matrix:

```csy
func fill_rows(X, col, j, start, count, width):
    for i in thru count:
        X[i * width + j] = col[start + i];
    ::ext
    rt 0;
::ext
```

Putting the copy loop in a function lets the native JIT compile it; see [[Native JIT]].

## Split and standardize

```csy
bc::seed(42);
t = bc::load_parquet("data.parquet");
rows = t["rows"];
width = bc::len(t["names"]) - 1;   # one column is 'label'
ntr = rows * 8 / 10;
nte = rows - ntr;

Xtr = bc::f64_array(ntr * width);
Xte = bc::f64_array(nte * width);
Ytr = bc::f64_array(ntr);
Yte = bc::f64_array(nte);
for j in thru width:
    col = t["columns"][t["names"][j]];
    fill_rows(Xtr, col, j, 0, ntr, width);
    fill_rows(Xte, col, j, ntr, nte, width);
::ext
fill_rows(Ytr, t["columns"]["label"], 0, 0, ntr, 1);
fill_rows(Yte, t["columns"]["label"], 0, ntr, nte, 1);

mu = bc::f64_array(width);
sd = bc::f64_array(width);
fit_scaler(Xtr, ntr, width, mu, sd);   # mean/std from train rows only
apply_scaler(Xtr, ntr, width, mu, sd);
apply_scaler(Xte, nte, width, mu, sd);
```

`fit_scaler` loops over columns, accumulates sums and squared deviations, and replaces a zero standard deviation with `1.0`. See [[Cookbook - Recipes]] for the NaN-safe variant.

## Train

```csy
hidden = 16;
W1 = bc::to_f64(bc::rand_mat(width, hidden, -0.3, 0.3));
b1 = bc::f64_array(hidden);
W2 = bc::to_f64(bc::rand_mat(hidden, 1, -0.3, 0.3));
b2 = bc::f64_array(1);

for round in thru 5:
    loss = ai::mlp_train(Xtr, Ytr, W1, b1, W2, b2,
                         ntr, width, hidden, 1, 100, 0.5, "sigmoid", "mean");
    H = ai::dense(Xte, W1, b1, nte, width, hidden, "sigmoid");
    P = ai::dense(H, W2, b2, nte, hidden, 1, "sigmoid");
    o>"epochs " + bc::str((round + 1) * 100) + "  loss " + bc::str(loss)
       + "  test accuracy " + bc::str(count_correct(P, Yte, nte) * 1.0 / nte);
::ext
```

> [!warning] `ai::mlp_train` sums gradients by default and uses one activation for both layers with MSE loss. Always pass `"mean"` when changing row count changes your effective step size; use the manual loop in [[13 - AI Operations - Basics]] for softmax/cross-entropy or mixed activations.

## Save everything

```csy
bc::save_f64("model_w1.csyf64", W1);
bc::save_f64("model_b1.csyf64", b1);
bc::save_f64("model_w2.csyf64", W2);
bc::save_f64("model_b2.csyf64", b2);
bc::save_f64("model_mu.csyf64", mu);
bc::save_f64("model_sd.csyf64", sd);
bc::save_json("model.json", {"width": width, "hidden": hidden});
```

A later `predict.csy` loads the six arrays plus `model.json`, rebuilds the matrix, applies the saved scaler, then calls `ai::dense` twice. Forgetting the scaler or the layer sizes gives meaningless predictions.

## Mini-batches

```csy
batch = 64;
nbatches = (ntr + batch - 1) / batch;
for epoch in thru 100:
    for k in bc::shuffle(bc::range(nbatches)):
        first = k * batch;
        last = bc::min(first + batch, ntr);
        Xb = bc::slice(Xtr, first * width, last * width);
        Yb = bc::slice(Ytr, first, last);
        ai::mlp_train(Xb, Yb, W1, b1, W2, b2,
                      last - first, width, hidden, 1, 1, 0.5, "sigmoid", "mean");
    ::ext
::ext
```

Shuffle whole batch order each epoch. If rows are sorted by class, shuffle rows once before splitting.

## Related

- [[Datasets - Parquet and Binary]]
- [[Cookbook - Recipes]]
- [[13 - AI Operations - Basics]]
- [[AI - Compiled Models]]
