---
title: AI - Classical ML
aliases: [Classical Machine Learning, ml_fit]
tags: [ai, classical-ml, reference]
verified: 2026-11-29
---

# AI - Classical ML

Classical models use `ai::batch(features, targets)` dictionaries and CPU `f64` tensors. `ai::ml_fit` returns a **new** fitted model and leaves the constructor's result untouched.

```csy
#inc ai as ai;

data = ai::batch(features, targets);
model = ai::ml_fit(ai::random_forest_classifier({"n_trees": 100, "seed": 7}), data);
labels = ai::ml_predict(model, new_features);
chances = ai::ml_predict_proba(model, new_features);
report = ai::ml_evaluate(model, data);
scores = ai::ml_cross_validate(ai::knn_classifier({"k": 5}), data, 5, 42);
ai::ml_save(model, "model.json");
model = ai::ml_load("model.json");
```

## Constructors

| Constructor | Task | Key options (defaults) |
|---|---|---|
| `ai::linear_regression` | regression, multi-target | `l2` (0), `fit_intercept` (true) |
| `ai::logistic_regression` | classification | `l2` (0.001), `max_iter` (200), `tol` (1e-6), `fit_intercept` (true) |
| `ai::knn_classifier`, `ai::knn_regressor` | classification/regression | `k` (5), `weights` (`uniform`\|`distance`) |
| `ai::gaussian_nb` | classification | `var_smoothing` (1e-9) |
| `ai::decision_tree_*` | classification/regression | `max_depth` (0), `min_samples_split` (2), `min_samples_leaf` (1), `max_features` (0), `seed` (0), `criterion` (gini\|entropy) |
| `ai::random_forest_*` | classification/regression | tree options + `n_trees` (100), `bootstrap` (true) |
| `ai::kmeans` | clustering | `k` (8), `max_iter` (300), `tol` (1e-4), `n_init` (5), `seed` (0), `init` |
| `ai::pca` | dimensionality reduction | `n_components` (0 = all), `whiten` (false) |

Unknown options, wrong types or out-of-range values are errors naming the option.

## Common API

- `ai::ml_predict(model, features)` → `[rows, 1]` tensor (or several columns for multi-target linear regression).
- `ai::ml_predict_proba(model, features)` → `[rows, classes]`; columns follow sorted `model["classes"]`.
- `ai::ml_transform(model, features)` → PCA components or k-means distances; `ai::ml_inverse_transform` maps PCA back.
- `ai::ml_evaluate(model, batch)` → regression: `mse`, `rmse`, `mae`, `r2`; classification: `accuracy`, `precision`, `recall`, `f1`, `labels`, `confusion`; k-means: `inertia`; PCA: `reconstruction_mse`, `explained_variance_ratio`.
- `ai::ml_cross_validate(model, batch, k, seed[, stratified])` → `scores`, `mean`, `std`, `metric`, `folds`, `stratified`. Classifiers are stratified by default.
- `ai::ml_to_json`, `ai::ml_from_json`, `ai::ml_save`, `ai::ml_load` round-trip a fitted model exactly.

Fitted models are dictionaries: `coef`, `intercept`, `classes`, `importances`, `centers`, `labels`, `inertia`, `components`, `explained_variance`, `converged`, `n_iter`.

> [!warning] Nothing is scaled for you. Standardize features first (see [[Datasets - Parquet and Binary|standardizer helpers]]). Linear regression needs `l2 > 0` for collinear/constant columns. `ai::pca` allows at most 600 features.

## Metrics and folds

```csy
ai::mean_squared_error(truth, predicted);
ai::root_mean_squared_error(truth, predicted);
ai::mean_absolute_error(truth, predicted);
ai::r2_score(truth, predicted);
ai::accuracy_score(truth, predicted);
ai::precision_score(truth, predicted, "macro");
ai::recall_score(truth, predicted, "weighted");
ai::f1_score(truth, predicted, "binary");
ai::roc_auc_score(truth, scores);
ai::log_loss(truth, probabilities);
ai::confusion_matrix(truth, predicted);
ai::regression_metrics(truth, predicted);
ai::classification_metrics(truth, predicted);

folds = ai::kfold_indices(rows, 5, 42);
folds = ai::stratified_kfold_indices(labels, 5, 42);
train = ai::batch_select_rows(batch, folds[0]["train"]);
check = ai::batch_select_rows(batch, folds[0]["validation"]);
```

Averages: `macro` (default), `micro`, `weighted`, `binary`. Ties are settled deterministically; forests and k-means derive every tree/start from `seed`.

## Related

- [[Datasets - Parquet and Binary]]
- [[Data Analysis]]
- [[AI - Compiled Models]]
