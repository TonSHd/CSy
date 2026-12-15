---
title: Data Analysis
aliases: [df module, Dataframe, Module Data]
tags: [module, data, statistics]
verified: 2026-11-29
---

# Data Analysis (`df::`)

The `data` module works on tables (the shape returned by `bc::load_csv`/`load_parquet`) and plain vectors/arrays.

```csy
#inc basic as bc;
#inc data as df;
t = bc::load_csv("sales.csv");
bc::out>df::format(df::describe(t));
```

A table is `{names, rows, columns}`. Functions that change a table return a **new** table and leave the original alone. Whole numbers are compared and summed exactly; an int sum overflow is an error. Missing values are `none` in vectors and `NaN` in `f64_array`; most functions skip them.

## Build and inspect

```csy
t = df::table({"city": ["Oslo","Rome"], "temp": [4.5,18.0]});
df::shape(t);                    # [2, 2]
df::column(t, "temp");
df::head(t, 3); df::tail(t, 3);  # default 5
df::format(t); df::format(t, 10);
df::rows(t);                     # one dict per row
df::from_rows([{"a":1},{"a":2,"b":"x"}]);
```

## Transform

```csy
df::select(t, ["city","temp"]); df::drop(t, "temp");
df::rename(t, {"temp":"celsius"});
df::add_column(t, "f", [40.1,64.4]);
df::add_column(t, "f", df::map_rows(t, r => r["temp"] * 9 / 5 + 32));
df::filter(t, r => r["temp"] > 10);
df::sort(t, "temp", true);
df::value_counts(df::column(t, "city"));
```

Sorting is stable and puts missing values last.

## Group and join

```csy
df::group_by(t, "region", {"sales": ["sum","mean"], "units": "max"});
df::group_by(t, ["region","product"], {"sales":"sum"});
df::join(orders, customers, "customer_id");
df::join(orders, customers, ["a","b"], "left");
```

Aggregations: `sum`, `mean`, `min`, `max`, `count`, `median`, `std`, `var` (n−1), `first`, `last`, `nunique`. Output columns are named `column_how`. Joins add `_right` to duplicate column names; rows with a missing key never match.

## Clean and describe

```csy
df::missing(t); df::drop_missing(t); df::drop_missing(t, ["temp"]);
df::fill_missing(t, 0); df::fill_missing(t, {"temp":0,"city":"?"});
df::describe(t); df::corr_matrix(t);
df::matrix(t, ["x","y"]);       # row-major f64_array for ai::
```

## Vector statistics

```csy
df::corr(x,y); df::cov(x,y); df::cov(x,y,0);
df::quantile(v, 0.9); df::mode(v); df::rank(v);
df::zscore(v); df::minmax(v);
df::diff(v, 7); df::pct_change(v);
df::rolling_mean(v,7); df::rolling_sum/min/max/std(...);
df::histogram(v, 10); df::linear_fit(x,y);
```

A rolling value is `NaN` until the window is full or contains a missing value. Histogram puts the maximum in the last bin.

## Charts

```csy
df::svg_line("trend.svg", x, {"units":u,"revenue":r}, {"title":"Sales","xlabel":"week"});
df::svg_scatter("points.svg", x, y, {"ylabel":"revenue"});
df::svg_bar("regions.svg", labels, values, {"title":"Revenue"});
df::svg_hist("dist.svg", values, 20);
bc::out>df::spark([1,3,2,5,8,4,9]);
bc::out>df::bar_text(labels, values, 30);
```

SVG options: `title`, `xlabel`, `ylabel`, `width`, `height` (200–4000, default 640×400). Writes are atomic. A missing value breaks a line instead of drawing zero.

## Related

- [[Datasets - JSON and CSV]]
- [[Datasets - Parquet and Binary]]
- [[13 - AI Operations - Basics]]
