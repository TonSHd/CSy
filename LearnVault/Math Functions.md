---
title: Math Functions
aliases: [bc Math, Built-in Math]
tags: [builtins, math, reference]
verified: 2026-11-29
---

# Math Functions

All functions below are `bc::` builtins. Many also work elementwise on `f64_array` (see [[11 - Packed Arrays]]).

## Core math

```csy
bc::sqrt(16);        # 4
bc::pow(2, 10);      # 1024
bc::exp(1);          # e
bc::log(bc::E());    # 1
bc::log2(8); bc::log10(100);
bc::floor(3.7); bc::ceil(3.2); bc::trunc(-2.7);
bc::round(3.5);             # 4, halves away from zero
bc::round(3.14159, 2);      # 3.14
bc::round(1234.5, -2);      # 1200, negative digits round to tens/hundreds
bc::abs(-42); bc::sign(-3); # 42, -1
bc::gcd(12, 18); bc::lcm(4, 6); bc::hypot(3, 4); bc::cbrt(27);
bc::mod(-7, 3);             # 2: sign of the divisor (unlike %)
bc::factorial(10);          # exact, error above 20
bc::comb(5, 2);             # 10
bc::degrees(x); bc::radians(x);
```

> [!tip] Rounding modes: `bc::round(x)` uses `std::round`, so halves go away from zero. For `bc::round(x, d)` with positive `d`, the implementation uses printf-style formatting, normally ties-to-even (`0.125` with `2` digits gives `0.12`, `0.375` gives `0.38`). Negative `d` uses `std::round(x / scale) * scale`.

## Trigonometry

`bc::sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2(y, x)`, `sinh`, `cosh`.

## Aggregations

```csy
bc::max(10, 20, 15);     # any number of arguments
bc::min(10, 20);
bc::max([4, 9, 2]);      # also a vector or f64_array
bc::sum(v); bc::prod(v); bc::mean(v);
bc::std(v);              # population std (divide by n)
bc::var(v); bc::var(v, 1);  # n-1 variant
bc::median(v); bc::percentile(v, 90);
bc::clamp(15, 0, 10);
bc::argmax(v); bc::argmin(v);
```

> [!warning] `bc::mean` of an empty vector/array is an error. `bc::min`/`bc::max` return `nan` whenever **any** input is `nan`, including the multi-argument form. `bc::sum` of ints is exact and errors on overflow. Call `bc::clamp(x, lo, hi)` with three arguments.

## Constants and special values

```csy
bc::PI();  bc::E();   # calls, not properties: bare bc::PI is a function value
bc::isnan(x); bc::isinf(x);
```

## Activations and derivatives

Work on a number, a vector or an `f64_array`:

```csy
bc::sigmoid(x); bc::relu(x); bc::tanh(x);
bc::sigmoid_deriv(y);  # y is the activation output
bc::relu_deriv(y);
bc::tanh_deriv(y);
bc::softmax(logits);       # one row
bc::softmax(flat, cols);   # row-by-row over rows*cols values
```

## Native JIT whitelist

Inside numeric functions these can stay native: `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sqrt`, `exp`, `log`, `log2`, `log10`, `floor`, `ceil`, `round`, `abs`, `sign`, `tanh`, `sigmoid`, `relu`, the three `_deriv` functions, `atan2`, `pow`, `clamp`, `max`, `min`, `isnan`, `isinf`. `max`/`min` stay native only with exactly two numeric arguments. See [[Native JIT]].

## Related

- [[07 - Operators]] - arithmetic operators.
- [[Numbers and Literals]] - literal rules and division semantics.
- [[11 - Packed Arrays]] - array-accepting builtins.
