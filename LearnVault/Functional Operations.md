---
title: Functional Operations
aliases: [map filter reduce, bc::map]
tags: [builtins, vectors, functions]
verified: 2026-11-29
---

# Functional Operations

`bc::map`, `bc::filter` and `bc::reduce` take a **function value**, not the `func` keyword.

```csy
func double(x):
    rt x * 2;
::ext

numbers = [1, 2, 3, 4, 5];
doubled = bc::map(double, numbers);          # [2,4,6,8,10]
evens = bc::filter(x => x % 2 == 0, numbers);
total = bc::reduce((a, b) => a + b, numbers, 0);
```

> [!warning] `bc::map(func, numbers)` is a compile error ("expected an expression but got 'func'"). Use the function name without parentheses, a lambda, or a `using` alias. The function must be defined before it is passed.

`bc::filter` keeps elements where the function returns a truthy value; `bc::reduce` folds left from an initial accumulator.

## Related helpers

- `bc::sort_by(words, bc::len)` - stable sort by key function (keys all numbers or all strings).
- `bc::min_by(v, key)`, `bc::max_by(v, key)`, `bc::group_by(v, key)`.
- `bc::map`, `bc::filter`, `bc::reduce` require a vector; they **do not** accept `f64_array`.

See [[09 - Vector Operations]] and [[Lambdas and Comprehensions]].

## Related

- [[04 - Functions]]
- [[12 - Built-in Functions]]
- [[20 - Common Errors]]
