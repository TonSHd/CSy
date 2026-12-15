---
title: Study Exercises
aliases: [Practice, CSy Exercises]
tags: [study, practice, tutorial]
verified: 2026-12-15
---

# Study Exercises

Predict the output, type the program into a `.csy` file, then run it with a fresh `csyc`. Expected output below excludes the `[csy] running ...` status line, which goes to stderr; see [[00 - Getting Started]] and [[Compiler Internals]].

Use [[MOC - Study Path]] to read the linked note *before* each exercise if the result surprises you.

## 1. Print a comparison safely

What does this print?

```csy
#inc basic as bc;
x = 5;
bc::out>(x > 4);
```

> [!success]- Answer and why
> ```text
> true
> ```
> Parentheses stop the second `>` from starting another item in the print chain. Without them, `o>x > 4;` prints `x` and then parses `> 4`. See [[15 - Special Syntax]] and [[Known Quirks]].

## 2. Unpack a longer vector

```csy
#inc basic as bc;
a, b = [1, 2, 3];
bc::out>(a);
bc::out>(b);
```

> [!success]- Answer and why
> ```text
> 1
> 2
> ```
> Extra source items are ignored. Too few items is an index error. See [[02 - Variables]] and [[Slices and Unpacking]].

## 3. Assignment shares; `bc::copy` copies

```csy
#inc basic as bc;
a = [1, 2, 3];
b = a;
b[0] = 9;
bc::out>(a);
c = bc::copy(a);
c[0] = 7;
bc::out>(a);
bc::out>(c);
```

> [!success]- Answer and why
> ```text
> [9, 2, 3]
> [9, 2, 3]
> [7, 2, 3]
> ```
> Vector assignment aliases the same value. `bc::copy` makes an independent vector. See [[09 - Vector Operations]] and [[Using Aliasing]].

## 4. Copy each packed array type

```csy
#inc basic as bc;
f = bc::f64_array(3);
f[0] = 1.0;
fc = bc::copy(f);
fc[0] = 2.0;
bc::out>(f[0]);

i = bc::i64_array(3);
i[0] = 1;
ic = bc::copy(i);
ic[0] = 2;
bc::out>(i[0]);
```

> [!success]- Answer and why
> ```text
> 1
> 1
> ```
> `bc::copy` gives each packed array an independent buffer. See [[11 - Packed Arrays]].

## 5. Compound assignment evaluates a computed target once

```csy
#inc basic as bc;
calls = 0;
func next():
    calls = calls + 1;
    rt 1;
::ext
v = [10, 20, 30];
v[next()] *= 2;
bc::out>(calls);
bc::out>(v);
```

> [!success]- Answer and why
> ```text
> 1
> [10, 40, 30]
> ```
> The index expression runs once before the right-hand expression. See [[07 - Operators]].

## 6. `range` and `clamp` arity

```csy
#inc basic as bc;
bc::out>(bc::range(2, 5));
bc::out>(bc::clamp(12, 0, 10));
```

> [!success]- Answer and why
> ```text
> [2, 3, 4]
> 10
> ```
> `bc::range` accepts one to three numbers. `bc::clamp` takes exactly three. Try `bc::clamp(7)` to see the compiler’s argument count error. See [[03 - Control Flow]] and [[Math Functions]].

## 7. NaN propagates through `min`

```csy
#inc basic as bc;
n = bc::sqrt(-1.0);
bc::out>(bc::isnan(n));
bc::out>(bc::min(1.0, n, 2.0));
```

> [!success]- Answer and why
> ```text
> true
> nan
> ```
> `bc::min`/`bc::max` return `nan` if any input is `nan`. Test with `bc::isnan(x)` or `x != x`. See [[Math Functions]] and [[Numbers and Literals]].

## 8. Pass a function value, not the `func` keyword

```csy
#inc basic as bc;
func double(x):
    rt x * 2;
::ext
bc::out>(bc::map(double, [1, 2, 3]));
```

> [!success]- Answer and why
> ```text
> [2, 4, 6]
> ```
> `bc::map`, `bc::filter` and `bc::reduce` take a function value. `bc::map(func, ...)` is an error. See [[Functional Operations]] and [[20 - Common Errors]].

## Turning an exercise into a diagnostic drill

1. Deliberately remove one pair of parentheses or one `;`.
2. Build with `csyc build script.csy --verbose --log build.log`.
3. Find the stage that failed using [[Compiler Internals]].
4. Decode the header with [[Reading Diagnostics]].
5. Restore the program and confirm the original output again.

## Next

Use [[Local Examples Map]] for larger verified programs, or return to [[MOC - Study Path]].
