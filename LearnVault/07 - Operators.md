---
title: 07 - Operators
aliases: [Operators, Comparison Operators, Logical Operators, Operator Precedence]
tags: [language, operators, reference]
verified: 2026-12-06
---

# 07 - Operators

## Arithmetic

```csy
x = 10 + 5;   # 15
y = 10 - 5;   # 5
z = 10 * 5;   # 50
w = 10 / 5;   # 2
p = 2 ** 10;  # 1024
q = 7 // 2;   # 3
r = 7 % 4;    # 3
```

- `**` is right associative: `-2 ** 2` is `-4`, `2 ** 3 ** 2` is `512`.
- `//` rounds toward negative infinity: `-7 // 2` is `-4`.
- `/` truncates toward zero for integers: `-7 / 2` is `-3`; `10.0 / 4` is `2.5`.
- Integer overflow (64-bit) is a runtime error.
- Integer, float and mixed `%` can run natively. The remainder has the dividend's sign: `-7.5 % 2` is `-1.5`. A zero divisor is an error.
- Integer `**` with a nonnegative exponent returns an exact checked integer; a negative exponent returns a float: `2 ** -3` is `0.125`.
- Arithmetic, floor division and bitwise operators can run in both native backends. See [[Native JIT]] for type-changing cases that still use the VM.
- String repetition works: `"a" * 3` is `"aaa"`. See [[08 - String Operations]].

## Compound assignment

```csy
i += 1;
i -= 1;
i *= 2;
i /= 2;
i %= 5;
```

Both native backends support indexed `+=`, `-=`, `*=`, `/=` and `%=` on eligible ordinary vectors and packed arrays.

An indexed target evaluates its object and index once before the right-hand expression. For example, `v[next()] *= 2;` calls `next()` once. If the right-hand expression changes a variable used as an index, the assignment still writes to the original slot.

> [!warning] `//=` and bitwise compounds such as `|=` are parse errors, even though `//` and `|` work as ordinary operators. `*=`, `/=` and `%=` **are** supported. See [[Compiler Internals]].

## Comparison

```csy
x > 5; x < 5; x >= 5; x <= 5;
x == 5; x != 5;
```

- `<`, `>`, `<=`, `>=` need two numbers or two strings. Mixed kinds are a runtime error.
- `==` and `!=` accept any two values and compare collections by contents.
- `9007199254740993 == 9007199254740992.0` is `false`.
- `NaN` is never equal to anything, including itself; use `bc::isnan(x)`.

## Logic and membership

```csy
a && b; a || b; !a;
a and b; a or b; not a;

2 in [1, 2, 3];          # true
"ell" in "hello";        # true
"k" in {"k": 1};         # true (key test)
9 not in [1, 2, 3];      # true
```

Boolean results can be stored in locals, passed to functions and returned by both native backends. Logical operators short-circuit: `a && b` returns `false` for a falsey `a`, otherwise `b`; `a || b` returns the first truthy operand, otherwise `b`. Thus `2 && 3` is `3` and `0 || -2` is `-2`. Native value contexts support boolean results; numeric operand-returning cases use the VM. `true == 1` is `false`; use `bc::int(flag)` when you explicitly need `0` or `1`. See [[Native JIT]].

`not a == b` means `not (a == b)`, while `!a == b` means `(!a) == b`.

> [!warning] In a print chain, a bare `>` starts the next item. Write `o>(x > 4)` and `o>(x in v)`, not `o>x > 4`. See [[15 - Special Syntax]].

## Bitwise

```csy
5 & 3;    # 1
5 | 3;    # 7
5 ^ 3;    # 6
~5;       # -6
1 << 4;   # 16
256 >> 2; # 64
```

Integers only. `<<` errors on 64-bit overflow; shift amounts are `0..62` for `<<` and `0..63` for `>>`.

## Conditional expressions

```csy
label = "big" if n > 10 else "small";
label = n > 10 ? "big" : "small";
sign = -1 if x < 0 else (1 if x > 0 else 0);
```

Only the chosen branch is evaluated. The `if` form needs the `if` on the same line as the value.

## Precedence (high → low)

1. Calls `()`, indexing `[]`, field access `::`
2. `**` (right associative)
3. `!`, unary `-`, unary `+`, `~`
4. `*`, `/`, `%`, `//`
5. `+`, `-`
6. `<<`, `>>`
7. `&`
8. `^`
9. `|`
10. `>`, `<`, `>=`, `<=`, `in`, `not in`
11. `==`, `!=`
12. `not`
13. `&&` / `and`
14. `||` / `or`
15. Conditional expression
16. Assignment `=`, `+=`, `-=`, `*=`, `/=`, `%=`

## Troubleshooting cue

- `cannot compare numbers with strings` → use `==` or convert both sides.
- Unexpected print output → parenthesize `>`, `in`, conditional and lambda expressions after `>`.
- Compound assignment uses the index chosen before evaluating its right-hand expression.
- Shift or overflow error → check 64-bit range and shift amount.

## Next

Continue with [[08 - String Operations]] and [[Math Functions]].
