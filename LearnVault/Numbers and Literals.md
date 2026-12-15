---
title: Numbers and Literals
aliases: [Number Literals, Integer Literals]
tags: [language, types, numbers]
verified: 2026-11-29
---

# Numbers and Literals

CSy has integers (signed 64-bit) and IEEE-754 doubles. The literal form decides the type.

## Integer literals

```csy
a = 42;          # decimal int
b = -10;
c = 0xFF;        # 255, hex
d = 0b1010;      # 10, binary
e = 0o17;        # 15, octal
f = 1_000_000;   # underscores between digits are ignored
```

> [!warning] A hex/binary/octal literal that does not fit in 64 bits is an error. Integer arithmetic overflow is a **runtime error**, never wraparound.

## Float literals

```csy
x = 3.14;
y = -0.5;
z = 2.0;         # a float, even though it is whole
e = 1e3;         # scientific notation is a float
f = 1_000.5;     # underscores work in floats too
```

A number without a fraction or exponent is an int; adding `.0` or `e` makes it a float.

## Arithmetic essentials

| Expression | Value | Rule |
|---|---|---|
| `10 / 4` | `2` | int / int truncates toward zero |
| `10.0 / 4` | `2.5` | float on either side gives a float |
| `7 // 2` | `3` | floor division, rounds toward −∞ |
| `-7 // 2` | `-4` | floor division of a negative |
| `-7 % 3` | `-1` | modulo takes the sign of the left operand |
| `-2 ** 2` | `-4` | `**` binds tighter than unary minus |
| `2 ** 3 ** 2` | `512` | `**` is right associative |
| `2 ** -1` | `0.5` | negative exponent gives a float |

- Integer `// 0` and `% 0` are runtime errors.
- `**` and `//` have **no compound** form: write `x = x ** 2;`, not `x **= 2;`.
- `+=`, `-=`, `*=`, `/=`, `%=` exist; the target is read and written once.

> [!warning] `x *= 2` works, but `x //= 2`, `x |= 1` and other new compound forms are **not** supported (parse error).

## Mixed types

- int + float → float; comparing int with float is exact (`9007199254740993 == 9007199254740992.0` is `false`).
- `+` joins two strings; for vectors it is **elementwise numeric addition**, not concatenation. Use `bc::concat(a, b)` to join vectors.

## Special values

- `bc::sqrt(-1)` gives `nan`; Parquet/CSV nulls in `f64_array` columns load as `NaN`.
- Use `isnan(x)` / `bc::isnan(x)` to test: `NaN` is never equal to anything, including itself.
- `bc::float("inf")` and `bc::float("1e999")` behave differently: `"inf"` gives infinity, `"1e999"` is an error.

## Related

- [[07 - Operators]] - full operator set and precedence.
- [[Math Functions]] - numeric builtins.
- [[01 - Data Types]] - where these literal types are used.
- [[Known Quirks]] - overflow and precision traps.
