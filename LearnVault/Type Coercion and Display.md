---
title: Type Coercion and Display
aliases: [Type Coercion, Value Display Format]
tags: [language, types, reference]
verified: 2026-11-29
---

# Type Coercion and Display

CSy is dynamically typed. Values carry a runtime tag; conversion is explicit in most places.

## Automatic coercion

| From → to | Rule |
|---|---|
| number → string | `bc::str(42)` → `"42"`; floats use the shortest decimal that round-trips |
| string → number | `bc::int("123")` → `123`; `bc::float("3.14")` → `3.14` |
| bool → number | `true` → `1`, `false` → `0` |
| number → bool | non-zero → `true`, zero → `false` |
| float → int | truncates toward zero; out-of-range is an error |
| int → float | casts to `double`; values above 2^53 may lose precision |

> [!warning] Mixed int/float variables can have different type tags in native and interpreted modes. Prefer consistent numeric types across native and interpreted paths. See [[Native JIT]].

> [!warning] Int→float is a direct cast, not an exact conversion above 2^53: `9007199254740993` becomes `9.007199254740992e+15`. Use `bc::i64_array` for exact 64-bit integers; see [[11 - Packed Arrays]].

## `bc::typeof`

Returns one of these exact strings:

```csy
bc::typeof("x");   # "str"
bc::typeof(42);    # "int"
bc::typeof(3.0);   # "float"
bc::typeof(true);  # "bool"
bc::typeof(none);  # "none"
bc::typeof([]);    # "vec"
bc::typeof({});    # "dict"
```

Packed arrays and tensors are dictionaries at runtime (`"dict"`).

## Display format

| Value | Printed form |
|---|---|
| Integer | decimal, e.g. `42` |
| Float | has a decimal point, e.g. `3.0` |
| String | bare text when printed directly; quoted inside vectors/dicts |
| Boolean | `true` / `false` |
| None | `none` |
| Vector | `[1, 2, 3]` |
| Dict | `{"key": "value"}` |
| Function | `<function name>` |
| `f64_array` | like a vector of floats |

`bc::format` and f-strings use their own formatting rules; see [[F-Strings and Formatting]].

## Comparisons

- `<`, `>`, `<=`, `>=` require two numbers or two strings. Mixed kinds are a runtime error.
- `==` and `!=` work on any two values and compare collections by contents.
- `NaN` is never equal to anything, including itself. Use `bc::isnan(x)`.

## Related

- [[01 - Data Types]]
- [[07 - Operators]]
- [[Numbers and Literals]]
- [[Known Quirks]]
