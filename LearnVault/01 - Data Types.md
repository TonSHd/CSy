---
title: 01 - Data Types
aliases: [Data Types, Types, Values]
tags: [language, types, reference]
verified: 2026-11-29
---

# 01 - Data Types

CSy is dynamically typed: a value carries its type at run time. Variables do not need declared types.

## Primitive values

```csy
x = 42;
negative = -10;
hex_value = 0xFF;        # 255
binary = 0b1010;         # 10
octal = 0o17;            # 15
large = 1_000_000;       # underscores ignored

y = 3.14;
scientific = 1e3;        # 1000.0

name = "CSy";
single = 'hello';
raw = r"C:\new\table";
formatted = f"pi is {3.14159:.2}";

ready = true;
error = false;
empty = none;
```

Details: [[Numbers and Literals]], [[F-Strings and Formatting]].

## Composite values

```csy
nums = [1, 2, 3, 4, 5];              # vector
mixed = [1, "hello", true];
nested = [[1, 2], [3, 4]];

person = {"name": "Alice", "age": 30};  # dict / record
empty_dict = {};

weights = bc::f64_array(64);          # packed float buffer
ids = bc::i64_array(10);              # packed integer buffer
```

- Vectors hold heterogeneous tagged values; see [[09 - Vector Operations]].
- Dicts preserve insertion order; see [[10 - Dictionaries]].
- Packed arrays are fixed-size and raw-element; see [[11 - Packed Arrays]].
- Shaped tensors are dict wrappers over `f64_array`; see [[Tensor Operations]].

## `bc::typeof`

The exact strings are:

```csy
bc::typeof("x");    # "str"      (not "string")
bc::typeof(42);     # "int"
bc::typeof(3.0);    # "float"
bc::typeof(true);   # "bool"
bc::typeof(none);   # "none"
bc::typeof([]);     # "vec"
bc::typeof({});     # "dict"
```

Packed arrays and tensors report `"dict"` because they are dictionary-backed at runtime.

## Conversion

```csy
bc::str(42);          # "42"
bc::int("123");       # 123
bc::float("3.5e2");   # 350.0
bc::float("inf");     # infinity; 1.0 / 0.0 is an error
```

See [[Type Coercion and Display]] for coercion, comparisons and printed forms.

> [!warning] `bc::min`/`bc::max` return `nan` if any input is `nan`, including the multi-value form. Test with `bc::isnan(x)`.

## Troubleshooting cue

- `"string"` is not a value returned by `typeof`; use `"str"`.
- Mixed ordered comparisons (`1 < "2"`) are runtime errors. Equality works on any two values.
- Vectors contain nested arrays; packed arrays do not. Use `bc::to_f64(v)` to convert.

## Next

Continue with [[02 - Variables]] and [[07 - Operators]].
