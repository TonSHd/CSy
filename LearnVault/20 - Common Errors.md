---
title: 20 - Common Errors
aliases: [Common Errors, Pitfalls, Frequent Mistakes]
tags: [troubleshooting, reference]
verified: 2026-11-29
---

# 20 - Common Errors and Pitfalls

Symptom-first index. For a full error-message map, see [[MOC - Troubleshooting]].

## Class body contains `var`

```csy
# Wrong
class Model(name):
    var weights = bc::f64_array(4);  # ERROR
::ext
```

Classes may contain only methods. Initialize extra fields inside a method with `me::weights = ...`. See [[05 - Classes]].

## `bc::map(func, ...)`

```csy
# Wrong
doubled = bc::map(func, numbers);

# Right
func double(x):
    rt x * 2;
::ext
doubled = bc::map(double, numbers);
```

Pass a function **value**, never the `func` keyword. See [[Functional Operations]].

## Method defaults or keyword arguments

```csy
# Wrong
class Point(x, y):
    func translate(me, dx = 0, dy = 0):
        ...
    ::ext
::ext
p::translate(dy = 5);  # ERROR
```

Class methods reject defaults, `*rest` and keyword arguments. Constructors accept keyword arguments. See [[04 - Functions]] and [[Compiler Internals]].

## Print-chain comparison

```csy
o>x > 4;      # wrong: prints x, then parses the second >
o>(x > 4);    # right
o>(x in v);   # right
```

See [[15 - Special Syntax]] and [[Known Quirks]].

## Wrong argument count

```csy
func add(a, b):
    rt a + b;
::ext

add(1);       # compile error
add(1, 2, 3); # compile error
```

Calls through function values fail at run time instead. See [[04 - Functions]].

## Reading before assignment

```csy
x = x + 1;              # top-level compile error

while condition:
    rt x;               # loop warning: maybe unassigned
::ext
```

Initialize before use. See [[02 - Variables]].

## Index out of bounds

```csy
nums = [1, 2, 3];
nums[5];    # error
nums[-1];   # 3
```

Valid indexes are `0..len-1`; negative indexes count from the end. See [[09 - Vector Operations]].

## Comparing mixed types

```csy
mixed = [1, "hello", 3.14];
bc::sort(mixed);        # error: cannot order numbers and strings
```

Ordering needs two numbers or two strings. Equality accepts any two values. See [[07 - Operators]].

## Module used as a value

```csy
x = bc;        # error
x = bc::len(v); # right
```

See [[06 - Module Imports]].

## Packed array mutation surprises

- `bc::push` on `f64_array`/`i64_array` is an error; they are fixed size.
- `b = a` shares the buffer. Use `bc::copy(a)` for an independent packed array.
- `bc::sort`, `bc::reverse`, `bc::shuffle` return new values; assign the result.

See [[11 - Packed Arrays]].

## `typeof` returns `str`

```csy
bc::typeof("x"); # "str", not "string"
```

See [[01 - Data Types]] and [[Type Coercion and Display]].

## Unsupported compound operators

`*=`, `/=` and `%=` are supported; `//=` and bitwise compounds such as `|=` are parse errors. See [[07 - Operators]].

## Checklist

1. Reproduce with a minimal `.csy` file.
2. Read the diagnostic header: file, line, column, and kind (`error` or `warning`); see [[Reading Diagnostics]].
3. Check [[Known Quirks]] and this note.
4. Compare with a verified example in [[Local Examples Map]].
5. Fix the source note if it disagrees with the local compiler.

## Next

Return to [[MOC - Study Path]] or [[_Index]].
