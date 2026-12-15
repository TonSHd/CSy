---
title: 02 - Variables
aliases: [Variables, Assignment, Unpacking]
tags: [language, variables, reference]
verified: 2026-11-29
---

# 02 - Variables

Variables are created by assignment. Their type is inferred from the value.

## Declaration and assignment

```csy
x = 10;
y = 3.14;
name = "CSy";
ready = true;
empty = none;
nums = [1, 2, 3];
person = {"name": "Alice", "age": 30};

x += 1;
x -= 2;
x *= 3;
x /= 2;
x %= 5;
```

`*=`, `/=` and `%=` are supported. `//=` and bitwise compound forms such as `|=` are parse errors. See [[Known Quirks]].

The left side of `=` may be a variable, index or field:

```csy
v[0] = 1;
me::field = value;
```

It may not be a literal, module name, module member, or a module used as a value:

```csy
bc = 1;          # error when bc is an #inc alias
bc::len = 5;     # error
x = bc;          # error: modules are not values
```

## Before first assignment

- Top level: reading an unassigned name is a compile error.
- Inside a loop: it is a warning, because an earlier iteration may have assigned it.

```csy
x = 0;
while x < 3:
    x += 1;
::ext
```

## Multiple assignment

```csy
a, b = 1, 2;
a, b = b, a;                 # swap
x, y = [7, 8];               # unpack one vector
v[0], v[1] = v[1], v[0];     # elements work too
```

With `n` names on the left, the right side is either `n` values or one vector. All right-side values are evaluated before assignment. Extra vector items are ignored; too few items is an index error. See [[Slices and Unpacking]].

> [!warning] Starred unpacking (`a, *rest = v`) is **not** supported.

## Aliasing, not copying

```csy
a = [1, 2];
b = a;
b[0] = 9;   # a is now [9, 2]

backup = bc::copy(a);
```

The same aliasing applies to dicts and packed arrays. See [[09 - Vector Operations]] and [[11 - Packed Arrays]].

## Scope

- Top-level variables are module-level.
- Function parameters and locals are function-scoped.
- Loop variables are local to the loop.
- A parameter or local hides an outer name of the same spelling.
- A module variable written by a function prevents native compilation of that function; see [[Native JIT]].

## Troubleshooting cue

If a value changes “by itself”, look for a missing `bc::copy`. If a name is unknown at compile time, check spelling and whether it is assigned before its first read.

## Next

Continue with [[03 - Control Flow]].
