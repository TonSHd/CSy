---
title: Slices and Unpacking
aliases: [Slices, Multiple Assignment]
tags: [language, vectors, strings]
verified: 2026-11-29
---

# Slices and Unpacking

## Slice syntax

```csy
v = [10, 20, 30, 40, 50];
v[1:3];    # [20, 30]
v[:2];     # [10, 20]
v[3:];     # [40, 50]
v[-2:];    # [40, 50]
s = "hello world";
s[0:5];    # "hello"
```

`a[start:stop]` returns elements from `start` up to **but not including** `stop`. Either bound may be omitted; negative bounds count from the end.

- Works on strings (by character), vectors, `f64_array` and `i64_array`; returns a new value of the same type.
- A range outside the sequence is an **error**, not a silent clamp.
- Slices with a step (`v[::2]`, `v[a:b:c]`) are **not supported**.

## bc::slice equivalent

```csy
bc::slice(items, 1, 3);   # [2, 3]
bc::slice(items, 2);      # index 2 to the end
bc::slice(items, -2);     # last two
bc::slice(items, 1, -1);  # drop first and last
```

`bc::slice` also accepts `f64_array`/`i64_array`, but not strings (use `bc::substr`). It copies only the top level: nested rows remain shared with the original.

## Multiple assignment

```csy
a, b = 1, 2;
a, b = b, a;                 # swap
x, y = [7, 8];               # unpack a vector
v[0], v[1] = v[1], v[0];     # elements and fields work
for a, b in [[1, 2], [3, 4]]:
    bc::out>a + b;
::ext
```

With `n` names on the left, the right side is either `n` values or **one vector** to unpack. All right-side values are evaluated before assignment.

> [!warning] Extra vector items are silently ignored (`a, b = [1, 2, 3]` leaves `3` unused); too few items is an index error. Starred unpacking (`a, *rest = v`) is not supported.

## Related

- [[09 - Vector Operations]]
- [[02 - Variables]]
- [[03 - Control Flow]] - loop unpacking
- [[Known Quirks]]
