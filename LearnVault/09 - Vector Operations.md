---
title: 09 - Vector Operations
aliases: [Vector Operations, Vectors, Lists]
tags: [language, vectors, reference]
verified: 2026-11-29
---

# 09 - Vector Operations

Vectors are dynamic, heterogeneous, tagged-value sequences.

## Indexing and mutation

```csy
items = [1, 2, 3, 4, 5];
items[0];      # 1
items[-1];     # 5
items[2] = 99;
bc::len(items);

bc::push(items, 100);        # append, mutates the vector
last = bc::pop(items);       # remove and return last
first = bc::pop(items, 0);   # remove and return at index
gone = bc::remove(items, 0); # remove and return at index
bc::insert(items, 1, 42);    # insert before index
bc::extend(items, [6, 7]);   # append in place
```

> [!warning] `bc::push` requires a vector. `f64_array`/`i64_array` have fixed size; see [[11 - Packed Arrays]].

## Queries and transformations

```csy
bc::index_of(items, 42);        # first index or -1
bc::any([0, 3]);                # true
bc::all([1, 0]);                # false
bc::contains(items, 5);         # true

bc::zip([1, 2, 3], ["a", "b"]); # [[1, "a"], [2, "b"]] - stops at shortest
bc::unique([3, 1, 3, 2, 1]);    # [3, 1, 2]
bc::concat([1], [2, 3]);        # [1, 2, 3] - new vector
bc::flatten([[1, 2], [3], 4]);  # [1, 2, 3, 4] - one level
```

`+` on two numeric vectors is **elementwise addition**, not concatenation. Use `bc::concat`.

> [!warning] `bc::sort`, `bc::reverse` and `bc::shuffle` return **new** values and do not mutate the input. Assign the result: `v = bc::sort(v);`. See [[Compiler Internals]].

```csy
nums = [3, 1, 2];
bc::sort(nums);     # [1, 2, 3]; nums is still [3, 1, 2]
bc::reverse(nums);  # [2, 1, 3]; nums is still [3, 1, 2]
bc::shuffle(nums);  # new order; nums unchanged
bc::sort_by(words, bc::len);
```

## Slices

```csy
v = [10, 20, 30, 40, 50];
v[1:3];       # [20, 30]
v[:2];        # [10, 20]
v[3:];        # [40, 50]
v[-2:];       # [40, 50]

bc::slice(v, 1, 3);   # [20, 30]
bc::slice(v, 2);      # [30, 40, 50]
bc::slice(v, -2);     # [40, 50]
```

Slices work on strings, vectors and packed arrays. Step syntax (`v[::2]`, `v[a:b:c]`) is not supported. See [[Slices and Unpacking]].

## Copying

```csy
backup = bc::copy(items);
```

Assignment does **not** copy: after `b = a`, both names refer to the same data. See [[02 - Variables]].

## Ranges and extended helpers

```csy
bc::range(5);               # [0, 1, 2, 3, 4]
bc::range(2, 5);            # [2, 3, 4]
bc::range(10, 0, -3);       # [10, 7, 4, 1] - 1 to 3 args; stop excluded
bc::enumerate(["a", "b"]);  # [[0, "a"], [1, "b"]]

bc::get(d, "k", 0);         # dict value or default
bc::first(v); bc::last(v);  # optional default for empty
bc::take(v, 2); bc::drop(v, 2);
bc::chunk([1, 2, 3, 4, 5], 2); # [[1, 2], [3, 4], [5]]
bc::min_by(words, bc::len);
bc::max_by(words, bc::len);
bc::group_by(nums, x => x % 2);
bc::binary_search(sorted, x);   # index or -1
bc::sort_desc(v); bc::argsort(v); bc::argmin(v);
bc::cumsum(v); bc::prod(v);
bc::median(v); bc::percentile(v, 90);
bc::linspace(0, 1, 5);          # f64_array
bc::arange(0, 3);               # [0, 1, 2]; step defaults to 1
bc::arange(0, 1, 0.25);         # f64_array
```

## Functional operations

```csy
doubled = bc::map(double, vec);
evens = bc::filter(is_even, vec);
total = bc::reduce(add, vec, initial);
```

Pass a function **value** (the name without parentheses), never the keyword `func`. See [[Functional Operations]].

## Troubleshooting cue

- `v` unchanged after `sort`/`reverse`/`shuffle` → assign the returned value.
- “push on array” → the target is a packed array, not a vector.
- Unexpected shared mutation → use `bc::copy`.

## Next

Continue with [[10 - Dictionaries]], then [[11 - Packed Arrays]].
