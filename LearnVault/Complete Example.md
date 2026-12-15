---
title: Complete Example
aliases: [Full Program Example]
tags: [study, example]
verified: 2026-12-15
---

# Complete Example

A compact program using imports, aliases, functions, recursion, classes, loops, dicts and conditionals.

```csy
#inc basic as bc;
using bc::out as o;

func factorial(n):
    if n <= 1:
        rt 1;
    ::ext
    rt n * factorial(n - 1);
::ext

class Counter(count):
    func increment(me):
        me::count += 1;
        rt me::count;
    ::ext
::ext

nums = [1, 2, 3, 4, 5];
o>"factorials:";
for i in nums:
    o>factorial(i);
::ext

c = Counter(0);
count = c::increment();
o>count;
count = c::increment();
o>count;

tally = {"a": 0, "b": 0};
tally["a"] += 1;

if count > 1:
    o>"count is big";
else:
    o>"count is small";
::ext

rt 0;
```

## What to notice

- `#inc` imports a module; `using` creates an alias for a builtin.
- Functions and blocks end with `::ext`, not indentation or braces.
- `rt` returns a value; top-level `rt 0;` ends the program.
- Constructor parameters become fields; methods receive the instance as `me` and use `me::field`.
- `o>value;` prints; `>` chains print items on one line.
- Dict access uses `["key"]`; class field access uses `::`.

## Run it

Save the program as `example.csy` and run either the source or the built object.

```bash
csyc example.csy
csyc build example.csy -o example.cso
csyc run example.cso
```

```text
factorials:
1
2
6
24
120
1
2
count is big
```

## Related

- [[00 - Getting Started]]
- [[04 - Functions]]
- [[05 - Classes]]
- [[10 - Dictionaries]]
