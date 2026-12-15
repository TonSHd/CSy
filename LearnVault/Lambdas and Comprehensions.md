---
title: Lambdas and Comprehensions
aliases: [Lambdas, Comprehensions, Closures]
tags: [language, functions, collections]
verified: 2026-11-29
---

# Lambdas and Comprehensions

## Lambda syntax

```csy
double = lambda x: x * 2;
add = (a, b) => a + b;
square = x => x * x;
zero = () => 0;
bc::map(lambda x: x + 1, [1, 2, 3]);
```

A lambda is a single-expression function that returns that expression. Both `lambda params: expr` and `params => expr` forms exist.

## Closures

```csy
func make_adder(n):
    rt lambda x: x + n;
::ext
add5 = make_adder(5);
add5(10);    # 15
```

A lambda reads surrounding variables and keeps them after the enclosing function returns.

> [!tip] A lambda or comprehension adds a small helper function. Inside another function it becomes a **closure**, and closures are never compiled natively. Keep hot numeric loops in plain functions ([[Native JIT]]).

`lambda` is only special when followed by a parameter name or `:`; a variable named `lambda` works elsewhere. Error traces show `lambda` and `comprehension` as names.

## Comprehensions

```csy
[x * x for x in bc::range(6)];                  # [0,1,4,9,16,25]
[x for x in nums if x % 2 == 0];                # filter
[[i, j] for i in bc::range(2) for j in bc::range(2)];
[a + b for a, b in pairs];
{w: bc::len(w) for w in words};                 # dict comprehension
```

- Several `for` parts and `if` filters may follow the expression.
- Loop names are local to the comprehension; outer variables of the same name are unchanged.
- Dict comprehensions need string keys.

## Related

- [[04 - Functions]]
- [[09 - Vector Operations]]
- [[Functional Operations]]
- [[Known Quirks]]
