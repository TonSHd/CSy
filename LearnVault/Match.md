---
title: Match
aliases: [match statement, case]
tags: [language, control-flow]
verified: 2026-11-29
---

# Match

`match` compares a value with each `case` using `==`, top to bottom, and runs the **first** matching body.

```csy
match status:
    case 200:
        bc::out>"ok";
    case 301, 302:
        bc::out>"moved";
    else:
        bc::out>"other";
::ext
```

- A `case` may list several values separated by commas.
- `else` runs when nothing matched.
- The whole block ends with **one** `::ext`.
- Patterns are ordinary expressions: numbers, strings or variables.

> [!note] `match` and `case` are only special at the start of a statement that has a `:` after it. Variables with those names work elsewhere.

## Relationship to if/orf

Use `match` for equality dispatch over one value; use `orf` ([[03 - Control Flow]]) for ordered boolean conditions. `match` does not do pattern destructuring.

## Related

- [[03 - Control Flow]]
- [[18 - Reserved Keywords]]
- [[Lambdas and Comprehensions]]
