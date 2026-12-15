---
title: 18 - Reserved Keywords
aliases: [Reserved Keywords, Keywords, Context-Sensitive Keywords]
tags: [language, keywords, reference]
verified: 2026-11-29
---

# 18 - Reserved Keywords

These words are reserved and cannot be used as identifiers.

## Core keywords

`func`, `if`, `orf`, `else`, `while`, `for`, `in`, `thru`, `class`, `extends`, `stop`, `skip`, `rt`, `using`, `as`, `none`, `true`, `false`, `try`, `catch`.

## Operator words

`and` (`&&`), `or` (`||`), `not` (`!`, but covers whole comparisons).

## Context-sensitive words

These are only special in particular positions and can otherwise be variable names:

- `match` - special at the start of a statement with `:`; see [[Match]].
- `case` - special inside `match`.
- `lambda` - special when followed by a parameter name or `:`; see [[Lambdas and Comprehensions]].

```csy
match = "value";   # OK: not a match statement
case = 3;          # OK outside match
lambda = 5;        # OK: not a lambda expression
```

> [!warning] `lambda = func;` is **not** valid: `func` is a reserved keyword and cannot be used as a value.

## Token categories

The lexer recognizes integers, floats, strings, identifiers, keywords, operators, line comments and directives (`#inc`, `#connect`, `#explain`). This is a compact vocabulary for reading `unexpected token` messages; full rules are in [[15 - Special Syntax]] and [[07 - Operators]].

## Compiler-reserved names

Names beginning with `__` or `$` are used by the compiler and should not be used in programs.

## Examples

```csy
# Wrong
func = 5;
if = true;
class = "test";

# Right
my_func = 5;
is_if = true;
class_name = "test";
```

## Troubleshooting cue

- `unexpected keyword` → rename the identifier.
- A variable named `match`/`case`/`lambda` behaves like a name → expected; use it only in non-special positions.
- Strange error on a name beginning with `__` or `$` → compiler-reserved prefix.

See [[15 - Special Syntax]] and [[20 - Common Errors]].

## Next

Continue with [[19 - Deprecated Features]] and [[20 - Common Errors]].
