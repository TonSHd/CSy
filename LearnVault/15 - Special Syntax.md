---
title: 15 - Special Syntax
aliases: [Special Syntax, Print Syntax, Blocks]
tags: [language, syntax, reference]
verified: 2026-11-29
---

# 15 - Special Syntax

CSy has a few syntax choices that differ from C-like languages.

## Blocks end with `::ext`

```csy
func add(a, b):
    rt a + b;
::ext

if x > 5:
    bc::out>"big";
::ext

for i in thru 5:
    bc::out>i;
::ext

class Dog(name):
    func bark(me):
        rt me::name + " says woof!";
    ::ext
::ext
```

Functions, `if`/`else`/`orf`, loops, classes and `try`/`catch` all use `::ext`. One `::ext` closes a whole `if` chain or `try`/`catch`.

## Return: `rt`

```csy
func add(a, b):
    rt a + b;
::ext

func done():
    bc::out>"done";
    rt 0;
::ext
```

Top-level `rt 0;` ends the program; code after it triggers an unreachable-code warning.

## Output: `>`

```csy
bc::out>value;
using bc::out as o;
o>value;

x = 5;
o>"x=">x>", half=">(x / 2.0);  # x=5, half=2.5
```

Each `>` prints one item on the same line; the newline comes once at the end. Arithmetic (`+ - * / %`) is safe without parentheses.

> [!warning] A bare `>` starts the next printed item. Wrap greater-than, `in`, conditional expressions and lambdas:
>
> ```csy
> o>(x > 4);          # correct
> o>x > 4;            # wrong: prints x, then parses > 4
> o>(x in v);
> o>(a if c else b);
> o>(x => x + 1);
> ```
>
> See [[Known Quirks]].

## Comments

```csy
# single-line comment

#* block comment
   across lines *#

#********** banner lines still work
```

`#*` opens a block comment when followed by any whitespace (space, tab, CR, form feed or newline), because the lexer uses `isspace`; it closes at the next `*#`. A `#*` immediately before EOF is not an opener.

## Access and arrows

```csy
bc::out>"hello";       # namespace
me::name;              # class field / dict key
add = (a, b) => a + b; # lambda
square = x => x * x;
```

`::` is preferred for fields and namespaces. `d.name` still works for string keys but emits a deprecation warning; see [[10 - Dictionaries]].

`match`, `case` and `lambda` are only special in specific syntactic positions and can otherwise be variable names; see [[18 - Reserved Keywords]].

## Summary

| Syntax | Purpose | Example |
|---|---|---|
| `::ext` | End a block | `func f(): rt 1; ::ext` |
| `rt` | Return | `rt value;` |
| `>` | Print one item | `o>"x=">x;` |
| `#* ... *#` | Block comment | `#* note *#` |
| `#inc` | Import module | `#inc basic as bc;` |
| `#connect` | Connect file | `#connect "lib.csy";` |
| `#explain` | Document a name | `#explain f > "desc";` |
| `using` | Alias | `using bc::out as o;` |
| `::` | Namespace/field | `bc::len`, `me::field` |
| `=>` | Lambda | `x => x * 2` |

## Troubleshooting cue

- Error on the line *after* a block → check for a missing `::ext`.
- Printed value is wrong → inspect `>` chains and add parentheses.
- A banner comment breaks parsing → check the `#*` spacing rule.

## Next

Continue with [[18 - Reserved Keywords]] or [[Type Coercion and Display]].
