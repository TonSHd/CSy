---
title: F-Strings and Formatting
aliases: [F-Strings, bc::format, Format Specs]
tags: [language, strings, formatting]
verified: 2026-11-29
---

# F-Strings and Formatting

## f-string interpolation

```csy
n = 4;
a = f"n is {n}, half is {n / 2}";       # "n is 4, half is 2"
b = f"pi is about {3.14159:.2}";        # "pi is about 3.14"
c = f"{{braces}}";                      # "{braces}"
d = f"value {items[0]} and {d::name}";  # indexing and :: members work
```

- Each `{...}` is evaluated and joined as text; expressions may contain calls, indexing, strings with the other quote kind, and `::` members.
- Use `{{` and `}}` for literal braces.
- Put conditionals or lambdas **in parentheses** inside braces: a bare `:` starts a format spec.
- F-strings nest up to 32 levels.
- Plain strings do not treat `{` specially, so `bc::format("{}", x)` keeps working.

> [!warning] A malformed `\x`, `\u` or `\U` escape is an error. `f"{(n > 2 ? 'big' : 'small')}"` is valid; `f"{n > 2 ? 'big' : 'small'}"` is not.

## bc::format placeholders

```csy
bc::format("{} + {} = {}", 1, 2, 3);        # "1 + 2 = 3"
bc::format("pi is {:.3}", 3.14159);         # "pi is 3.142"
bc::format("[{:>6}] [{:<6}]", 42, "ab");    # "[    42] [ab    ]"
bc::format("{{braces}} {}", "ok");          # "{braces} ok"
```

A placeholder is `{}` or `{:` + optional alignment (`<`/`>`) + optional width + optional `.digits`.

- Numbers align right, other values left, unless you specify alignment.
- Too few or too many values is an error.
- Floats without explicit precision use the shortest decimal that round-trips to the same double.

## String escapes

Plain and single-quoted strings share the same escapes; `r"…"` is raw.

| Escape | Meaning |
|---|---|
| `\n`, `\t`, `\\`, `\"`, `\0` | newline, tab, backslash, quote, NUL |
| `\xHH` | one byte |
| `\uHHHH`, `\UHHHHHHHH` | Unicode character |
| `\'` | quote inside a single-quoted string |

See [[08 - String Operations]] for Unicode character indexing and string builtins.

## Related

- [[08 - String Operations]]
- [[15 - Special Syntax]]
- [[Known Quirks]] - brace/precedence traps
