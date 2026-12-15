---
title: 08 - String Operations
aliases: [String Operations, Strings, String Builtins]
tags: [language, strings, reference]
verified: 2026-11-29
---

# 08 - String Operations

Strings hold Unicode text; indexing and length count characters, not bytes.

## Basics

```csy
a = "hello";
b = 'world';
c = a + ", " + b + "!";

bc::len(c);          # length in characters
"日本語"[1];         # "本"
bc::len("日本語");   # 3
```

Bytes that are not valid UTF-8 count as one character each.

String repetition works: `"a" * 3` is `"aaa"`. The named form is `bc::repeat("a", 3)`.

## Core string builtins

```csy
s = "Hello World";

bc::upper(s);                    # "HELLO WORLD"
bc::lower(s);                    # "hello world"
bc::substr(s, 6, 5);             # "World"
bc::find(s, "World");            # 6
bc::replace(s, "World", "CSy");  # "Hello CSy"
bc::trim("  padded  ");          # "padded"
bc::repeat("ab", 3);             # "ababab"
bc::split("a,b,c", ",");         # ["a", "b", "c"]
bc::starts_with(s, "Hel");       # true
bc::ends_with(s, "ld");          # true
```

> [!warning] `bc::upper` and `bc::lower` change ASCII letters only. Other scripts are left unchanged.

## Characters and lines

```csy
bc::lines("a\nb\n");       # ["a", "b"]
bc::pad_left("7", 3, "0"); # "007"
bc::pad_right("ab", 5);    # "ab   "
bc::chars("aé€");          # ["a", "é", "€"]
bc::ord("€");              # 8364
bc::chr(8364);             # "€"
```

## Literals and escapes

```csy
a = "double quoted";
b = 'single quoted';       # same escapes
c = r"C:\new\table";       # raw: backslashes stay literal
d = f"n is {n}, half is {n / 2}";
e = f"pi is {3.14159:.2}";
f2 = f"{{braces}}";
```

Escapes: `\n`, `\t`, `\\`, `\"`, `\0`, `\xHH`, `\uHHHH`, `\UHHHHHHHH`. Malformed escapes are errors.

## Formatting with `bc::format`

```csy
bc::format("{} + {} = {}", 1, 2, 3);        # "1 + 2 = 3"
bc::format("pi is {:.3}", 3.14159);         # "pi is 3.142"
bc::format("[{:>6}] [{:<6}]", 42, "ab");    # "[    42] [ab    ]"
bc::format("{{braces}} {}", "ok");          # "{braces} ok"
```

Placeholders are filled in order. Options: `{}`, `{:<n}`, `{:>n}`, `{:.n}`. See [[F-Strings and Formatting]] for interpolation and the `:` parsing trap.

## Extended string library

```csy
bc::capitalize("hELLO");            # "Hello"
bc::title("the quick fox");         # "The Quick Fox"
bc::strip("  hi  ");                # "hi"
bc::lstrip("xxhi", "x");            # "hi"
bc::rstrip("hixx", "x");            # "hi"
bc::count("banana", "an");          # 2
bc::rfind("abcabc", "bc");          # 4
bc::is_digit("123");                # true
bc::is_alpha("abc");                # true
bc::is_alnum("abc123");             # true
bc::is_space(" ");                  # true
bc::is_upper("ABC");                # true
bc::is_lower("abc");                # true
bc::ljust("ab", 5, ".");            # "ab..."
bc::rjust("ab", 5);                 # "   ab"
bc::center("ab", 6, "*");           # "**ab**"
bc::remove_prefix("foobar", "foo"); # "bar"
bc::remove_suffix("foobar", "bar"); # "foo"
```

> [!note] `bc::count` inputs: the string form counts non-overlapping substrings. For a vector, `f64_array` or `i64_array`, the first argument is scanned as a sequence and the second is compared by value. See [[11 - Packed Arrays]].

## Troubleshooting cue

- Wrong substring position → indices are 0-based and count characters.
- Non-ASCII case not changing → `upper`/`lower` are ASCII-only.
- Odd f-string parse → wrap conditionals and lambdas in parentheses; see [[Known Quirks]].

## Next

Continue with [[09 - Vector Operations]] and [[Type Coercion and Display]].
