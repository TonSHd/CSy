---
title: Hashing, Regex and Time
aliases: [Regex, Time and Dates, Hashing]
tags: [builtins, regex, time]
verified: 2026-11-29
---

# Hashing, Regex and Time

## Hashing and encoding

```csy
bc::sha256("abc");          # 64 hex digits
bc::md5("abc");             # 32 hex digits; checksums, not security
bc::base64_encode("hello!"); bc::base64_decode("aGVsbG8h");
bc::hex_encode("hi"); bc::hex_decode("6869");
bc::uuid4();                # random v4 UUID, OS randomness, not seed-dependent
```

These functions work on the **bytes** of a string.

## Regular expressions

```csy
bc::re_test("^a.c$", "abc");                    # true, matches anywhere
bc::re_find("[0-9]+", "ab123cd45");             # "123" or none
bc::re_find_all("[0-9]+", "ab123cd45");         # ["123", "45"]
bc::re_groups("(\\w+)@(\\w+)", "me@site");      # ["me", "site"] or none
bc::re_replace("(\\w+) (\\w+)", "hello world", "$2 $1");
bc::re_split(",\\s*", "a, b,c");
```

CSy uses its own **iterative** matcher, so it avoids recursion/stack blowups. Runtime still depends on text length, compiled pattern size and match count, and large inputs can be slow or hit a cap: 200,000 compiled steps, 20,000,000 matches and a 1 GiB replacement cap. Text is read as UTF-8, so `.` and `[...]` match whole characters.

**Supported:** literals and `.`; `\n \t \r \f \v \0`, `\xHH`, `\uHHHH`, `\` before punctuation; classes `[abc]`, `[^abc]`, `[a-z]`, `\d \D \w \W \s \S`; groups `( )` and `(?: )` (up to 99 captures); alternation `a|b`; quantifiers `* + ?` and `{n}`, `{n,}`, `{n,m}` (up to 1000) plus lazy forms; anchors `^`/`$`, `\b`/`\B`.

> [!warning] Unsupported and reported as errors: backreferences (`\1`), lookahead/lookbehind, named groups, flags, `\p`, `\k`, `\A`, `\z`. Pattern length max 10,000 chars; repeats expanding to more than 200,000 steps are refused.

Empty matches are reported by `re_find_all`/`re_replace` (`re_find_all("a*", "baab")` gives `["", "aa", "", ""]`); `re_split` ignores them. Replacement supports `$1`–`$99`, `$&` and `$$`.

## Time and dates

```csy
bc::time();       # monotonic seconds; unspecified epoch
bc::time_ns();    # monotonic nanoseconds
bc::sleep(1.5);   # capped at one day

bc::time_format(0);                            # "1970-01-01 00:00:00" UTC
bc::time_format(ts, "%d/%m/%Y", true);         # third arg = local time
bc::time_parse("2020-01-02 03:04:05", "%Y-%m-%d %H:%M:%S");
d = bc::date_parts(ts);                        # year, month, day, hour, minute, second, weekday, yearday
```

`weekday` is 0 for Monday. Formats use C `strftime`/`strptime` codes. `time_parse` is unavailable on Windows.

> [!warning] `bc::time` / `bc::time_ns` are monotonic elapsed-time values, not Unix timestamps. Do not pass `bc::time()` to `time_format` or `date_parts`; those interpret their seconds as Unix epoch time.

## Pi digits

```csy
bc::pi_digits(50);
```

Requires GMP when the compiler is built; otherwise it raises "bc::pi_digits requires GMP; rebuild with the GMP C++ development library installed".

## Related

- [[08 - String Operations]]
- [[12 - Built-in Functions]]
- [[20 - Common Errors]]
