---
title: 03 - Control Flow
aliases: [Control Flow, Loops, Conditionals]
tags: [language, control-flow, reference]
verified: 2026-11-29
---

# 03 - Control Flow

Blocks start with `:` and end with `::ext`.

## Conditionals

```csy
if x > 5:
    bc::out>"big";
orf x == 5:
    bc::out>"exactly five";
else:
    bc::out>"small";
::ext
```

- `orf condition:` is the else-if form.
- `else:` is optional.
- One `::ext` closes the whole chain.
- `match`/`case` is available for pattern-style branching; see [[Match]].

## Loops

```csy
for i in thru 5:          # 0, 1, 2, 3, 4
    bc::out>i;
::ext

for i in thru 2, 5:       # 2, 3, 4
    bc::out>i;
::ext

for i in thru 10, 0, -3:  # 10, 7, 4, 1
    bc::out>i;
::ext
```

`thru a, b` excludes `b`. The step may be negative but never zero.

```csy
for x in items:           # vector, packed array, string chars, or dict keys
    bc::out>x;
::ext

for i, name in bc::enumerate(names):
    bc::out>f"{i}: {name}";
::ext

for a, b in [[1, 2], [3, 4]]:
    bc::out>a + b;
::ext
```

```csy
i = 0;
while i < 3:
    i += 1;
::ext
```

## Loop control

```csy
for i in thru 10:
    if i % 2 == 0:
        skip;             # continue
    ::ext
    if i == 7:
        stop;             # break
    ::ext
    bc::out>i;
::ext
```

`skip` and `stop` also work inside [[16 - Error Handling|try/catch]].

## Conditional expressions

```csy
label = "big" if n > 10 else "small";
label = n > 10 ? "big" : "small";
sign = -1 if x < 0 else (1 if x > 0 else 0);
```

Only the chosen branch is evaluated. The `value if test else other` form needs the `if` on the same line as the value; a newline there is usually reported as a missing `;`.

> [!warning] After `>` or inside `f"{...}"`, parenthesize conditional expressions so the `:` is not read as a format spec. See [[F-Strings and Formatting]].

## Troubleshooting cue

- Missing `::ext` often surfaces as an error on the *next* line.
- A loop that never ends usually has a `skip` before its counter update.
- Reading a variable before its first loop iteration is a warning; initialize it first.

## Next

Continue with [[04 - Functions]], then [[05 - Classes]].
