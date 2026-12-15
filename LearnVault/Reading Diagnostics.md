---
title: Reading Diagnostics
aliases: [Compiler Messages, Build Log, Error Layout]
tags: [compiler, troubleshooting]
verified: 2026-11-29
---

# Reading Diagnostics

Diagnostics produced by the compiler's `DiagBag` have this layout:

```text
  main.csy:4:5  error
  ----------------------------------------
  'x' is being read before it has a value, that can't work

  3 | y = 5;
  4 | x = x + 1;
    |     ^
  5 | say>x;

  fix: give 'x' a value on an earlier line, like x = 0;
```

- First line: file, line, column, kind (`error`/`warning`).
- One-line message after the dashed rule, already rewritten into casual, fix-bearing text by `voice_message()`.
- Source excerpt shows the line before and after. Source text is truncated at **400 characters** and the underline is capped at **40 characters**.
- `fix:` is printed only when nonempty and is best-effort; `hint:` may add a close spelling.
- Runtime errors inside functions end with `how it got here, newest first:` and list callers with line numbers.

> [!warning] Not every failure uses this layout. External-command approval failures, for example, are plain `error: ...` / `warning: ...` lines. Use [[Process and Shell]] for those.

## Counts and CCM

- Each `DiagBag` caps at **100 errors** and **200 warnings**. A build creates separate bags per file/stage, so the console may show more than those totals overall.
- Enabling CCM adds a separate table-driven voice line, but only on a terminal. In scripts, pipes and CI it is silent. See [[17 - Compiler Usage]].

## Build log

```bash
csyc build --log build.log
```

Writes a plain-text record: each stage with elapsed time, current and peak memory, every diagnostic with fix and call chain, plus whether the program ran and how it ended. It is written line by line, so a failed or crashed build leaves the log up to that point. On failure the last console line is the log path.

> [!warning] The log path may not end in `.csy` and may not replace a non-regular file.

If the failure names a compiler stage, [[Compiler Internals]] maps that stage to the responsible source area.

## Common first lines

| First line | Meaning |
|---|---|
| `error: couldn't make sense of 'file.csy'` | Parser gave up; look for the nested diagnostic with the real cause |
| `warning` plus `[csy] running ...` | Compilation succeeded with warnings; program ran |
| `runtime error:` with location | Program started but failed; catchable with `try`/`catch` |
| `this call can run an external command, including commands that modify or delete data or change system state` | `process`/`shell` call site needs 1/2/3 choice |

## Related

- [[16 - Error Handling]]
- [[17 - Compiler Usage]]
- [[MOC - Troubleshooting]]
- [[Known Quirks]]
