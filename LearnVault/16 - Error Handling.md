---
title: 16 - Error Handling
aliases: [Error Handling, try catch, Exceptions]
tags: [language, errors, reference]
verified: 2026-11-29
---

# 16 - Error Handling

CSy uses `try`/`catch` for **runtime** errors. Compile errors cannot be caught.

## Raise

```csy
bc::raise("error message");
```

Runtime errors include file, line and function context, for example:

```text
vector index 9 out of bounds (size 3) (in function 'f', line 4)
```

## try / catch

```csy
#inc basic as bc;

try:
    bc::raise("boom");
catch e:
    bc::out>"caught: " + e;   # caught: boom
::ext
```

- One `::ext` closes the whole `try ... catch ...` statement.
- `catch` needs a name: `catch e:`.
- `try` without `catch` is a syntax error.
- Works inside functions, loops and nested `try` blocks.
- `skip` and `stop` still work inside `try`/`catch`.
- Re-raising from a `catch` is caught by an outer `try`.

## Example: file fallback

```csy
try:
    content = bc::read_file("data.txt");
    if content == none:
        bc::raise("file not found");
    ::ext
catch e:
    bc::out>"Error: " + e;
    content = "default data";
::ext
```

Remember that `bc::read_file` returns `none` for a missing file; a directory produces an error.

## Example: division guard

```csy
try:
    result = x / y;
catch e:
    bc::out>"Division error: " + e;
    result = 0;
::ext
```

## Assertions

```csy
bc::assert(x > 0);
bc::assert(x > 0, "x must be positive");
```

Assertion failures are ordinary catchable runtime errors.

> [!warning] Compile-time problems (syntax, unknown names, wrong method defaults) are reported before execution and bypass `try`/`catch`. See [[Reading Diagnostics]] and [[04 - Functions]].

## Native code caveat

A runtime error inside a natively compiled function that writes an `f64_array`/`i64_array` may report the call-site line instead of the failing line. Run with `CSY_NO_NATIVE_JIT=1` to get the exact line; see [[Native JIT]].

## Troubleshooting cue

- `try` never catches → the failure is a compile error, not a runtime error.
- `caught:` message missing context → check whether the function was JIT-compiled.
- Missing `::ext` → the error often appears after the `catch` block.

## Next

Continue with [[17 - Compiler Usage]] and [[20 - Common Errors]].
