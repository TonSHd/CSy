---
title: Known Quirks
aliases: [Quirks, Syntax Traps]
tags: [troubleshooting, reference]
verified: 2026-12-06
---

# Known Quirks

Behaviors that are easy to trip over. Each has a workaround; see [[MOC - Troubleshooting]] for symptom-based lookup.

## Printing and parsing

- A bare `>` after `bc::out` (or an alias) **starts the next printed item**. Wrap `>`, comparisons with words, `in`, conditional expressions and lambdas in parentheses:

  ```csy
  o>(x > 4);              # correct
  o>x > 4;                # wrong: prints x, then parses > 4
  o>(x in v);
  o>(a if c else b);
  o>(x => x + 1);
  ```

  Arithmetic (`+ - * / %`) is safe without parentheses. See [[15 - Special Syntax]].
- A conditional expression `f(x) if c else y` needs the `if` on the same line as the value. A missing `;` before a new `if` statement on the next line is reported as a missing `;`.
- After `>` or inside `f"{...}"`, a bare `:` starts a format spec, so parenthesize conditionals and lambdas. See [[F-Strings and Formatting]].
- `d.name` still works for string keys but emits a deprecation warning; prefer `d::name` or `d["name"]`. See [[10 - Dictionaries]].
- `#*` opens a block comment when followed by any whitespace (space, tab, CR, form feed or newline), because the lexer uses `isspace`. A `#*` immediately before EOF is not an opener. See [[15 - Special Syntax]].
- A connected namespace call such as `math::double(1, 2)` does **not** get semantic arity checking. The linker only warns, and the VM raises the real arity error at run time; see [[14 - Projects and Modules]].

## Syntax not supported

- Slice steps: `v[::2]` and `v[a:b:c]` are errors. See [[Slices and Unpacking]].
- Compound `//=` and `|=` (and other bitwise compounds) are parse errors.
- A bare builtin alias such as `using len as ln;` is **not** bound. Use `using module::member as name;` for builtin members. Directive renames such as `using #inc as import;` are supported; see [[06 - Module Imports]] and [[Using Aliasing]].
- Starred unpacking `a, *rest = v` is not supported.
- In `a, b = v`, extra vector items are silently ignored; too few items is an index error.
- Class methods cannot have default values, `*rest` or keyword arguments. Constructors can use keyword arguments. See [[04 - Functions]].

## Collections and values

- Assigning a vector, dict, `f64_array` or `i64_array` does **not** copy it. `b = a; b[0] = 5;` also changes `a`. `bc::copy(a)` gives vectors, dicts and packed arrays independent storage.
- `bc::reverse`, `bc::sort` and `bc::shuffle` return **new** values; they do not mutate the argument. Assign the result: `v = bc::sort(v);`.
- Vector `+` is elementwise numeric addition, not concatenation. Use `bc::concat(a, b)` to join vectors. See [[Numbers and Literals]].
- String repetition works: `"a" * 3` is `"aaa"`; `bc::repeat("a", 3)` is the named form. See [[08 - String Operations]].
- `==` and `!=` compare vectors, dicts and packed arrays by contents, to any depth. A vector containing itself cannot be compared.
- `bc::typeof("x")` is `"str"`, not `"string"`. The full set is `str`, `int`, `float`, `bool`, `none`, `vec`, `dict`.
- `NaN` is never equal to anything, including itself. Test with `bc::isnan(x)` or `x != x`.
- `bc::min`/`bc::max` return `nan` if **any** value is `nan`, including the multi-number form. `bc::mean` of an empty collection is an error. `bc::sum` of ints is exact and errors on overflow.
- `bc::upper`/`bc::lower` only change ASCII letters.
- `bc::float("1e999")` is an error; `bc::float("inf")` gives infinity. `1.0 / 0.0` is a runtime error, not infinity. Int→float is a direct `double` cast, so `9007199254740993` becomes `9.007199254740992e+15`; use `bc::i64_array` for exact 64-bit integers.
- `bc::read_file` and `bc::read_lines` return `none` for a missing file; `bc::read_file` on a directory is an error.
- `bc::push` needs a vector. Packed arrays have fixed size.
- Counts and sizes (`bc::zeros`, `bc::ones`, `bc::eye`, `bc::seed`, `bc::randint`, `bc::repeat`) require whole numbers; negative sizes are rejected where documented.
- `bc::random` accepts 0, 1 or 2 bounds and swaps reversed bounds; `bc::randint` accepts 0, 1 or 2 bounds and errors on reversed bounds.
- `bc::clamp` requires three arguments. `bc::arange(start, stop)` defaults step to 1. `bc::exit()` exits with code 0.
- `bc::time` / `bc::time_ns` use a monotonic clock with an unspecified epoch; they are not Unix timestamps for `time_format` or `date_parts`.
- Regex matching is iterative with caps, not a guarantee against slow large inputs: 200,000 compiled steps, 20,000,000 matches and a 1 GiB replacement cap.

## Functions and native compilation

- A lambda or comprehension adds a small helper function. Inside another function it becomes a closure, and closures are never compiled natively. Keep hot numeric loops in plain functions. See [[Native JIT]].
- A function that writes a module variable stays interpreted.
- A local variable, parameter or loop variable named like a math builtin (for example `exp`) keeps `bc::exp(x)` interpreted; rename it if you need native code.
- Integer, float and mixed `%` can run natively. Numeric locals that change type can still require the interpreter; see [[Native JIT]].
- An otherwise-native function can call the interpreter for a single `bc::len(parameter)` expression, which lets it use the length of a string/vector/dict without losing native execution for its numeric work.
- Native numeric errors retain the failing source location and call stack, including errors after packed-array writes. `CSY_NO_NATIVE_JIT=1` lets you compare interpreter behavior.
- Native libraries are cached by generated C source, not by file path or line number. Moving or editing lines above a function reuses the cache; runtime line data comes from the `.cso`.

## Compiler and environment

- `csyc build -o PATH` requires the parent directory of `PATH` to exist.
- Status lines such as `[csy] running ...` go to stderr, so redirecting stdout captures only program output.
- Code after a top-level `rt` triggers the unreachable-code warning.
- A parameter or class field declared twice is a compile error.
- The Cooler Compiler adds its extra line only when output goes to a terminal; see [[17 - Compiler Usage]].
- `match`, `case` and `lambda` are only special in specific syntactic positions and can otherwise be variable names. See [[18 - Reserved Keywords]].

## Related

- [[MOC - Troubleshooting]]
- [[20 - Common Errors]]
