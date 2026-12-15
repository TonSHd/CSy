---
title: 12 - Built-in Functions
aliases: [Built-in Functions, basic module, bc functions]
tags: [builtins, reference, language]
verified: 2026-11-29
---

# 12 - Built-in Functions (`bc::`)

The `basic` module is the core builtin namespace. Import it with `#inc basic as bc;`.

## Output and input

```csy
bc::out>value;
using bc::out as o;
o>"x=">x>", half=">(x / 2.0);  # x=5, half=2.5

bc::write("no newline", " here");
bc::flush();
bc::err("warning: ", x);

input = bc::input("prompt> ");   # line from stdin, none at EOF
bc::read_stdin();                # all stdin as a string
```

> [!warning] A bare `>` starts the next printed item. Wrap `>`, `in`, conditionals and lambdas in parentheses. See [[15 - Special Syntax]].

## Types and conversion

```csy
bc::str(42);          # "42"
bc::int("123");       # 123; spaces and sign allowed
bc::float("3.5e2");   # 350.0
bc::float("inf");     # infinity
bc::typeof(42);       # "int"
bc::typeof("x");      # "str", not "string"
```

Full set from `bc::typeof`: `str`, `int`, `float`, `bool`, `none`, `vec`, `dict`. See [[Type Coercion and Display]].

> [!warning] `bc::float` casts an int directly to `double`; integers above 2^53 may lose precision. `9007199254740993` becomes `9.007199254740992e+15`. Use `bc::i64_array` when exact 64-bit integers matter; see [[11 - Packed Arrays]].

## Random and math

```csy
bc::seed(42);
bc::random();         # float in [0, 1)
bc::random(5);        # float in [0, 5)
bc::random(-1, 1);    # float; reversed bounds are swapped
bc::randint();        # 0
bc::randint(10);      # integer in [0, 10]
bc::randint(1, 10);   # integer in [1, 10]; reversed bounds are an error
```

Random sampling helpers:

```csy
bc::normal();             # standard normal sample
bc::normal(10, 2);        # mean 10, standard deviation 2
bc::choice([1, 2, 3]);    # one element; empty input is an error
bc::sample([1, 2, 3], 2); # two distinct elements in random order
```

`bc::seed` makes `random`, `randint`, `normal`, `choice` and `sample` repeatable. `sample` needs a count from zero through the input length; `normal` rejects a negative standard deviation. Math, activations, statistics and vectorized helpers are in [[Math Functions]].

## Collection and utility

```csy
bc::len(v);              # vector/string/container length
bc::at(v, i);            # same as v[i]
bc::contains(v, x);      # element/substring/key test
bc::has(d, key);         # dict key test
bc::get(d, key, default);
bc::keys(d); bc::values(d); bc::items(d);
bc::dict_merge(d1, d2);
bc::sort(v); bc::reverse(v); bc::shuffle(v);  # return new values
bc::copy(v);
bc::join(["a", "b"], "-");
bc::args();              # program arguments after --
```

Collection details: [[09 - Vector Operations]], [[10 - Dictionaries]], [[Slices and Unpacking]].

`bc::copy` deep-copies vectors, dictionaries and both packed array types. See [[11 - Packed Arrays]].

## Files and environment

```csy
bc::read_file(path);          # string, or none when missing
bc::write_file(path, content);
bc::file_exists(path);
bc::cwd(); bc::chdir("data");
bc::getenv("HOME"); bc::setenv("MODE", "fast");
bc::file_size("data.bin");
bc::rename_file("a.txt", "b.txt");
bc::copy_file("a.txt", "b.txt");
bc::exit(0);                  # optional; bc::exit() exits 0
```

More in [[File Operations]], [[Process and Shell]] and [[Datasets - JSON and CSV]].

## Hashing, encoding, regex, time

```csy
bc::sha256("abc"); bc::md5("abc");
bc::base64_encode("hello!"); bc::base64_decode("aGVsbG8h");
bc::hex_encode("hi"); bc::hex_decode("6869");
bc::uuid4();
bc::time(); bc::time_ns();    # monotonic seconds / nanoseconds
```

See [[Hashing, Regex and Time]].

## Errors and assertions

```csy
bc::raise("error message");
bc::assert(x > 0);
bc::assert(x > 0, "x must be positive");
```

Both produce ordinary catchable runtime errors; see [[16 - Error Handling]].

## Additional builtins by domain

| Need | Note |
|---|---|
| Strings, formatting | [[08 - String Operations]], [[F-Strings and Formatting]] |
| Numeric functions | [[Math Functions]] |
| Functional operations | [[Functional Operations]] |
| Packed arrays | [[11 - Packed Arrays]] |
| Files, paths, directories | [[File Operations]] |
| TUI | [[TUI Module]] |
| Datasets | [[Datasets - JSON and CSV]], [[Datasets - Parquet and Binary]] |

## Troubleshooting cue

- `module 'basic' has no member 'x'` → misspelling or member belongs to another module.
- `bc::min`/`bc::max` is `nan` → one input is `nan`.
- Missing file returns `none` from `bc::read_file`; `bc::read_file` on a directory is an error.

## Next

Continue with [[13 - AI Operations - Basics]] or [[Reading Diagnostics]].
