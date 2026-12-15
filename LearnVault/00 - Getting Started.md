---
title: 00 - Getting Started
aliases: [Getting Started, CSy Basics, First Program]
tags: [language, beginner, study]
verified: 2026-12-15
---

# 00 - Getting Started

CSy is a compiled language for numerical programs, datasets, and AI. Its
compiler runs on Linux. Build it from the repository root with `make` and
check it with `./csyc --version`. A CMake build puts the compiler in
`build/csyc`. The examples below use a Make build.

## File extensions

| Extension | Meaning |
|---|---|
| `.csy` | Source file |
| `.csp` | Project configuration (TOML-like) |
| `.cso` | Compiled bytecode object |
| `.csyf64` | Binary packed `f64_array` checkpoint |

## Your first program

Save this as `main.csy` in the repository root.

```csy
#inc basic as bc;
bc::out>"Hello, CSy!";

result = 10 + 5;
bc::out>result;
```

`#inc basic as bc;` gives the basic module the name `bc`.
`bc::out>value;` prints the value and a newline. The first line of output
is `Hello, CSy!` and the second is `15`.

## Run it

```bash
./csyc main.csy                         # compile and run
./csyc build main.csy                    # build main.cso
./csyc run main.cso                      # run the object
```

> [!warning] `csyc build -o PATH` needs the parent directory of `PATH` to exist. Status lines such as `[csy] running ...` go to stderr, not stdout.

## Mental model

- Statements end with `;`.
- A block starts with `:` and ends with `::ext`. Indent it for readability.
- Values carry their [[01 - Data Types|types]] at runtime. A variable can hold values of different types over its lifetime.
- Import a module with `#inc` before using its qualified names.

## Troubleshooting cue

If a program prints too much or too little, inspect every `>` in a print chain first: a bare `>` always starts another printed item. If a name is unknown, check the `#inc` line and namespace (`bc::`, `ai::`, `df::`).

## Next

Continue with [[01 - Data Types]], then [[02 - Variables]]. For a compact full program, see [[Complete Example]].
