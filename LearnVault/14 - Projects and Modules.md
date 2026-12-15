---
title: 14 - Projects and Modules
aliases: [Projects and Modules, Projects, .csp]
tags: [tooling, modules, reference]
verified: 2026-11-29
---

# 14 - Projects and Modules

A project builds several `.csy` files into one `.cso`.

## Quick start

```bash
csyc init myapp
cd myapp
csyc build
csyc run src/main.cso
```

`csyc init` creates `project.csp`, `src/main.csy` and `.gitignore`, and tries to copy `ccm_table.bin`; if no default table is found, it prints a note on a terminal and creates no table. The generated `.gitignore` covers `*.cso`, `ccm_mem.bin` and `ccm_mem.lock`; `csyconf.json` is not ignored.

## Project file

```toml
entry = "src/main.csy"
sources = []
output = "build/app.cso"
```

- `entry` and `sources` are relative to the `.csp` file.
- Files reached through `#connect` are found automatically.
- `sources` runs top-level code but does not expose names without `#connect`.
- Run `mkdir -p build` before building a project with the `output` shown above.
- Output may not be a source file or end in `.csy`; replacing an existing output is allowed only for a `.cso` (`CSYCO` magic) or an ELF executable.
- A `.cso` is not a source/project input and cannot be `#connect`ed, but `csyc run file.cso` and `csyc file.cso --explain-native` accept it.

## Connecting files

```csy
#connect "math.csy";                       # namespace "math"
#connect "scripts/math.csy";               # still "math"
#connect "../shared/tools.csy" as t;       # custom namespace
#connect "math.csy" as m { double; answer; } # allowlist
```

- Namespace defaults to the filename without extension.
- Without braces, all top-level declarations are shared.
- With braces, only listed names are shared.
- Names starting with `_` are private and never shared.
- Paths are relative to the file containing `#connect`.
- Use `namespace::name` at the call site.

## Example layout

```text
myapp/
  project.csp
  src/
    main.csy
    lib/
      math.csy
      report.csy
```

```csy
# src/lib/math.csy
answer = 42;
func double(x):
    rt x * 2;
::ext
func _helper(x):
    rt x * 10;
::ext
func triple(x):
    rt _helper(x) / 10 * 3;
::ext
```

```csy
# src/lib/report.csy
#inc basic as bc;
#connect "math.csy";
func show(x):
    bc::out>math::double(x);
::ext
```

```csy
# src/main.csy
#inc basic as bc;
#connect "lib/math.csy";
#connect "lib/report.csy";

bc::out>math::answer;
report::show(21);
bc::out>math::triple(5);   # 42, 42, 15
```

Run `csyc build` inside `myapp`, then `csyc run build/app.cso` if you set the
example’s `output`. With the configuration from `csyc init`, run
`csyc run src/main.cso`.

## `#explain`

```csy
#explain double > "returns x times two" ref(answer);
#explain answer > "the number everything starts from";
```

```bash
csyc explain double --path src/lib/math.csy
csyc explain --path src/lib/math.csy
csyc explain                 # in a project folder
```

## Directives

```csy
#inc basic as bc;
#connect "file.csy";
#explain name > "text" ref(a, ns::b);
using #inc as import;
```

See [[06 - Module Imports]] and [[Using Aliasing]].

## Troubleshooting cue

| Message | Cause | Fix |
|---|---|---|
| `unknown name 'double'` | Connected name used without namespace | `math::double` |
| `'dubel' is not exposed` | Misspelled or not in allowlist | Fix spelling or export |
| `'_helper' is private` | Name starts with `_` | Rename without `_` |
| `#connect expects .csy` | Connected a compiled/non-source path | Connect the `.csy` file |
| `cannot be used as namespace` | Filename not an identifier | Add `as name` |
| `connection cycle detected` | Circular connections | Move shared code to a third file |

Build flags and logs are in [[17 - Compiler Usage]].

## Next

Continue with [[17 - Compiler Usage]] and [[Reading Diagnostics]].
