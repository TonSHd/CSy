---
title: 06 - Module Imports
aliases: [Module Imports, Imports, Built-in Modules, AI Operations]
tags: [language, modules, reference]
verified: 2026-11-29
---

# 06 - Module Imports

Import a namespace with `#inc name as alias;` (or `#inc tui;` when the module name is the namespace). The import installs the documented alias and enables compile-time member checks; the underlying builtins are registered globally in the VM, so internal names such as `path_join` can also be reached bare or through `bc::`. Use the imported form for checked, readable code. See [[Compiler Internals]].

## Built-in modules

| Import | Namespace | Purpose | Detail |
|---|---|---|---|
| `#inc basic as bc;` | `bc::` | Core language, math, strings, files | [[12 - Built-in Functions]] |
| `#inc ai as ai;` | `ai::` | Dense ops, tensors, trainers, models | [[13 - AI Operations - Basics]] |
| `#inc path as path;` | `path::` | Path join/split/normalize | [[File Operations]] |
| `#inc fs as fs;` | `fs::` | Filesystem listing and mutation | [[File Operations]] |
| `#inc process as proc;` | `proc::` | Direct external commands | [[Process and Shell]] |
| `#inc shell as sh;` | `sh::` | Bash scripts and interactive shell | [[Process and Shell]] |
| `#inc tui;` | `tui::` | Terminal control and colour | [[TUI Module]] |
| `#inc data as df;` | `df::` | Tables, statistics, charts | [[Data Analysis]] |

```csy
#inc basic as bc;
#inc ai as ai;
#inc path as path;
#inc fs as fs;
#inc process as proc;
#inc shell as sh;
#inc tui;
#inc data as df;
```

`#inc nvidia as nv;` and `#inc cuda as nv;` still work but are deprecated; see [[19 - Deprecated Features]].

## Using aliases

```csy
using bc::out as o;
using bc::len as ln;
using bc::sqrt as sq;
using ai::dense as dense;

o>ln([1, 2, 3]);                  # 3
bc::out>bc::map(sq, [4.0, 9.0]);
```

- Only `module::member` targets are installed: `using bc::len as ln;`. A bare `using len as ln;` warns and `ln` stays unknown.
- The target is checked on the `using` line, so typos are compile errors.
- A parameter or local with the same name hides the alias.
- Aliases are compile-time only; `sq(x)` is checked as `bc::sqrt(x)` and can still be native.
- Common builtins (`len`, `sqrt`, `range`, `isnan`) also work **bare without a `using` line**, but a bare `using` target does not create a new alias.

Directives can be renamed per file:

```csy
using #inc as import;
import basic as bc;
bc::out>"ok";
```

See [[Using Aliasing]].

## Multi-file projects

`#connect "file.csy";` shares declarations under a namespace. See [[14 - Projects and Modules]].

> [!warning] Module names are not values. `x = bc;` is an error; use `bc::len(v)` or an alias.

## Troubleshooting cue

- `module 'basic' has no member 'x'` → check spelling and that the module is imported.
- `unknown name 'bc'` → add `#inc basic as bc;`.
- `using` warning about an unsupported builtin target → write `using module::member as name;`, not `using name as alias;`. Directive renames are separate; see [[Using Aliasing]].
- External command approval prompts are compile-time; see [[Process and Shell]].

## Next

Continue with [[07 - Operators]], or go deeper into [[Using Aliasing]].
