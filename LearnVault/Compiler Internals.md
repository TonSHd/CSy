---
title: Compiler Internals
aliases: [Compiler Source Map, Build Map]
tags: [tooling, compiler, internals, study]
verified: 2026-11-29
---

# Compiler Internals

Use this note when a build fails in a specific stage, when you want to know which source file implements a language feature, or when you need to build a compiler that matches the vault. CLI usage is in [[17 - Compiler Usage]]; diagnostic reading is in [[Reading Diagnostics]].

> [!tip] Source of truth
> Compare the selected compiler’s reported version with `VERSION` in the repository root. See [[17 - Compiler Usage]].

## Build from this checkout

```bash
make
./csyc --version
make check
cmake -S . -B build && cmake --build build -j8
./build/csyc --version
ctest --test-dir build --output-on-failure
```

Install with `make install PREFIX="$HOME/.local"` or
`cmake --install build --prefix "$HOME/.local"`. Both install the compiler,
man page and Cooler Compiler table.

- Make and CMake embed the contents of `VERSION` in the compiler.
- GMP is optional and enables `bc::pi_digits`. See [[Hashing, Regex and Time]].
- `make cuda` builds the optional NVIDIA plugin with `nvcc`.
- `packaging/csyc.1` is the installed man page. `scripts/` contains release checks, benchmarks, fixture tools and CUDA setup.

## The six build stages

`--verbose` prints progress on stderr; `--deep` dumps tokens, AST and bytecode on stdout. The stage labels below come from `src/main.cpp:1175`, `1203`, `1339`, `1367`, `1383–1384` and `1424`.

| Stage | What happens | Main source | Where to look on failure |
|---|---|---|---|
| 1 | Read sources, lex, parse, build AST | `src/lexer.cpp`, `src/parser.cpp`, `src/ast.hpp`, `src/ast_printer.cpp`, `src/main.cpp:1162–1176` | [[15 - Special Syntax]], [[01 - Data Types]], [[Reading Diagnostics]] |
| 2 | Confirm syntax, approve external process calls | `src/main.cpp:1191–1203`, `src/process.cpp` | [[Process and Shell]], [[MOC - Troubleshooting]] |
| 3 | Resolve names, `#connect`, namespaces, builtins, call arguments | `src/semantic.cpp`, `src/linker.cpp`, `src/explain.cpp`, `src/suggest.cpp`, `src/main.cpp:1298–1339` | [[06 - Module Imports]], [[14 - Projects and Modules]], [[12 - Built-in Functions]] |
| 4 | Generate one unified bytecode module | `src/codegen.cpp`, `src/ir.cpp`, `src/main.cpp:1343–1367` | [[Native JIT]], [[Limits and Caps]] |
| 5 | Analyse and compile native variants or AOT source | `src/native_jit.cpp`, `src/native_eligibility.inc`, `src/native_c_backend.inc`, `src/x64_backend.inc`, `src/native_cache.cpp`, `src/native_aot.cpp` | [[Native JIT]], [[Known Quirks]] |
| 6 | Write `.cso`, or a standalone executable | `src/object_file.cpp`, `src/main.cpp:1400–1424` | [[17 - Compiler Usage]], [[14 - Projects and Modules]] |

After stage 6 the VM runs the module (`src/main.cpp:1451–1462`; implementation in `src/vm.cpp` and `src/value.cpp`). Runtime failures therefore point back to expression/value behavior, not parser behavior.

## Source map by topic

| Area | Files | Vault note |
|---|---|---|
| Tokens, comments, print-chain parsing | `lexer.cpp`, `lexer.hpp` | [[15 - Special Syntax]], [[Known Quirks]] |
| Grammar, AST, expression forms | `parser.cpp`, `ast.hpp`, `ast_printer.cpp` | [[03 - Control Flow]], [[04 - Functions]], [[05 - Classes]] |
| Names, arity, aliases, builtin lookup | `semantic.cpp`, `builtins_*.cpp` | [[06 - Module Imports]], [[04 - Functions]] |
| Projects, `.csp`, `#connect`, source discovery | `project.cpp`, `linker.cpp`, `main.cpp` | [[14 - Projects and Modules]] |
| Bytecode and object files | `codegen.cpp`, `ir.cpp`, `object_file.cpp` | [[Native JIT]], [[17 - Compiler Usage]] |
| Runtime values and VM | `vm.cpp`, `value.cpp`, `vm.hpp`, `value.hpp` | [[01 - Data Types]], [[Type Coercion and Display]] |
| Diagnostics, suggestions, CCM voice | `diagnostic.cpp`, `suggest.cpp`, `voice.cpp`, `ccm.cpp`, `ccm_table.bin` | [[Reading Diagnostics]], [[17 - Compiler Usage]] |
| Memory and thread budgets | `resource.cpp`, `resource.hpp` | [[Limits and Caps]], [[17 - Compiler Usage]] |
| Files, CSV, JSON, Parquet, datasets | `builtins_std.cpp`, `builtins_data.cpp`, `csv.cpp`, `parquet.cpp`, `json.cpp`, `dataset.cpp` | [[File Operations]], [[Datasets - JSON and CSV]], [[Datasets - Parquet and Binary]] |
| Process/shell, TUI, regex, time | `process.cpp`, `tui.cpp`, `regex_engine.cpp`, `builtins_ext.cpp`, `pi.cpp` | [[Process and Shell]], [[TUI Module]], [[Hashing, Regex and Time]] |
| AI, tensors, models, LLM, CUDA | `ai_*.cpp`, `llm_*.cpp`, `gpu_nvidia.cpp`, `ai_cuda_runtime.cu` | [[13 - AI Operations - Basics]], [[AI - Neural Layers]], [[AI - GPU Training]], [[AI - Language Models]] |

## Bytecode and quickening

`src/ir.hpp:12–62` defines the bytecode opcodes; `src/ir.hpp:64–69` adds source line/column to each instruction. An `IRModule` (`src/ir.hpp:126–152`) holds functions, constant pools, globals, builtin names, native source/library text and native site rows.

Before execution, `quicken()` in `src/vm.cpp:1204–1306` builds a parallel `qcode` stream. It fuses common patterns such as binary operations followed by a store or conditional jump, direct function calls, local returns and counted loops, and assigns hidden constant slots. The `Q_*` opcodes in `src/ir.hpp:53–61` are this optimized form. `--deep` dumps the unquickened token/AST/bytecode view; see [[17 - Compiler Usage]].

## Runtime values and frames

`Value` in `src/value.hpp:23–85` carries a type tag and a union. Strings, vectors, dicts, packed arrays and functions live behind non-atomic reference-counted storage, which is why plain assignment aliases heap values. Use `bc::copy` where an independent value is needed; see [[Using Aliasing]] and [[09 - Vector Operations]].

The VM keeps a frame stack with locals, upvalues and call depth (`src/vm.cpp:103–110`, `1318–1333`). Runtime limits and hidden constants are initialized with the VM; see [[Limits and Caps]] and [[16 - Error Handling]].

## Native variants

`src/ir.hpp:71–101` defines the native ABI: `NativeArg`, `NativeRet`, `NativeEntry` and `NativeVariant`. A variant records its signature, opaque mask, global indices, return tags and call count; a fallback callback returns work to the interpreter. This is the runtime counterpart of the eligibility rules in [[Native JIT]].

## `.cso` and standalone artifact layout

`src/object_file.cpp:19–31` defines the `.cso` magic (`CSYCO` + version bytes), maximum object/write sizes, and tags for native blobs, unit records and site rows. Versions 1–4 are recognized. Writes use a bounded temporary file and atomic replace, so an interrupted save should not leave a half object; see [[14 - Projects and Modules]].

`src/exe_layout.hpp:7–10` defines separate magic values for standalone executables and embedded models, plus model alignment and trailer size. `--exe` and `--embed-model` produce those layouts rather than a `.cso`; see [[17 - Compiler Usage]].

## Debugging by stage

1. **Parser/lexer message** - reduce to one line and check [[15 - Special Syntax]] and [[Known Quirks]].
2. **Unknown name or member** - check module imports and builtin registration in [[06 - Module Imports]] and [[12 - Built-in Functions]].
3. **Connection/private-name message** - check the allowlist in [[14 - Projects and Modules]].
4. **Codegen or native message** - run `csyc script.csy --explain-native`; read [[Native JIT]].
5. **Runtime message with source location** - check value/type rules in [[Type Coercion and Display]] and [[16 - Error Handling]].
6. **Build budget or hang** - check [[Limits and Caps]] and `CSYC_MEMORY_LIMIT_MB` / `CSYC_THREADS` in [[17 - Compiler Usage]].

For canonical code that exercises each area, see [[Local Examples Map]]. For the compiler source map, use this note.

## Next

Return to [[MOC - Study Path]] or open [[Local Examples Map]] for real programs from the source tree.
