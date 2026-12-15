---
title: 17 - Compiler Usage
aliases: [Compiler Usage, csyc, CLI]
tags: [tooling, compiler, reference]
verified: 2026-11-29
---

# 17 - Compiler Usage

## Basic commands

```bash
csyc main.csy                         # compile and run
csyc build main.csy -o program.cso    # build object
csyc run program.cso                  # run object
csyc project.csp                      # build and run project
csyc build                            # build ./project.csp
```

`csyc run file.cso` is supported. A `.cso` is not a source/project input and cannot be `#connect`ed; see [[14 - Projects and Modules]].

### Run-object freshness

`csyc run artifact.cso` checks freshness at the original build path.

- Objects from the current compiler record the build inputs. A change to a
  recorded source or connected dependency triggers a rebuild with those inputs.
- For a missing or older object, the compiler can discover its inputs from
  `artifact.csy` or a `project.csp` that produces that output.
- A rebuild reports source errors before attempting to run. A deployed object
  can also run by itself in a different directory.

A rebuild can renew external-command approval prompts; see [[Process and Shell]].

## Build options

```bash
csyc build --verbose
csyc build --log build.log
csyc build --memory-limit 1024        # MiB
csyc build --threads 4
csyc build --no-native
csyc build --legacy-object
csyc run output.cso --no-native
csyc build --exe -o app
csyc build main.csy --native-exe -o app
csyc build -o output.cso
csyc build chat.csy --embed-model models/qwen35-4b-q8.csyq -o chat
csyc script.csy --explain-native       # why a function stayed interpreted
csyc tune                              # tune AI kernels for this CPU
```

`--legacy-object` writes the earlier container format without a checksum or
recorded build invocation. Add `--no-native` when sending bytecode to a runtime
that predates the current native ABI.

Replacing an existing output is accepted only when it starts with `CSYCO` (a `.cso`) or ELF magic. Other binaries are refused.

`--native-exe` is experimental and restricted: build-only, source-only, requires `-o`, incompatible with `--exe` and `--no-native`, and cannot be combined with program arguments.

## Run options

```bash
csyc run program.cso --run-threads 4
csyc run program.cso --run-threads auto
csyc script.csy -- arg1 arg2
csyc run program.cso -- input.txt --verbose
./program input.txt --verbose
```

Arguments after `--` are available through `bc::args()`; see [[12 - Built-in Functions]]. `--run-threads` accepts a number or `auto`.

## Projects and names

```bash
csyc init myapp
cd myapp
csyc build project.csp
csyc run src/main.cso
```

Use `explain` from a project with a symbol named `double` in `src/lib/math.csy`.

```bash
csyc explain double --path src/lib/math.csy
csyc explain --path FILE.csy
csyc explain
```

See [[14 - Projects and Modules]].

## Installation and diagnostics

```bash
csyc doctor [--prefix DIR]
csyc install --dry-run
csyc install [--force] [--prefix=DIR] [--yes] [--no-deps] [--no-tune]
csyc tune [--quick] [--file PATH]
csyc --version
```

- Installation is **Linux-only**.
- `install` auto-tunes unless `--no-tune` is passed.
- `doctor` accepts an optional prefix.
- If an older `csyc` sits earlier on `PATH`, `install`/`doctor` report which binary runs and the exact removal command; run `hash -r` or open a new terminal afterwards. For a CMake build, copy `ccm_table.bin` beside `build/csyc` before installing if you want CCM.

Compare `csyc --version` with the repository’s `VERSION` and use
`command -v csyc` to see which file your shell runs. The source builds and
install commands are in [[Compiler Internals]].

## Cooler Compiler (CCM)

```bash
csyc enable ccm
csyc disable ccm
csyc wipe --ccm-mem [--yes]
```

- Base diagnostics are already rewritten by `voice_message()` into casual, fix-bearing text. CCM adds a **separate** table-driven voice line.
- The extra line and the missing-table note appear only when stderr is a terminal; they are silent in scripts, pipes and CI.
- `csyc init` tries to copy `ccm_table.bin`; if no default table is found, it prints a note on a terminal and creates no table.
- `wipe --ccm-mem` prompts only when memory exists. Non-TTY input is refused unless `--yes` is given, and both `y` and `Y` count as yes.
- CCM memory stores **hashed** absolute paths and content fingerprints, not raw path strings.
- The generated `.gitignore` covers `*.cso`, `ccm_mem.bin` and `ccm_mem.lock`; `csyconf.json` is not ignored.

## Environment variables

### User-facing and troubleshooting switches

| Variable | Meaning |
|---|---|
| `CSYC_MEMORY_LIMIT_MB=2048` | Memory limit |
| `CSYC_THREADS=1..256` | Numeric thread count; `auto` is ignored here |
| `CSY_PROFILE=1` | Profile compiler phases |
| `CSY_MEM_TRACE=1` | Memory trace |
| `CSY_JIT_DEBUG=1` | Debug native JIT |
| `CSY_NO_NATIVE_JIT=1` | Disable JIT; exact native error lines |
| `CSY_NATIVE_BACKEND=c\|x64` | Native backend |
| `CSY_JIT_CACHE_DIR=/path` | JIT cache directory |
| `CSY_JIT_CACHE_SALT=text` | Cache key salt |
| `CSY_NATIVE_STATS=1` | Print compiled variants and call counts |
| `CSY_JIT_STRICT_TYPES=1` | Documented upstream but **not implemented** in this source; do not rely on it |
| `CSY_AUTO_CUDA_SETUP=1` | Opt in to CUDA auto-setup (there is no `CSY_NO_AUTO_CUDA` switch) |
| `CSY_ALLOW_CWD_LIBS=1` | Allow libraries from the current directory |
| `NO_COLOR` / `TERM=dumb` | Suppress CCM color |
| `CSYC_DATA_DIR=/path` | Override the default `ccm_table.bin` search directory |
| `XDG_CACHE_HOME=/path` | Choose the default AI tuning cache location |
| `CSY_AI_CUDA_LIBRARY=/path` | Explicit CUDA library path |
| `CSY_CUDA_DEBUG=1` | CUDA/NVML load diagnostics |
| `CSY_LLM_PROFILE=1` | CUDA event timing for language-model work |
| `CSYC_OS_RELEASE`, `CSYC_OS_KIND` | Override OS detection used by install/doctor |

Default thread count is `min(hardware_threads, 8)` with a memory adjustment. `--threads auto` is the supported way to request auto. More JIT variables are in [[Native JIT]]; AI variables are in [[13 - AI Operations - Basics]].

### Internal and debug-only switches

These are source-level diagnostics, not stable user APIs:

| Variable | Meaning |
|---|---|
| `CSY_PROFILE_ALLOC=1` | Profile allocations |
| `CSY_X64_DUMP=path` | Dump generated x64 code |
| `CSY_NO_LOOP_OUTLINE=1` | Disable native loop outlining |
| `CSY_NO_VECTOR_LOOPS=1` | Disable vectorized native loops |

## Troubleshooting cue

- `--deep` warning → still accepted as a token/AST/bytecode dump; use `--verbose` for the build log; see [[19 - Deprecated Features]].
- Build fails before running → read [[Reading Diagnostics]] and [[Limits and Caps]].
- Program cannot see arguments → put `--` before them.
- CCM is silent in logs → expected; extra voice lines are TTY-only.

## Next

Continue with [[Reading Diagnostics]], [[Known Quirks]], and [[18 - Reserved Keywords]].
