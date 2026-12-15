# CSy

CSy is an experimental, open source compiled language for AI and numerical programs. It combines concise syntax with explicit control over model architecture and packed numeric data. Programs run through a bytecode VM; eligible numeric code can run natively. The long-term goal is to make common AI work easier to write without requiring a framework.

The compiler and runtime are written in C++.

## Build from source

```bash
make
```

or

```bash
cmake -S . -B build && cmake --build build -j8
```

Run `./csyc --version` after building with Make, or `./build/csyc --version`
after building with CMake.

Install a source build with `make install PREFIX="$HOME/.local"` or
`cmake --install build --prefix "$HOME/.local"`. Both install the compiler, man
page and Cooler Compiler table. Put the prefix’s `bin` directory on your PATH
to run the installed `csyc` by name.

## Quick start

```bash
csyc init myapp
cd myapp
csyc build
csyc run src/main.cso
```

`csyc init` makes `project.csp`, `src/main.csy` and a `.gitignore`. A single file
also works without a project: `csyc hello.csy`.

Statements end with `;`. A missing one is only a warning, but write it.

```
#inc basic as bc;

using bc::out as say;

say>"hello";
```

`csyc build` reads `project.csp` in the current directory. Pass a different
`.csp` path to select another project. If its `output` is omitted, the build
writes a `.cso` beside the entry source. A source build without `-o` also writes
a same-basename `.cso`. Create the parent directory before supplying a custom
output path. At the original build path, `csyc run name.cso` checks the recorded project
inputs and connected files. It rebuilds when those inputs change and reports any
build error. A deployed object can run on its own without the sources.

## What CSy includes

- `#explain` notes on functions and variables, available through `csyc explain`
- compile-time aliases with `using`, including aliases for imported names and directives
- packed numeric arrays and AI operations for training and inference
- a bytecode VM with optional native compilation for eligible numeric code
- classes with inheritance: `class Dog(name) extends Animal(name):`
- error handling with `try` and `catch e:`
- several files in one program with `#connect "lib/math.csy";`
- loading and saving AI datasets: JSON, JSONL, Parquet, CSV, `.bin` tensors and text files (`bc::load_dataset`, `bc::save_dataset`)
- the Cooler Compiler, which stays off until you run `csyc enable ccm`

Learn CSy in [LearnVault](LearnVault/README.md). Start with the [study path](LearnVault/MOC%20-%20Study%20Path.md), or use the [quick reference](LearnVault/Quick%20Reference.md) when you need a reminder. Syntax details and new features belong in LearnVault.

## Verify a build

Run `make check` or `ctest --test-dir build --output-on-failure` after building.
The checks use Python 3 and test the VM, available native backends, project
rebuilds, object integrity, process approvals, and emulated CUDA.

For tokenizer, inference, and quantized model checks, use an environment with
`numpy` and `tokenizers` installed.

```bash
CSYC="$PWD/build/csyc" bash scripts/check.sh --full
```

Use `"$PWD/csyc"` for a Make build. The full check builds a C++ kernel test
and generates small models locally.

## Current status

CSy is experimental and supports Linux. Standalone machine-code generation
currently targets x86-64. The C native backend uses a C compiler at runtime.
The VM can run bytecode without one. Physical CUDA requires a working NVIDIA
driver and the relevant CUDA runtime. See the [migration guide](LearnVault/Migration%20Guide.md)
when upgrading to 3.0.

## AI Assisted

ChatGPT and Claude have assisted development. Their contributions are reviewed, and project decisions remain under human direction.
