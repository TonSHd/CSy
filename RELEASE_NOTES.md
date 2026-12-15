# CSy 3.0.0-rc.1

This release candidate expands what CSy can run natively, makes project
rebuilds more reliable, and adds LearnVault as the starting point for learning
the language. CSy is distributed as source and builds on Linux with Make or
CMake.

## What can run natively since 2.0.0

The C and standalone x86-64 backends can now compile eligible functions that
use the following operations in ordinary CSy code.

- **Booleans.** Pass and return booleans, store comparisons in locals, use
  short-circuit logic, and convert with `bc::bool` or `bc::int`.
- **Ordinary vectors.** Create and return local vectors, append with
  `bc::push`, and update indexed elements through aliases. Supported cases
  include chained indexing such as `rows[i][j]`, boolean and string elements,
  and conditions such as `if values:`. Standalone x86-64 can read and write
  numeric elements in place without copying the whole vector.
- **Strings.** Pass and return strings, concatenate and compare them, and
  read their length or individual UTF-8 characters, including negative indices.
- **Dictionaries.** Create, pass, and return dictionaries, read and write
  string keys, update numeric entries with operators such as `+=`, and call
  `bc::has` and `bc::len`.
- **Packed arrays and arithmetic.** Allocate a local `bc::f64_array`, fill it,
  and return it. Expanded native math includes checked integer powers and
  shifts, bitwise operations, floor division, floating-point remainder, and
  indexed compound updates that evaluate the index once.
- **Helper calls and output.** Call eligible helpers for their side effects,
  including supported helpers that return `none`, and use qualified
  `bc::out>` statements inside native functions. If a native call needs to
  retry in the VM, CSy restores tentative container changes and discards
  buffered output before retrying.

For example, this function can build and return an ordinary vector natively.
Save it as `squares.csy`.

```csy
#inc basic as bc;

func squares(n):
    squared_values = [];
    for i in thru n:
        bc::push(squared_values, i * i);
    ::ext
    rt squared_values;
::ext

bc::out>squares(4);  # [0, 1, 4, 9]
```

CSy selects native variants based on the function and argument types. Closures,
dictionary iteration, and calls to arbitrary VM-only functions still run in the
VM. Use `csyc squares.csy --explain-native` to see which variants can compile
and `CSY_NATIVE_STATS=summary csyc squares.csy` to see completed native calls.
[Native execution guide](LearnVault/Native%20JIT.md)

## Builds and projects

- Terminal builds show progress through the compiler stages, native
  compilation results, and a build summary. Use `--verbose` for details or
  `--log build.log` to save them.
- `csyc run app.cso` checks the original build inputs and connected files.
  Changes trigger a rebuild, and build errors stop execution. A deployed
  `.cso` can still run on its own.
- New `.cso` files carry an integrity checksum. Native libraries staged from
  compiled objects are checked against the embedded copy and replaced if the
  cached contents differ. Process approval prompts use the interactive
  terminal, and approval records are bound to the compiled object.

## Language, data, and AI fixes

- Basic builtins report wrong argument counts more consistently. Alias chains
  work, duplicate aliases get a diagnostic, and compound assignments evaluate
  a computed target once. `bc::copy` gives both packed array types independent
  storage. The runtime also reclaims unreachable reference cycles.
- CSV inference honors `max_rows`. Quantiles avoid sorting the entire input,
  and histograms handle extreme finite values and reject infinite bounds.
  Failed dataset writes leave the previous output intact.
- Tensor broadcasting uses less per-element bookkeeping. Backpropagation for
  operations such as multiplication, matrix multiplication, and ReLU uses
  values saved during the forward pass, so later mutations do not change
  those gradients.
- LLM generation respects the loaded context limit and validates sampling
  options. Tokenization of long pieces uses a more efficient merge pass,
  streamed text decodes incrementally, and quantized model files are replaced
  atomically. CUDA plugin discovery supports per-user installs and reports
  more specific load errors.

## Upgrading from 2.0.0

1. Build from source and check that `csyc --version` reports `3.0.0-rc.1`.
2. Rebuild existing projects with `csyc build` to pick up the new object format
   and native code fixes. This release can read older `.cso` files. To target a
   2.0.0 runtime, build with `--legacy-object --no-native`.
3. Use ordinary assignment when you intend to share an `i64_array` buffer.
   Use `bc::copy` when each variable needs its own storage. Review CSV calls
   that depend on type inference beyond a positive `max_rows` limit.

LearnVault includes a runnable first program, a study path, exercises,
troubleshooting, and the upgrade guide. [Start learning CSy](LearnVault/README.md) ·
[Read the migration guide](LearnVault/Migration%20Guide.md).

This release expands what CSy can run natively. If you hit a bug. especially if
a program behaves differently from 2.0.0, Please open an issue with a small
example and what you expected to happen.

Release notes drafted by Codex, reviewed and edited by me.

:3
