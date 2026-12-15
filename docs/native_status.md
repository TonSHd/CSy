# CSy native compilation: status

State as of 2026-12-07, CSyBase 2.0.0. The function and program counts in "Measured effect" come from running `csyc build FILE --explain-native` on the `.csy` files in the repository (tests, benchmarks, examples, probes) and were taken on 2026-12-02, before the later changes below; they were not re-measured. Performance results are specific to their stated machine and corpus, not a guarantee for every program.

Current builds seal `.cso` files and record project inputs. For a runtime that predates sealing, build with `--legacy-object` to emit the earlier container format without its checksum or the recorded build invocation. The native ABI compatibility notes below describe the embedded-code format.

Differential test status: `scripts/difftest.sh` ran all 146 cases with zero differences on 2026-12-07, both normally (VM, C, x64 preference and auto modes) and with `CC=/nonexistent/csy-no-cc` (isolated own x64 fallback path).

## Backends

| # | Name | What it does | Needs | Works on |
|---|---|---|---|---|
| 1 | Bytecode VM (`vm.cpp`) | Runs compiled bytecode directly. Runs everything the other two cannot. | nothing | every architecture |
| 2 | C backend | Generates C for eligible functions, compiles it with `cc` (`-O3 -shared -fPIC -fno-math-errno -ffp-contract=off`), loads the result. | a C compiler | every architecture |
| 3 | Own x86-64 backend (`x64_backend.inc`) | Emits machine code itself. | nothing | x86-64 Linux only |

Default policy on x86-64 with a C compiler: the C backend compiles most native code; the own backend takes functions with proven vectorizable loops. Without a C compiler, the own backend compiles whatever it can. On other architectures only backends 1 and 2 exist.

Numeric elements of ordinary vectors can be read and written in place by both the C and own x64 backends. Each access checks the 16-byte `Value` tag. Writes record each element's original value so a failed native call can restore the vector before the VM retries it.

## Native list (done)

Language constructs that compile natively:

- `int` and `float` values and arithmetic (`+ - * / % ** //`), bitwise operations (`& | ^ ~ << >>`), including `+= -= *= /= %=`
- scalar booleans in locals, parameters, returns, read-only globals and eligible outlined loops; stored comparisons and predicates, short-circuit logical expressions, and explicit numeric/boolean conversions. Int-vs-float comparisons remain exact (NaN, +-0, +-infinity, values above 2^53). Boolean equality remains type-aware: `true == 1` is false.
- `if` / `elif` / `else`, `while`, `thru N` loops, `skip`, `stop`
- `for x in v` over a vector or array parameter, including loops that exit early with `stop` or `rt` (added 2026-12-03). A loop that can exit early reads the vector in place; a loop that always runs through the whole vector uses the copying variants, which are faster for full scans.
- calls between native-eligible functions, including recursion and calls whose return values are ignored
- vector / `f64_array` / int-array parameters: indexing (read and write) and `len`
- ordinary local vector literals, aliases, reassignment, nested/recursive calls and vector returns; mixed/nested literal elements and pushes (see the local-vector update below)
- local dictionary literals, aliases, string-key reads and writes, numeric compound updates, returns, truth tests, `bc::has` and `bc::len`
- numeric module variables, read-only (passed in)
- top-level loops that the compiler outlines into native functions (57 of 169 in the corpus)
- math builtins: `sin cos tan asin acos atan sqrt exp log log2 log10 floor ceil round abs sign tanh sigmoid relu sigmoid_deriv relu_deriv tanh_deriv atan2 pow clamp max min isnan isinf`. `isnan` and `isinf` compile in both the C backend and the own x64 backend (added 2026-12-03), as conditions or stored boolean values.

Infrastructure that is done:

- Own x64 backend is per function: a function it cannot compile stays in bytecode, along with the functions that call it. Programs with machine code when no C compiler is present went from 33 to all 95 programs that have native-eligible functions. Native calls without a C compiler now equal native calls with one (53,611 each across the test and benchmark programs).
- Exact int/float comparison helper in the own x64 backend.
- Machine-code image format v13 adds dictionary signatures and return kind 6. Format v12 added string signatures and return values. Format v11 added runtime truth and buffered output callbacks. Format v10 added typed nested-vector signatures. Format v9 added boolean/nested-vector signatures (`b`/`v`) and `none` returns (return-kind 4). Format v8 added ordinary-vector returns (return-kind 3). Format v7 distinguishes boolean scalar signatures (`B`) from integer signatures (`I`). The loader still accepts earlier images. Format v6 added the stable tagged-vector descriptor ABI to the v5 partial-image and helper-table metadata. Older embedded images still load; legacy tagged variants are skipped so they cannot interpret a descriptor as element storage. C libraries identify that ABI with `csy_tagged_view_abi`. A `.cso` that carries a partial image tries the embedded C source first and uses the partial machine code only as a fallback.
- `for x in v` support works by analysing a rewritten copy of each function; the module and the interpreter's bytecode are untouched.
- Debug line (`CSY_JIT_DEBUG=1`) listing each variant the own x64 backend skipped and why.
- Vector arguments used in place get variants that take a pointer to the vector's stored values instead of a converted copy. The argument is classified from its first element, so dispatch costs the same for ten elements or ten million. Each indexed access checks the element's type; when a read fails the call is re-run in the VM, and after 8 such re-runs a variant stops being used. Lowercase `a` and `j` in `CSY_NATIVE_STATS=1` identify these variants. They are not listed by `--explain-native`.
  - Eligible: no outlined top-level loop, no opaque parameters, and either an indexed write or no loop over the whole vector. Loops that can exit early do not count as full scans.
  - An indexed write of the same numeric type is applied directly to the vector. Before the first write to an element, the native call records its old value. On any native error, the old values are restored before the VM retries. This preserves aliases, mixed vectors and errors after partial writes. Type-changing assignments run in the VM.
  - Functions without eligible in-place variants keep the copying variants for reads. Generic vector writes require an in-place variant and otherwise run in the VM.
  - A function marked as a sparse reader (eligible, or containing an early-exit `for x in v`) is run in the VM instead of copying when a vector argument has 128 or more elements and no in-place variant applies. This keeps the copy cost from growing with the vector.
- Call-result tag slots in the own x64 backend are now allocated for calls nested anywhere in an expression, not only for calls that are a whole statement (added 2026-12-03). The float variants of recursive functions such as `sum_to` and `fact` now compile in the own backend.
- The own x64 backend emits tagged integer (`j`) and float (`a`) vector reads and writes. Nested native calls forward the tagged pointer, length and write journal. Tagged variants do not use the contiguous-vector SIMD path.
- Indexed `*=` with an index that cannot be repeated, such as `a[len(a) - 1] *= x`, now compiles for packed arrays and eligible ordinary vectors in both native backends. The index is evaluated once, the old element is read before the right hand expression, and integer multiplication checks overflow.
- Integer and floating `**`, floating/mixed `%`, floor division, bitwise operations and checked shifts compile in both backends. Indexed `/=` and `%=` also support nonrepeatable indices. See the numeric update below for runtime type-changing limitations.

Measured effect in the corpus: 201 functions native, 304 in bytecode (top-level loops counted separately above). Numeric benchmarks run 14x to 1,300x faster than the interpreter (for example `primes` 10,990 ms to 850 ms). The AI examples run at the same speed with or without native, because their time is spent in C++ builtins. `vec_build` went from about 135 ms to about 78 ms.

Measured effect of the 2026-12-03 changes (single-core x86-64 Linux):

| Program | Interpreter | Native before | Native now |
|---|---|---|---|
| Binary search on a 200,000-element generic vector, 20,000 calls from the VM | 0.03 s | 7.0 s (copied the vector on every call) | 0.013 s with a C compiler; 0.016 s without (runs in the VM) |
| `contains` with an early `rt` on a 500,000-element generic vector, about 50M loop iterations | 1.74 s | interpreted (early exit not supported) | 0.047 s with a C compiler; 1.74 s without |
| `contains` with the key absent (full scan), 40 calls | 0.64 s | interpreted | 0.043 s with a C compiler |
| Counter-driven `while` sum over a 300,000-element generic vector, 40 calls | 0.245 s | copying variants (not re-measured on the old build) | 0.045 s (copying variants kept) |

Measured effect of the 2026-12-06 own x64 change: `tests/bench/tagged_contains*.csy` scans a 100,000-element generic vector 500 times with the key absent. These are medians of three warm runs of `vm_run_ms` on this host. The x64 column uses `CC=/nonexistent/csy-no-cc CSY_NATIVE_BACKEND=x64` so a skipped variant cannot run through C.

| Vector elements | VM | C backend | Own x64 only |
|---|---:|---:|---:|
| Integer | 1,900.9 ms | 24.1 ms | 46.7 ms |
| Float | 1,890.2 ms | 37.7 ms | 60.5 ms |

Both own x64 runs made 500 tagged native calls with zero declined calls. The integer x64-only baseline before this change was 1,908.5 ms (median of three runs).

The sparse `tests/bench/tagged_binary_search.csy` benchmark (20,000 searches on a 200,000-element vector) measured 20.6 ms in the VM, 4.3 ms with C, and 4.2 ms with x64 only, again using three-run medians. This checks that the tagged path also helps when each call reads only a few elements.

`tests/bench/compound_index_multiply.csy` performs 2,000,000 indexed `*=` updates on a one-element `f64_array`. Three warm-run medians of `vm_run_ms` were 147.1 ms in the VM, 1.5 ms in C, and 9.7 ms with the own x64 backend and `CC=/nonexistent/csy-no-cc`. Before this change the function was interpreted and took 152.0 ms on one measured run. The own x64 run made one native call with zero declined calls.

`tests/bench/float_power.csy` performs 1,000,000 float `**` operations. Three warm-run medians of `vm_run_ms` were 77.1 ms in the VM, 10.1 ms in C, and 11.8 ms with the own x64 backend and `CC=/nonexistent/csy-no-cc`. The result was identical in all three modes. The x64 run made one native call with zero declined calls.

`tests/bench/tagged_sparse_write.csy` performs 500,000 indexed additions to one element of a 100,000-element ordinary vector across 500 calls. Three warm-run medians of `vm_run_ms` were 44.1 ms in the VM, 4.5 ms in C, and 5.2 ms with the own x64 backend and `CC=/nonexistent/csy-no-cc`. All modes produced `500000`. The native calls avoid copying the full vector on every call; indexed writes remain slower than equivalent writes to packed arrays because they check tags and journal original values.

Numeric `push` is now available in C and own x64 functions through the runtime callback ABI. Opaque vector arguments retain ownership across reallocations. The callback records original lengths and restores lengths before a failed call is retried in the VM. Its resource polling does not enforce a runtime budget: tracking is disabled before execution, and `--memory-limit` applies to compilation. Ordinary tagged vectors and opaque vector arguments can share a native invocation, including when they alias. Packed-array element pointers and opaque vector arguments still cannot share a native invocation. Reassignment of an opaque vector parameter is rejected by native analysis.

General local-vector compilation now replaces the former three-statement builder outlining. Eligible builders allocate and return vectors inside native functions, including more complex control flow and mixed/nested elements. Ambiguous numeric element types still require the VM to preserve exact boxing. Native growth is capped at 4,194,304 elements; reaching the cap rolls back and retries in the VM. This is a native execution limit, not a language size limit.

`tests/bench/native_push.csy` builds two million integers and checks its length and last element. Three warm-run medians on this host were **62.4 ms VM, 25.4 ms C, and 24.6 ms own x64 only**. Allocation still runs through a C++ runtime helper; the own backend emits the loop, arithmetic and helper calls itself. The 4,194,305-element cap-crossing case also matched the VM result in both native backends.

## Upcoming native list

Scales: **Risk** 1 = isolated change, easy to test, a bug stays local; 10 = touches memory safety or semantics across the runtime. **Worth** 1 = no measurable speed-up in the corpus; 10 = order-of-magnitude gain on common programs. Scores are estimates. Sorted by worth (highest first), then lowest risk.

| Item | What it would do | Risk | Worth | Evidence and notes |
|---|---|---|---|---|
| Own AArch64 backend | Machine code for Arm64 without a C compiler | 9 | 5 | Without a C compiler Arm64 is fully interpreted (14x to 1,300x slower on numeric code). With a compiler installed the C backend already covers it, so worth depends on how many Arm64 machines lack one. Needs a second emitter and real hardware to test; none available here. |
| Broader dictionary operations | Iteration, deletion, equality, and dictionary builtins | 8 | 3 | Core string-key reads and writes already use native helpers. Arbitrary value types still require dynamic handling. |
| General VM calls and streaming I/O | Resume native code after executing a VM function or committing I/O | 7 | 3 | Qualified output statements now batch text until native success. Input, immediate output, and arbitrary VM-only calls need a broader boundary. |
| Broader string operations | Slicing, repetition, string library functions, and more type combinations | 6 | 2 | String values, character indexing, length, concatenation, comparisons, and typed vector access now compile. |
| Writing module-level variables natively | Let native code update module state | 6 | 1 | 5 functions blocked. Ordering and visibility semantics. |
| Calling runtime builtins from native code | `f64_array`, `model`, `tensor`, regex and similar | 7 | 1 | 165 blocked call sites. Their work already runs in C++, so native code would not make them faster. |
| try/catch, nested functions, classes | Native error handling and closures | 9 | 1 | 19 + 7 functions blocked. Unwinding must match the VM exactly. |

## Skipped native

| Item | Why it was skipped |
|---|---|
| Install-time backend benchmark for Arm64 and other architectures | The only choice is C compiler and `-O` level. Measured over 12 passes of 7 benchmarks with four gcc settings: one pass picks the best setting 77% of the time, the mean of four passes 99%, and the whole range between `-O3` and `-O2` was about 8%. Not worth the added behaviour on hardware that could not be tested here. `cc -O3` stays. |
| Broad native coverage of orchestration code (strings, dicts, arbitrary side effects, try/catch) | Native and interpreted run times are identical on every AI example, because the time is spent inside C++ builtins. Coverage would rise without anything getting faster. |
| Making CSy independent of the C++ runtime | Would mean rewriting strings, dictionaries, allocator, I/O and AI kernels. Nothing in the native-coverage work requires it. |
| Forcing a separate compile step | Not needed: a compiled `.cso` mainly saves startup time. Caching native code automatically by source hash (already how the native cache works) gives the same speed without a second command. |
| Own x64: odd array-kind variants | Variants such as an int array receiving float values. Measured on 2026-12-03 by running every program in the repository without a C compiler: 204 variants in 68 functions are skipped for this reason, and no call in any program has argument kinds matching one of them. The compiler builds every int/float combination of parameters up front, and these combinations do not occur in real calls. This older count predates the 2026-12-06 tagged-read support. |

## How to check status

- `csyc build FILE --explain-native` prints, per function, whether it is native and why not.
- `CSY_NATIVE_STATS=1` prints per-variant native call counts and declined calls. Variants that access vectors in place use lowercase letters (`a`, `j`).
- `CSY_JIT_DEBUG=1` prints backend decisions, including variants the own x64 backend skipped and calls that were sent to the VM instead of copying a large vector.
- `CSY_NATIVE_BACKEND=c` selects C. `=x64` prefers the own backend but can use C for skipped variants; set `CC=/nonexistent/csy-no-cc` as well when measuring x64 alone. `CSY_NO_NATIVE_JIT=1` turns native off.
- `CSY_PROFILE=1` prints run-time phases (for example `vm_run_ms`).
- `scripts/difftest.sh` compares the interpreter against the C backend, the own x64 backend and auto mode on every case in `tests/cases`.

## Native vector memory checks (2026-12-06)

A separate GCC build with `-fsanitize=address,undefined`, leak detection enabled,
and sanitizer failures configured to stop execution passed eight focused vector
cases in each of VM, C, and own x64 modes (24 executions). Generated C was also
compiled with those sanitizer flags. The cases covered push, growth-limit
rollback, indexed writes, aliases, repeated reallocations, nested-call failures,
negative indices and mixed types. A further statistics run confirmed 71 native
calls in the stress case for each native backend.

No sanitizer or leak diagnostics occurred. This does not prove the emitted x64
instructions memory-safe: they are not instrumented by the C++ sanitizers.
The host runtime and allocation helpers are instrumented, and the x64 results
were compared against VM output. `tests/cases/native_vector_memory.csy` preserves
the repeated-growth and alias stress case.

A separate budget probe confirmed that `--memory-limit 32` does not constrain
runtime vector allocation. It is a compiler budget; runtime tracking is disabled
before execution. The native growth cap and rollback work, but the VM retry can
grow beyond that cap. No runtime-budget enforcement is claimed.

## Mixed append and indexed vector operations

Both backends now use a stable `NativeVectorView` for tagged arguments. A push
refreshes its data pointer and length, and each indexed access reloads them.
The journal keys entries by vector and index, so growth does not invalidate
rollback records. Writes to newly appended elements need no journal entry;
rollback truncates them. Dense writes switch from individual records to a
snapshot once at least `max(64, original_size / 8)` distinct elements have been
recorded. Sparse writes retain individual records.

Three warm-run medians of `vm_run_ms` on this host, with identical outputs:

| Workload | VM baseline | Previous own x64 (VM fallback) | C now | Own x64 now |
|---|---:|---:|---:|---:|
| Filter one million integers, append 500,000 transformed values | 47.9 ms | 47.6 ms | 12.2 ms | 12.7 ms |
| Update 500,000 original elements and append 500,000 values to the same vector | 43.0 ms | 44.4 ms | 17.8 ms | 19.9 ms |

Sources: `tests/bench/native_vector_filter.csy` and
`tests/bench/native_vector_transform.csy`. Each measured native run used one
native invocation with zero declined calls. The x64 measurements disabled the
C compiler.

Validation: 126 differential cases passed in normal and C-compiler-unavailable
runs. Nine focused vector cases passed in all three sanitizer modes (27
executions), including the new `native_vector_mixed` case. Generated C and the
host runtime were instrumented; emitted x64 instructions were not. Legacy v5
vector objects and new v6 mixed-operation objects both ran correctly without
source recompilation in C and x64-only modes. No memory-corruption or
restart-requiring failure occurred.


## Numeric operations update (2026-12-06)

Both native backends now support checked integer powers, floating/mixed remainder,
integer/float floor division, integer bitwise operations and checked shifts.
Indexed `/=` and `%=` preserve single index evaluation and read the old element
before evaluating the right-hand side, for packed arrays and eligible ordinary
vectors. Zero division, overflow, invalid shifts, NaN, infinity and signed zero
match VM behavior. Integer floor division and `/` remain distinct: `-7 // 3` is
`-3`, while `-7 / 3` is `-2`.

The own x64 backend emits bitwise instructions directly and calls compiled
helpers for checked powers, shifts, floor division and floating remainder. These
paths do not dispatch numeric operations through the VM. Checked integer helper
semantics are shared with generated C through `src/native_numeric.hpp`.

A runtime-negative integer exponent changes the result type to float and causes
a VM retry. Tagged-vector writes and appends roll back first. Packed-array
variants that can reach a variable integer power, including through another
function, remain interpreted to avoid repeating writes. A constant negative
exponent compiles as floating power. Locals that change between integer and
float, and integer-array compound updates with a floating operand, still use
conservative VM fallbacks.

Three warm-run medians on this host, timing `vm_run_ms` with identical results:

| Workload | VM | C | Own x64, C compiler disabled |
|---|---:|---:|---:|
| One million integer-power iterations | 46.7 ms | 1.4 ms | 4.0 ms |
| One million floating-modulo iterations | 45.6 ms | 11.0 ms | 7.0 ms |

Sources: `tests/bench/native_integer_power.csy` and
`tests/bench/native_float_modulo.csy`. Each native run used one native invocation
and zero declined calls. Before this update, the own x64 path interpreted these
functions (47.7 ms and 46.2 ms respectively).

Validation: 129 differential cases in normal and C-compiler-unavailable modes;
33 focused ASan/UBSan executions across VM, C and own x64. The host runtime and
generated C were instrumented; emitted x64 instructions were not. Numeric
compiled objects round-tripped through both backends, and older vector objects
still loaded. An intentional floor-rounding mutation in isolated generated C
was detected by the numeric regression test. No memory-corruption or
restart-requiring failure was observed.


## Boolean values update (2026-12-06)

Both native backends support scalar boolean literals, locals, parameters and
returns, stored comparisons/predicates, short-circuit logical expressions,
read-only boolean globals, and boolean values in eligible outlined loops.
`bc::bool` accepts native numeric/boolean inputs; `bc::int` accepts native
boolean inputs. Recursive boolean functions also retain their result type.

Inference now distinguishes unresolved, boolean and numeric types. It no longer
assumes an unresolved call or local is an integer, and it replaces the old
syntax-only boolean return classification. Variants that mix boolean and numeric
local/return types remain interpreted. Boolean arithmetic, ordered comparisons,
indices and loop bounds retain VM errors; native code does not silently coerce
them to integers. Boolean vector storage, writes/pushes, and collection/string
conversions remain in the VM. Logical expressions used as values also stay in
the VM when they may return a numeric operand (`2 && 3` returns `3`, not `true`).
Numeric logical conditions and explicit `bc::bool(...)` are native because they
consume truthiness rather than the selected operand value.

Boolean arguments use integer register storage with a separate dispatch mask,
so boolean and integer variants cannot alias. Machine-code image v7 carries the
new signatures; older numeric objects still load. Generated C stages comparisons
left-to-right and checks errors before entering the right side of logical
expressions.

Validation: 131 differential cases in normal and C-compiler-unavailable modes;
39 focused ASan/UBSan executions across VM, C and own x64. Native statistics
also confirmed that numeric indexed updates, vector mutations and push retained
native execution. New boolean objects round-tripped in both backends and older
numeric objects matched the previous runtime. Emitted x64 instructions are not
sanitizer-instrumented; the host runtime and generated C are. No memory-corruption
or restart-requiring failure was observed.


`tests/bench/native_boolean.csy` stores comparison results, passes booleans to a
native helper and counts matching items over one million iterations. Five
warm-run medians of `vm_run_ms`, measured after the test processes finished:

| VM | C | Own x64, C compiler disabled |
|---:|---:|---:|
| 97.4 ms | 0.46 ms | 2.40 ms |

All modes returned `333333`; each native run used one native invocation and zero
declined calls. The own backend was about 41x faster than the VM for this
workload. An isolated generated-C mutation replacing `&&` with `||` was detected
by the regression test. A coverage comparison across 33 existing native cases
found none that lost all native invocations.

## Native correctness audit — 2026-12-07

The audit found and fixed three semantic bugs:

- Generated C could evaluate arithmetic operands, call arguments and indexed
  assignment expressions out of order. It now stages these expressions left to
  right and stops evaluating subsequent expressions after an error. This matters
  when calls mutate aliased vectors or packed arrays, or multiple operands fail.
- The eligibility check could treat a nested numeric logical expression on the
  left of `||` as a boolean. That operand can also be the returned value. Such
  value contexts now retain their type or stay interpreted; explicit truthiness
  contexts still compile natively.
- Native `min`, `max` and `clamp` could select a different signed zero from the
  VM. Both backends now match the VM's tie-breaking rules and NaN propagation.

Permanent regressions: `native_evaluation_order`, `native_logical_operands` and
`native_signed_zero`. `scripts/native_stress.py` saves deterministic generated
programs and per-mode results, verifies output against the VM and requires
native calls in each native workload. Run it with:

```sh
python scripts/native_stress.py --output /tmp/csy-native-stress
```

Validation on x86-64 Linux:

- 134 regression cases in each of two full differential-suite runs, normally
  and with the C compiler unavailable; zero differences.
- 15,085 generated checks per mode (VM, C and own x64): 10,962 arithmetic,
  960 nested logical, 133 vector alias/growth/rollback and 3,030 math checks.
  Inputs include integer bounds, values above 2^53, signed zeros, infinities,
  NaNs, invalid operand types and failures after partial mutations.
- 32 fresh compiled-object round trips: 16 focused programs built with each
  native backend and checked against their expected results.
- 66 ASan/UBSan process executions: 16 focused programs plus the six generated
  workloads, each in VM, instrumented C and own x64 modes. No sanitizer report,
  memory-corruption error or restart-requiring failure was observed. Generated
  x64 instructions are not instrumented; their C++ helpers and runtime are.

These checks provide regression coverage, not a proof for all possible programs.
Older `.cso` files retain their embedded native code: rebuild them from source
with the updated compiler to receive the code-generation fixes. Unsupported
combinations continue to use the VM.

## Ignored call results — 2026-12-07

Calls used as statements now use the existing expression-call path in both
backends, discarding only the returned value. Errors, argument ordering, numeric
and boolean result types, nested calls and recursion retain their usual behavior.
Eligible outlined top-level loops accept these statements under their existing
callee restrictions. Functions returning `none` and arbitrary VM-only callees
remain unsupported by native call generation.

Vector-write analysis now propagates through the call graph. A loop whose helper
performs the writes or appends can obtain an in-place variant; it is no longer
classified as a copying read-only scan merely because its own body has no indexed
assignment. This also covers wrappers and recursive call graphs.

Testing exposed a real own-x64 SIGSEGV: C helpers reached through a native callee
could clobber registers holding the caller's vector pointer and loop state.
Native call boundaries now save and restore live C-volatile registers, including
floating-point locals. Reduced reproducers also caught a loop ending early;
both the crash and the incorrect result are fixed. Only test processes crashed;
no machine/session restart was needed.

`native_ignored_calls.csy` covers packed and ordinary vectors, growth through
helpers, failures after mutation, left-to-right argument effects, ignored
conversion errors, recursion, mixed numeric returns, live integer/float registers,
outlined loops and unsupported `none` return fallback.
`scripts/check_native_ignored_calls.py` additionally requires native invocations
for the intended callers in C and own x64 modes. This check fails on the previous
compiler and passes on the updated one. Fresh C and x64 `.cso` builds also match
the VM's expected results.

Validation after the register fix: 135 differential cases with zero differences,
both normally and with the C compiler unavailable; 15,085 generated checks per
mode; 51 focused ASan/UBSan executions (17 programs across VM/C/own-x64), with no
sanitizer reports after the fix. The emitted x64 instructions themselves remain
uninstrumented. Rebuild older `.cso` files to receive the native-code fixes.

`tests/bench/native_ignored_calls.csy` performs one million ignored-result helper
calls updating one element of a packed integer array. Five warm-run medians of
`vm_run_ms`, after validation processes finished:

| VM | Previous own x64 | Updated C | Updated own x64 |
|---:|---:|---:|---:|
| 106.392 ms | 92.003 ms | 0.337 ms | 2.834 ms |

All runs returned `1000000`. Own x64 is about 38x faster than the VM and 32x
faster than its previous path on this workload. The old path entered native code
one million times from the VM; the updated native loop enters once, with zero
declined calls. These are workload-specific measurements, not general speedup
claims.


## General local vectors and vector returns — 2026-12-07

Both backends now compile ordinary local vector literals, empty vectors,
assignment/reassignment, aliases and vector returns. Eligible builders can use
multiple locals, branches, early returns, loops and nested or recursive calls.
The previous three-statement builder outlining has been removed. Vector literal
items and pushes preserve integer, float, boolean, none, literal-string and nested
vector values. Returned vectors retain their ownership and alias relationships.
No new syntax is required; examples and limitations are in
[LearnVault](../LearnVault/Native%20JIT.md#building-a-vector-with-native-push).

The runtime owns each new vector in an invocation-local arena. Native code holds
stable `NativeVectorView` pointers, refreshed on growth; the VM copies the
returned owner's reference before destroying the arena. This reuses the existing
write/append rollback boundary instead of exposing C++ container ownership to
machine code. Even zero-argument entry points receive the runtime context.
C entries and x64 image format v8 use return-kind 3 for a vector view pointer.
Embedded string data uses relative addresses in the x64 image.

The arena retains locals until the outer native call finishes. Limits are 65,536
new vectors and 64 MiB of accumulated appended local element/string payload per
invocation, plus the existing 4,194,304-element per-vector append cap. Capacity,
metadata and borrowed vectors are additional memory; these are retry limits,
not a hard runtime heap budget. Limit failures restore external vector mutations
and retry in the VM. Native functions combining local allocation and exposed
packed-array pointers are declined because packed writes cannot be rolled back.

Numeric indexed reads/writes still check element tags. Nonnumeric reads,
vector-valued indexed stores, vector truthiness/operators, packed-array aliases
and returns, scalar/vector type unions and ambiguous numeric element boxing stay
in the VM. General string/dictionary operations remain interpreted. Some generic
vector argument signatures, including nonnumeric-first tagged inputs, also still
fall back. Parameter roles propagate through forwarding calls; newly inferred
packed-array wrappers remain interpreted to preserve intermediate error frames.
The existing `native_numeric_error` regression caught this traceback difference
and passes with the guard.

`native_local_vectors` and `native_vector_lifetime` cover ownership, aliasing,
recursive/early returns, mixed and nested values, string bytes, evaluation order,
allocation-cap retries and errors after external mutation. The companion
`check_native_local_vectors.py` verifies actual native calls in both backends,
with CC disabled for own x64. It fails against the pre-change compiler.

Validation: all 137 differential cases pass normally and with CC unavailable;
15,085 generated checks pass per VM/C/own-x64 mode. All 57 focused sanitizer
executions (19 programs across three modes) pass, plus four sanitizer runs that
assert actual native execution for the new cases. No ASan/UBSan/leak report,
C++ memory corruption or restart requirement occurred in this feature's tests.
Host runtime/helpers and generated C were instrumented; emitted x64 instructions
were not. Four fresh vector `.cso` round trips and four older C/x64 numeric and
ignored-call object compatibility checks pass. A generated 40,000-iteration
2-KiB-string builder also crosses the payload cap and preserves external updates
exactly once in VM/C/own-x64 modes. These checks are regression evidence, not a
proof for every program.

`tests/bench/native_local_vectors.csy` builds two ordinary vectors, makes 750,000
appends over 500,000 iterations, updates an element and returns a nested vector.
Five warm-run medians of `vm_run_ms`, after validation processes finished:

| VM | Previous own x64 | Updated C | Updated own x64 |
|---:|---:|---:|---:|
| 33.239 ms | 32.198 ms | 15.007 ms | 15.565 ms |

All runs returned identical length/element checks. The updated own backend made
one native call with zero declined calls and CC disabled: about 2.1x faster than
both the VM and its previous path on this workload. Runtime allocation remains
a substantial part of vector construction. Rebuild older `.cso` files to gain
native local vectors and returns; loading them alone does not rewrite their code.


## Boolean/nested vector access and none helpers — 2026-12-07

Both backends now read boolean elements with their actual boolean type, retrieve
nested-vector references, and replace indexed elements with booleans or vectors.
The typed variants use signatures `b` and `v` and always access tagged storage,
including eligible read-only full scans. Element hints are conservative and each
read is guarded. A retrieved child is retained by value for the invocation;
parent growth or replacement cannot invalidate its owner. Indexed setters use
C++ `Value` assignment after journaling the old value, so reference counts,
aliases and rollback remain correct. Negative indices are resolved after the
right-hand side runs, matching the VM's indexed-assignment order.

New indexed callback operations are -9 (retain/get nested vector), -10 (get bool),
-11 (set bool) and -12 (set vector). Setters use a fixed `long long` payload for
both a boolean and an intptr_t-encoded view pointer. The existing 65,536-owner
arena limit now covers new vectors and retained borrowed children together.
The generated loops/calls are native; checked element operations use runtime
helpers. The runtime still owns and manages all container storage.

Pure-none return paths now compile: implicit end-of-function return, bare `rt;`,
`rt none;`, recursion, ignored calls and forwarding/storing a none result. Mixed
none/value return paths and none arguments/operations stay interpreted. New
none-helper call chains with packed-array pointers remain in the VM because
packed writes cannot be rolled back to reconstruct intermediate error frames.
`native_none_error` guards this behavior. X64 image v9 records the new signatures
and return-kind 4; older supported image versions remain loadable.

The initial release used an integer-element hint for extracted children.
The chained indexing update below extends nested access and adds row type hints.
General string access and arbitrary dynamic element typing still use the VM.


Validation: all 141 differential cases pass normally and with CC unavailable,
including full error-text comparison for the packed-array none-helper regression.
The generated audit passes 15,085 checks per VM/C/own-x64 mode. All 66 sanitizer
executions (22 programs across three modes) pass, as do separate sanitizer checks
that require native completion and exercise the retained-child limit. Six fresh
C/x64 object round trips and six older numeric/ignored-call/local-vector objects
pass. No C++ memory corruption, sanitizer/leak diagnostic or restart requirement
occurred. Emitted x64 instructions are not sanitizer-instrumented; host runtime
helpers and generated C are. These are regression checks, not an exhaustive proof.

New cases cover bool tags, mixed elements, dense-write rollback, negative-index
assignment after RHS growth, child ownership after parent replacement/growth,
root/child aliases, nested iteration, none recursion and return forwarding,
zero-argument none functions, and error recovery. A 65,537-child traversal crosses
the retention cap and verifies that an external counter is updated exactly once
after rollback/VM retry. `scripts/check_native_vector_elements.py` requires both
completed native calls on successful paths and attempted native calls on the
intended error paths. The check fails on the pre-feature compiler.

Five warm-run medians of `vm_run_ms`, measured after validation finished; each
benchmark performs 500,000 iterations and checks identical output:

| Benchmark | VM | Previous own x64 | C | Own x64 |
|---|---:|---:|---:|---:|
| `native_boolean_elements` | 24.645 ms | 24.580 ms | 17.026 ms | 19.241 ms |
| `native_nested_access` | 40.689 ms | 39.200 ms | 13.828 ms | 16.848 ms |
| `native_none_calls` | 49.024 ms | 53.178 ms | 5.906 ms | 6.983 ms |

Own x64 used no C compiler and each measured caller entered native code once,
with zero declined calls. Relative to the VM these are about 1.3x, 2.4x and 7.0x
speedups. Boolean access still pays for checked runtime callbacks; coverage does
not imply the same speedup as raw packed-array arithmetic. The measurements are
specific to these workloads and this host.


## Chained vector indexing and row type hints — 2026-12-07

Both backends now compile chained reads, indexed replacements, and numeric
compound assignments such as `rows[i][j] += delta`. Each child view is captured
before evaluating the next index or the right-hand side. Bounds and offsets use
the live view at access time, preserving the VM's evaluation order and
negative-index behavior when a helper grows a vector. Existing ownership and
rollback cover both parent and child mutations.

Local vector literals and pushes carry integer, float, or boolean leaf hints up
to three dimensions, including across native calls. Parameter dispatch looks at
the first row, then the first inner row for three-dimensional input. Every
actual element remains tag-checked. Specialization is bounded and the added
root variants use integer scalar arguments. Mixed types, deeper access, and
shapes that cannot be specialized use the VM. Local tagged views also stay out
of the x64 SIMD path for raw packed storage.

X64 image v10 and versioned C entry tables encode the new signatures. Earlier
objects remain usable. Older runtimes can still execute the VM bytecode in
objects carrying the new metadata.


All 142 differential cases passed with and without a C compiler. The generated
audit passed 15,085 checks per mode. The 69 sanitizer runs and the separate
native-completion checks passed. Fresh C and own x64 objects completed natively
on this build and matched bytecode results on the previous build. Six earlier
objects also matched their original results. No memory corruption, sanitizer
diagnostics, or restart was observed.

`tests/bench/native_chained_index.csy` sums one million elements through chained
reads from a two-row float matrix. The medians below use five warm runs of
`vm_run_ms`. Both native runs completed the caller once with zero declines.

| VM | Previous own x64 | C | Own x64 |
|---:|---:|---:|---:|
| 44.375 ms | 44.679 ms | 20.129 ms | 21.435 ms |

Own x64 ran without a C compiler and was about 2.1x faster than the VM for this
workload.


## Vector truthiness and buffered output — 2026-12-07

C and own x64 use current vector lengths in conditions and preserve
short-circuit evaluation. A truth-only parameter can also use an opaque
`Value` variant and delegate to the VM truth test, including for mixed vectors
and packed arrays. The dispatcher prefers compatible typed variants. Returning
a collection as a logical operand or doing arithmetic on it still requires the
VM.

Supported `basic::out>` statements are lowered for native analysis only. Each
piece is formatted by the runtime in evaluation order and appended to the
invocation buffer. Completed native calls publish that buffer. When an invoked
path fails or the output buffer would exceed 64 KiB, the runtime discards the
buffer, rolls back writes and appends, and lets the VM replay the call. Packed
array pointers are excluded from buffered output call chains because their
writes cannot be replayed safely. This path batches visible text until return.
The strict native executable mode keeps its previous scope.

The new VM callbacks are -13 for truthiness of an opaque `Value` and -14 for
formatting buffered output. X64 image v11 and C entry table v3 ensure older
runtimes use bytecode for objects that need these callbacks. The current runtime
loads compatible earlier objects. See LearnVault/Native JIT.md for examples and
remaining I/O restrictions.


All 144 differential cases passed with and without a C compiler. The generated
audit passed 15,085 checks per mode. All 75 sanitizer runs, focused
native-completion checks, output-limit replay checks, and strict AOT tests
passed. New compiled objects ran natively on the current compiler and produced
the same output through the older runtime. Older C and x64 objects also loaded.
The tests found no C++ memory corruption, sanitizer errors, or restart
requirement.

`tests/bench/native_output.csy` prints before and after two million integer
loop iterations. Five warm-run medians of `vm_run_ms` on this host:

| VM | Previous own x64 | C | Own x64 |
|---:|---:|---:|---:|
| 47.490 ms | 46.513 ms | 1.658 ms | 1.708 ms |

The own x64 run completed natively with the C compiler disabled. This benchmark
measures the benefit of keeping the numeric loop native when its caller prints.


## Native strings and string vector elements — 2026-12-07

Both backends now pass, store, and return strings and support literals,
concatenation, local append assignment, comparisons, conditions, character
length, and indexed character reads from string variables. Native code holds
pointers to stable runtime-owned values. Generated string comparisons and
concatenation use the existing runtime representation. The VM and native
character index paths share the same UTF-8 offset calculation.

String-element vectors use a guarded variant. Indexed reads keep a copy of
the string reference for the invocation. Indexed writes journal the old
element and use runtime assignment for reference ownership. Pushing and
buffered output accept string values. Mixed-element reads and exceeding the
invocation limit of 65,536 retained values or 64 MiB of string payload retry
in the interpreter. The runtime owns all intermediate allocations and reuses
compiled literals within an invocation. Packed-array pointers are excluded
from call chains that use native string helpers because those chains can
retry after string operations fail.

X64 v12 and C entry table v4 carry the new string callback ABI and distinguish
string (`S`) and string-element vector (`s`) parameters from opaque arguments
and numeric vectors. Return kind 5 carries a string owner. Older supported
objects remain loadable. Dictionaries, vector arithmetic, dynamic value
unions, and most string library operations still use the VM.


The focused checks cover invalid UTF-8 bytes, embedded nulls, negative indices,
borrowed and newly created results, aliases, replacement after a read, and
errors after mutation. A 65,537-iteration case crosses the retained string limit
and verifies that an external write takes effect once after the VM retries.
The string arena is allocated on first use so numeric calls do not allocate
string storage.


All 145 differential cases passed with and without a C compiler, and 15,085
generated checks passed per execution mode. The 78 sanitizer executions and
focused native-completion checks passed. Fresh compiled objects work in both
native backends and retain bytecode compatibility with the previous runtime.
Older string-free objects also still load. No C++ memory corruption, sanitizer
diagnostics, or restart requirement was observed.

`tests/bench/native_strings.csy` runs one million string vector reads and
comparisons, counting the UTF-8 length of matching elements. Five warm-run
medians of `vm_run_ms` on this host:

| VM | Previous own x64 | C | Own x64 |
|---:|---:|---:|---:|
| 74.779 ms | 72.737 ms | 28.226 ms | 35.818 ms |

Own x64 completed the benchmark in one native call with the C compiler
disabled. This workload ran about 2.1x faster than the VM.

### Dictionary reads, writes, and returns

Both backends lower dictionary operations to callbacks on the runtime's
ordered map. The first entry or the first value in a literal supplies the
type hint for indexed reads. Each read checks the stored value. A nested
dictionary or string read retains an owner for the rest of the invocation
so it survives replacement in the original map.

Replacing an existing entry in an external dictionary records its original
value. The first insertion upgrades the journal to an ordered snapshot so
a retry can restore keys and insertion order. A snapshot supports up to
65,536 live entries per dictionary. Each invocation also caps retained
dictionary owners at 65,536 and charges journals, snapshots and inserts
against a 64 MiB allowance. A retry restores dictionary and vector
mutations and discards buffered output. Compound updates capture the
receiver, key, and old value before evaluating the right-hand side.

Dictionary parameters appear as `D`, `G`, `T`, `H`, or `K` in native stats.
These signatures correspond to integer, float, boolean, string, and
dictionary values. Image v13 and C entry table v5 carry the new callback
ABI. Older runtimes can execute the bytecode of fresh compiled objects.
Dictionary call chains use the VM if they need packed-array element
pointers or strict native AOT execution.

`tests/bench/native_dicts.csy` performs one million compound increments on an
existing string key. These are medians of five warm runs of `vm_run_ms` on
this host.

| VM | Previous own x64 | C | Own x64 |
|---:|---:|---:|---:|
| 91.461 ms | 93.858 ms | 63.733 ms | 65.392 ms |

Own x64 completed the function natively with the C compiler disabled. All
four modes returned `1000000`. This workload ran 1.40x as fast as the VM.

The focused checks verify insertion order, aliasing, reads surviving
replacement, compound evaluation order, and retries after missing keys,
unexpected types, and the retained-owner limit. All 146 differential cases
passed in both configurations. The stress suite passed 15,085 generated
checks per mode. The 81 sanitizer executions and focused native-completion
checks passed, along with native AOT tests and compiled-object round trips.

## Character reads and retry statistics

Native character reads (`s[i]` and `for ch in s`) retain one value for each
distinct character in an invocation. The limits of 65,536 retained values and
64 MiB of string payload still apply to distinct characters and other strings.
`CSY_NATIVE_STATS=1` now lists a native run that is repeated in the VM under
declined calls. `tests/cases/native_string_chars.csy` covers these paths.

## New `f64_array` values

Both native backends compile `name = bc::f64_array(n)` and
`name = bc::f64_array(n, initial)` written directly in a function body. The
array can be read, written, measured with `len`, iterated and returned.

The function stays interpreted if it creates the array inside a loop or branch,
creates the same name twice,
aliases it, passes or prints it, takes a packed-array argument, or is called by
another native function. `tests/cases/native_new_arrays.csy` covers these paths.

Native code that creates arrays uses own-backend image version 14 and C entry
table version 6. Older runtimes interpret such a `.cso`. Files without these
functions keep the earlier versions, and the current runtime still loads older
files.

## Size limits for native code

A function with more than 1,000 local variables stays interpreted. The own
x86-64 backend also declines a recursive function whose stack frame exceeds
16 KiB. With a C compiler available, such a function can still use the C
backend. These limits keep 20,000 nested native calls within the runtime stack.
