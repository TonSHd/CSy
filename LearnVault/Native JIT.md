---
title: Native JIT
aliases: [Native Compilation, JIT Eligibility]
tags: [compiler, performance]
verified: 2026-12-07
---

# Native JIT

Both native backends can compile numeric functions and eligible functions that
use ordinary vectors, strings, and dictionaries. Native compilation also
speeds up loops over packed arrays.

## Eligibility

A function is eligible when it:

- uses numeric operations over integers, floats, `f64_array` or `i64_array`, or scalar boolean operations;
- calls whitelisted builtins as `sqrt(x)` or `bc::sqrt(x)` (the alias does not matter);
- does **not** write module variables; read-only numeric and boolean globals are supported;
- has a compatible signature.

Run:

```bash
csyc script.csy --explain-native
```

to see why a function stayed interpreted.

## Whitelist

`sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sqrt`, `exp`, `log`, `log2`, `log10`, `floor`, `ceil`, `round`, `abs`, `sign`, `tanh`, `sigmoid`, `relu`, `sigmoid_deriv`, `relu_deriv`, `tanh_deriv`, `atan2`, `pow`, `clamp`, `max`, `min`, `isnan`, `isinf`, `int`, `bool`.

- `max` and `min` stay native only with exactly **two numeric arguments**. A mixed int/float call is also declined when the inferred result is float and an int argument is not a small constant but the inferred type could be int on another path; native code would lose exactness above 2^53.
- Integer, float and mixed `%` are native, with zero-divisor checks and the same remainder sign as the VM.
- `//`, integer `&`, `|`, `^`, `~`, and checked `<<` / `>>` are native. Integer floor division rounds toward negative infinity and checks zero and overflow. Floating `//` preserves the VM's IEEE behavior, including infinity or NaN on zero divisors.
- `**` supports exact checked integer powers and floating powers natively. A constant negative integer exponent compiles as a float result. A runtime-negative integer exponent retries the call in the VM, restoring ordinary-vector writes and appends first. Packed-array variants that can reach a variable integer exponent stay interpreted because their writes cannot be rolled back. `bc::pow(a, b)` is a separate builtin that always returns a float.
- Locals whose runtime type changes between integer and float can still make a numeric variant ineligible; native execution must preserve integer precision, result types and overflow checks.
- Indexed `/=` and `%=` support nonrepeatable indices such as `v[bc::len(v) - 1] %= divisor`. The index is evaluated once and the old element is read before the right-hand side.
- Boolean literals, locals, parameters, return values and read-only module globals can run natively in both backends. Comparisons, `!` / `not`, `&&` / `and`, `||` / `or`, `isnan` and `isinf` can be stored and passed between functions. Eligible top-level loops can carry boolean values too.
- Logical operators preserve short-circuiting. In CSy, `a && b` returns `false` when `a` is falsey and otherwise returns `b`; `a || b` returns the first truthy operand or `b`. Native boolean value contexts require boolean results; numeric operand-returning cases remain in the VM. Numeric logical conditions and explicit `bc::bool(...)` still run natively. Comparisons evaluate the left operand before the right; skipped operands have no side effects or errors.
- `bc::bool(number_or_bool)` and `bc::int(bool)` are native. Booleans remain distinct from numbers: `true == 1` is `false`, and `true + 1` is an error. Count with `if isnan(x): c += 1;` or explicitly convert with `bc::int(isnan(x))`.
- All return paths in a native variant must agree on a numeric, boolean, string, ordinary-vector, dictionary or `none` result type. A local that changes between boolean and numeric also keeps the variant in the VM. Boolean vector construction, pushes and guarded indexed reads/writes are supported. General numeric conversions from strings and collections remain interpreted.

## Evaluation order and edge cases

Native execution follows the VM's left-to-right evaluation order for operands,
call arguments and indexed assignments. If an earlier expression fails, later
expressions are not evaluated. This includes calls that modify the same vector
or packed array through aliases.

When a function uses `for x in vector` and may also grow a vector, including
through a helper call, the compiler keeps it in the VM to preserve iteration
semantics across aliases. Use `CSY_NATIVE_STATS=summary csyc script.csy` to see
completed native calls.

`min`, `max` and `clamp` preserve the VM's signed-zero rules. For equal floating
values, `max(a, b)` keeps the first operand and `min(a, b)` keeps the second.
For example, `max(-0.0, 0.0)` returns `-0.0`; `min(-0.0, 0.0)` returns `0.0`.
NaN inputs propagate as in the VM.

After upgrading the compiler, rebuild existing `.cso` files to receive fixes to
their embedded native code. `python scripts/native_stress.py` runs repeatable
VM/C/own-x64 comparisons and saves the generated programs and results.

## Boolean values

```csy
func keep(value, enabled):
    positive = value > 0;
    finite = !bc::isnan(value) && !bc::isinf(value);
    accepted = enabled && positive && finite;
    rt accepted;
::ext

accepted = keep(3.5, true);  # bool, not integer 1
```

`CSY_NATIVE_STATS=1` shows boolean parameter variants with `B`. Native dispatch
keeps these separate from integer (`I`) variants, including hidden module-global
arguments. No syntax changes are needed.

## Calls whose return value is ignored

A call can be a native statement when its callee and arguments are already
native-eligible. You do not need to assign its result to a dummy variable:

```csy
func bump(v):
    v[0] += 1;
    rt v[0];
::ext
func update(v, n):
    for i in thru n:
        bump(v);  # result ignored; the vector update still happens
    ::ext
    rt v[0];
::ext
```

Both backends support ignored numeric, boolean, ordinary-vector and `none` results, whitelisted math
calls, nested calls and recursion. Calls evaluate their arguments left to right
and still report errors. An ignored result does not suppress a failed conversion
or division. Native loops can call helpers that write or grow ordinary vectors;
the same aliasing and rollback rules apply across the call chain.

Eligible outlined top-level loops also accept calls as statements. Their existing
restrictions on passing arrays or interpreter values remain. Qualified output statements can run in eligible functions as described below. General calls to VM-only functions still use the VM.

`python scripts/check_native_ignored_calls.py` checks results and verifies native
execution in C and own x64 mode, with the C compiler disabled for the latter.

## Narrow fallbacks

- `bc::len(parameter)` can call the interpreter for an isolated expression even when the parameter is a string/vector/dict, without moving the rest of the numeric work out of native code.
- An ordinary vector parameter can use native variants when the argument begins with an integer, float, boolean or nested vector. Eligible functions read and write elements directly in the vector, including repeated aliases. Each access checks the element's type. Boolean and nested-vector replacements use checked runtime writes; other type-changing assignments run in the VM.
- Before a native indexed write, CSy records the original element by vector and index. Dense updates switch to a snapshot of the original elements; sparse updates retain individual records. If a later access or calculation fails, it restores written elements and re-runs the call in the VM. This preserves the usual error and partial-update behavior. After 8 type-check re-runs, that in-place variant stops being used.
- In-place variants are available in the C and own x86-64 backends for indexed writes and for reads that do not scan a vector in full. They avoid a temporary buffer, so a call that touches a few elements costs about the same for a vector of ten elements or ten million. Read-only full scans may still use a copied packed buffer, which is faster for sequential access.
- A **straight-line, read-only** native call with a vector argument of length **128 or more** runs in the VM. Indexed writers can use in-place variants at that size.
- `for x in v` over a vector parameter may contain `stop` and `rt`. A loop that can exit early counts as a sparse read, so it uses an in-place variant and costs only as much as the elements it visits. If no in-place variant applies, a large sparse read runs in the VM; packed arrays are unaffected.
- On x86-64, the own backend uses guarded scalar accesses for in-place integer and float vectors. On other architectures without a C compiler, those calls run in the VM.
- `bc::push(vector, value)` statements with integers, floats, booleans, `none`, string literals or ordinary vectors can run inside native functions in both backends. The vector stays owned by the runtime; native code calls a checked allocation helper. Aliases and existing mixed contents are supported. Ordinary numeric vector parameters can also be indexed in the same function. Native code reads through a stable descriptor whose data address and length are refreshed after growth, including when arguments alias. A call mixing packed-array element pointers with opaque vector parameters still stays interpreted.
- Local vector literals, aliases, reassignment, nested calls and vector returns are supported. The entire eligible builder can run natively; see the example below.
- Native appends stop at 4,194,304 elements. A call that reaches that limit, or fails after appending, restores the original lengths before the VM retries it. `--memory-limit` limits compilation, not runtime allocation; the VM fallback can grow beyond the native cap.

## Performance rules

> [!tip] Put hot loops inside functions. A top-level loop is compiled only when very simple; a loop that indexes `table["columns"][name]` is not. A simple top-level loop can be substantially slower than the same loop body placed in a function; profile your workload with `scripts/bench_compiler.py` instead of relying on one machine's timings.

- Use packed arrays for model parameters and large numeric data.
- Closures (lambdas/comprehensions inside functions) are never compiled natively.
- Functions that write module variables stay interpreted.
- A local variable named like a builtin (`exp`, `log`, …) shadows the native builtin; rename it. See [[Known Quirks]].

## Backend, cache and debugging

```bash
csyc build --no-native                 # disable native compilation
csyc build main.csy --native-exe -o app # experimental strict native-only executable
```

Environment variables:

| Variable | Meaning |
|---|---|
| `CSY_NO_NATIVE_JIT=1` | Disable JIT; also gives exact lines for native runtime errors |
| `CSY_NATIVE_BACKEND=c\|x64` | Choose C or the own x86-64 backend (x64 falls back to C) |
| `CSY_JIT_CACHE_DIR=/path` | Cache directory; default is a per-user directory under `/tmp` |
| `CSY_JIT_CACHE_SALT=text` | Added to the cache key |
| `CSY_NATIVE_STATS=1` | Print compiled variants and their call counts at exit |
| `CSY_JIT_DEBUG=1` | Debug JIT compilation |
| `CSY_JIT_STRICT_TYPES=1` | Documented upstream but not implemented in this source; do not rely on it |

`CSY_NATIVE_BACKEND=x64` may still use the C backend for variants the own backend cannot emit. To measure the own backend alone, use `CC=/nonexistent/csy-no-cc CSY_NATIVE_BACKEND=x64`; `scripts/bench.sh` uses this setting for its `x64-only` column. Inspect `CSY_NATIVE_STATS=1` to confirm that the intended `a` or `j` variant received calls.

The cache key is the generated C source. It contains no file names or line numbers, so editing unrelated lines above a native function or moving a project reuses the cached library; runtime error locations are stored in the `.cso` instead.

`scripts/native_variant_stats.py` and `scripts/bench_compiler.py` help measure what was actually compiled.

## Related

- [[17 - Compiler Usage]]
- [[11 - Packed Arrays]]
- [[Math Functions]]
- [[Known Quirks]]

## Building a vector with native push

```csy
#inc basic as bc;
func build(n):
    v = [];
    for i in thru n:
        bc::push(v, i * 2);
    ::ext
    rt v;
::ext
bc::out>build(5);
```

`build` itself now runs natively, including creation and return of its vector.
The runtime owns the storage and performs checked allocations; the native
backend emits the loop and arithmetic. No new syntax is required.

Builders can use several locals, aliases, branches, early returns and recursive
calls. For example:

```csy
func grouped(n):
    values = build(n);
    alias = values;
    bc::push(alias, 99);
    rt [values, [true, none, "done"]];
::ext
bc::out>grouped(3);  # [[0, 2, 4, 99], [true, none, "done"]]
```

Returning a vector preserves its ownership and aliases after the native call
ends. Nested vector literals and pushes preserve element types, including exact
large integers. Indexed reads check the actual element type and retry in the
VM when it differs from the inferred type. Vector arithmetic and comparisons,
packed-array returns, locals that switch between scalar and vector types, and
some mixed vector signatures still stay interpreted.

New local vectors are retained until the outer native invocation finishes.
To bound that retention, an invocation can retain at most 65,536 new or borrowed child-vector owners and
accumulate at most 64 MiB of appended local element/string payload. Capacity,
metadata and borrowed vectors are extra; this is not a hard heap limit. Reaching
either limit restores external vector writes/appends and retries in the VM.
The existing 4,194,304-element append cap also applies. Calls allocating local
vectors while exposing packed-array pointers stay interpreted because packed
writes cannot be rolled back. Parameters inferred only through forwarding to a
vector helper use ordinary-vector variants; packed inputs keep the wrapper in
the VM to preserve error call frames.

`python scripts/check_native_local_vectors.py` verifies results and native
execution for local vectors and their lifetimes in C and own x64 mode.

## Appending and indexing in one native function

```csy
#inc basic as bc;
func filter_even(src, dst, n):
    for i in thru n:
        if src[i] % 2 == 0:
            bc::push(dst, src[i] * 3);
        ::ext
    ::ext
    rt bc::len(dst);
::ext
src = bc::range(10);
dst = [];
bc::out>filter_even(src, dst, 10);
bc::out>dst;
```

You can also update existing elements while appending to the same vector.
Aliases and native calls that grow the vector on the right side of an indexed
compound assignment preserve VM behavior. If a later access or calculation
fails, CSy restores original elements and lengths before retrying in the VM.
The supported numeric variants still check element tags; unsupported type
combinations use the VM.


## Boolean elements, nested access and mutation helpers

Both backends can read boolean elements without converting them to integers,
and can assign booleans or ordinary vectors to indexed slots. The runtime
journals the old `Value` before replacement, preserving reference ownership and
rollback even when replacing a numeric element or a child vector.

```csy
func toggle(flags):
    flags[0] = !flags[0];
::ext
func replace_child(rows):
    child = rows[0];
    rows[0] = [99];
    bc::push(child, 7);  # child remains alive after replacement
    rt child;
::ext
flags = [true];
toggle(flags);                 # native helper returns none
bc::out>replace_child([[1]]);   # [1, 7]
```

`CSY_NATIVE_STATS=1` uses `b` for boolean-element vector parameters and `v`
for nested vectors with the integer-row hint. Float and boolean rows and a
third level of nesting have their own signatures. Both chained access and a
local such as `child = rows[i]` can use these type hints.

```csy
func last_in_row(rows, i):
    rt rows[i][-1];
::ext
func scale_first(rows):
    rows[0][0] *= 2.0;
    rt rows[0][0];
::ext
bc::out>last_in_row([[1.25], [2.75]], 1);  # 2.75
bc::out>scale_first([[1.25], [2.75]]);     # 2.5
```

The compiler infers a hint from local literals and pushes. For parameters,
dispatch inspects the first row and checks the actual tag at each access.
An unexpected tag or out-of-bounds index restores native mutations before the
VM retries. The child stays alive even if evaluating a later index or the
right-hand side replaces it in its parent.

Hints cover up to three dimensions with integer, float, or boolean leaves.
Root variants for the additional shapes are generated within the existing
specialization budget, with integer scalar arguments. Mixed rows, empty first
rows, deeper access, and other signatures can fall back to the VM. Guarded reads and writes of string elements can now run natively as described below.

Functions can return `none` by reaching their end, using `rt;`, or using
`rt none;`. Their results may be ignored, stored in a consistently-`none` local,
or forwarded by another return. Mixed `none`/value return paths, `none` arguments
and operations on `none` remain interpreted. Calls to these helpers while
exposing packed-array pointers also stay interpreted to preserve error frames;
a direct packed-array helper can still be native.

`python scripts/check_native_vector_elements.py` checks all three features and
requires the intended functions to finish natively, rather than merely attempt
a native call before retrying in the VM. Rebuild older `.cso` files to receive
the new native code; the current x64 image format is v13, or v14 for images
that create `f64_array` values.


## Vector conditions and output

Both backends can compile `if v:`, `while v:`, `!v`, and `bc::bool(v)`.
An empty vector is false. Every nonempty vector is true, including `[false]`
and `[none]`. Native code reads the current length, so a condition sees
changes made through an alias. An eligible parameter used only as a condition
can also call the runtime truth test directly.

```csy
#inc basic as bc;
func report(values):
    if !values:
        bc::out>"empty";
        rt 0;
    ::ext
    bc::out>"first: ">values[0];
    rt bc::len(values);
::ext
bc::out>report([7]);
```

Logical operators keep their short-circuit behavior. Expressions that return
a vector operand, such as `true && v`, still use the VM.

A qualified `bc::out>` statement can print numbers, booleans, `none`, ordinary
vectors, strings, and dictionaries inside an eligible native function. Output chains
evaluate and format pieces from left to right. A vector printed before being
modified retains its earlier display text.

Text from a native invocation is buffered until the call succeeds. If the
invocation fails or the buffer would exceed 64 KiB, CSy restores vector
mutations and reruns the call in the VM, which emits the output once. The timing
of visible output can therefore differ from an interpreted call. Calls with
packed-array pointers, output aliases, direct `out(...)` calls, input, and
arbitrary VM-only calls stay interpreted.


## Strings in native functions

Eligible functions can pass, store, and return strings, including string
literals and values returned by another native function. Both backends support
`+`, local `+=`, string comparisons, truth tests, `bc::len(s)`, and character
indexing on a string variable. The runtime counts UTF-8 characters and handles
negative indices the same way in both execution modes.

```csy
#inc basic as bc;
func heading(words):
    saved = words[0];
    words[0] = saved + "!";
    rt saved[-1];
::ext
bc::out>heading(["café"]);  # é
```

A vector with string elements can be read, updated, and grown inside an
eligible native function. The runtime keeps a copy of a retrieved value while
the native call uses it, so replacing or moving the original slot is safe.
`CSY_NATIVE_STATS=1` shows string parameters as `S` and string-element vector
parameters as `s`. Individual reads still check the actual element type.

String specialization is bounded. The additional root signatures cover up to
three user arguments, with limited combinations of other parameter types.
Computed receivers, mixed string and scalar values, nested string element
shapes, string slicing and most string builtins can still need the VM. A
native invocation can retain up to 65,536 string values and 64 MiB of string
payload. Reading characters with `s[i]` or `for ch in s` retains one value for
each distinct character, so repeated characters do not add to either limit.
Exceeding either limit restores writes and retries in the VM.
`CSY_NATIVE_STATS=1` lists such retries under declined calls.

A function can create arrays with `bc::f64_array` directly in its body, fill them
and return them. Both native backends support this. Each name can be created
once, and other uses of the new array keep the function interpreted.

Functions with more than 1,000 locals stay interpreted. The own backend also
declines recursive functions with stack frames above 16 KiB.

## Dictionaries in native functions

Both backends support local dictionary literals, aliases, dictionary returns,
string-key reads and writes, numeric compound updates, truth tests, `bc::len`
and `bc::has`. See [[10 - Dictionaries]] for an example.

Dispatch uses the first entry as a type hint for integer, float, boolean,
string, or nested dictionary values. Empty dictionaries start with the
integer hint. Each indexed read checks the actual value type. An unexpected
value type or missing key retries the call in the VM after restoring external
mutations, including the original key order. Dictionary root signatures cover
up to three user arguments and one dictionary parameter. Typed native calls
can also pass dictionaries between functions.

A dictionary with more than 65,536 entries can be read natively. A write to an
external dictionary of that size uses the VM. The native runtime also limits
retained dictionary owners and the space charged for snapshots and inserts.
Dictionary equality, deletion, iteration, and general dictionary builtins
remain interpreted.
