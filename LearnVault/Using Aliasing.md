---
title: Using Aliasing
aliases: [Using/Aliasing, using aliases]
tags: [language, modules]
verified: 2026-11-29
---

# Using / Aliasing

`using` creates a short compile-time name for a builtin, module member or connected name.

```csy
#inc basic as bc;
#inc ai as ai;
#connect "scripts/mathx.csy";

using bc::out as o;
using bc::len as ln;
using bc::sqrt as sq;
using ai::dense as dense;
using mathx::add as plus;

o>ln([1, 2, 3]);                  # 3
bc::out>bc::map(sq, [4.0, 9.0]);  # aliases are function values too
```

- The target is checked on the `using` line, so a typo is a compile error with a suggestion.
- A parameter, loop variable or local variable with the same name hides the alias inside that function.
- Aliases cost nothing at run time; native code treats `sq(x)` exactly like `bc::sqrt(x)`.
- Common builtins also work bare without a `using`: `len(x)`, `sqrt(x)`, `range(n)`, `isnan(x)`.

Directives themselves can be renamed per file:

```csy
using #inc as import;
import basic as bc;
bc::out>"ok";
```

See [[06 - Module Imports]] and [[14 - Projects and Modules]].

## Related

- [[06 - Module Imports]]
- [[14 - Projects and Modules]]
- [[15 - Special Syntax]]
