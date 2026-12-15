---
title: 04 - Functions
aliases: [Functions, Function Definitions, Defaults and Rest]
tags: [language, functions, reference]
verified: 2026-11-29
---

# 04 - Functions

Functions start with `func name(params):` and end with `::ext`. Return a value with `rt`.

## Basics

```csy
func add(a, b):
    rt a + b;
::ext

func greet(name):
    bc::out>"hello, " + name;
    rt 0;              # use 0 for a void-like function
::ext

func fib(n):
    if n < 2:
        rt n;
    ::ext
    rt fib(n - 1) + fib(n - 2);
::ext
```

A direct `name(...)` call must supply exactly the required arguments; a compile-visible mismatch is a compile error. A call through a function value is a runtime error. A connected namespace call such as `math::double(1, 2)` is different: semantic analysis does not check that arity, the linker only warns, and the VM raises the real error when it runs. See [[14 - Projects and Modules]].

## Defaults and keyword arguments

```csy
func greet(name, greeting = "Hello", punct = "!"):
    rt f"{greeting}, {name}{punct}";
::ext

greet("Ana");                     # Hello, Ana!
greet("Ana", "Hi");               # Hi, Ana!
greet("Ana", punct = "?");        # Hello, Ana?
greet(punct = ".", name = "Bo");  # Hello, Bo.
```

- Parameters with defaults come last.
- Defaults must be plain literals (number, string, `true`, `false`, `none`, or containers of those).
- Each call using a default gets a fresh copy; mutable defaults do not leak between calls.
- Unknown names, duplicates, missing required arguments and extra arguments are errors.

## Variable arguments

```csy
func total(first, *rest):
    t = first;
    for x in rest:
        t += x;
    ::ext
    rt t;
::ext

total(1);        # 1
total(1, 2, 3);  # 6
```

A final `*rest` parameter collects extra positional arguments into a vector.

## Constructors vs methods

Keyword arguments work on `func`-declared functions **and constructors**, but not on class methods:

```csy
class Point(x, y):
    func translate(me, dx, dy):
        me::x += dx;
        me::y += dy;
        rt 0;
    ::ext
::ext

p = Point(x = 10, y = 20);   # constructor kwargs: OK
p::translate(0, 5);          # methods use positional args
```

> [!warning] Class methods **cannot** have default values, `*rest` parameters, or keyword arguments. A method such as `func translate(me, dx = 0, dy = 0)` with `p::translate(dy = 5)` fails with `default values and '*' parameters aren't supported on class methods`. Calls through builtins also reject keyword arguments.

See [[05 - Classes]] and [[Compiler Internals]].

## Lambdas and closures

```csy
double = lambda x: x * 2;
add = (a, b) => a + b;
square = x => x * x;
zero = () => 0;
bc::map(lambda x: x + 1, [1, 2, 3]);

func make_adder(n):
    rt lambda x: x + n;
::ext

add5 = make_adder(5);
add5(10);    # 15
```

A lambda is one expression. It can capture surrounding variables, but closures are never compiled natively; see [[Native JIT]] and [[Lambdas and Comprehensions]].

> [!tip] For hot numeric loops, keep the work in a plain function with numeric parameters and packed arrays. A local named `exp`, `log`, etc. shadows the math builtin and keeps `bc::exp(x)` interpreted.

## Troubleshooting cue

- `default values and '*' parameters aren't supported on class methods` → move defaults to a plain function or pass all method arguments positionally.
- `Unknown keyword ...` → the callee is a builtin or method, or the spelling is wrong.
- Linker warning then runtime arity error on `ns::f(...)` → connected-call arity is not a semantic error; fix the call.
- Closure is slow → it cannot be JIT-compiled.

## Next

Continue with [[05 - Classes]] or jump to [[Functional Operations]].
