---
title: 05 - Classes
aliases: [Classes, Methods, Inheritance]
tags: [language, classes, reference]
verified: 2026-11-29
---

# 05 - Classes

Classes are syntactic sugar for constructor functions returning dicts. Constructor parameters become fields.

## Basic class

```csy
#inc basic as bc;

class Dog(name, energy):
    func bark(me):
        rt me::name + " says woof!";
    ::ext
    func play(me):
        if me::energy < 10:
            rt me::name + " is too tired, and naps instead.";
        ::ext
        me::energy -= 10;
        rt me::name + " plays! Energy left: " + bc::str(me::energy);
    ::ext
::ext

d = Dog("Rex", 30);
bc::out>d::bark();
```

- `class Name(params):` defines the class.
- Methods are `func method(me): ... ::ext`.
- `me::field` is the instance field (equivalent to `me["field"]`).
- One `::ext` closes the class body.

## What a class body may contain

Only method definitions. No `var` declarations or field assignments at class level.

```csy
# Wrong
class Model(name):
    var weights = bc::f64_array(4);  # ERROR
::ext

# Right
class Model(name):
    func initialize(me):
        me::weights = bc::f64_array(4);
        me::weights[0] = 0.5;
        rt 0;
    ::ext
::ext

model = Model("DemoNet");
model::initialize();
```

Additional fields are initialized inside methods. Constructor keyword arguments work (`Point(x = 1, y = 2)`), but method defaults, `*rest` and method keyword arguments do not; see [[04 - Functions]].

## Inheritance

```csy
class Animal(name):
    func speak(me):
        rt me::name + " makes a sound";
    ::ext
    func twice(me):
        rt me::speak() + ", " + me::speak();
    ::ext
::ext

class Dog(name, tricks) extends Animal(name):
    func speak(me):
        rt me::name + " barks";
    ::ext
::ext

d = Dog("Rex", 3);
bc::out>d::speak();   # Rex barks
bc::out>d::twice();   # Rex barks, Rex barks
```

- Base arguments go after the base name: `extends Animal(name)`.
- Use derived parameter names in the base argument list.
- One base class only; chains such as `C extends B extends A` work.
- A same-named method replaces the base method, including when called from base methods.
- A class may not extend itself directly or transitively.
- A wrong base argument count is a semantic **error**, not a warning.
- The base class may be declared above or below the derived class.

## Troubleshooting cue

- `expected a method ('func ...') inside class` → remove class-level `var`/assignments and initialize fields in a method.
- `default values and '*' parameters aren't supported on class methods` → pass method arguments positionally.
- Base-class arity error in `extends Animal(...)` → fix the base argument list; this is a compile error, not a warning.
- `me::field` missing → the field must be a constructor parameter or assigned in a method first.

## Next

Continue with [[06 - Module Imports]], then [[07 - Operators]].
