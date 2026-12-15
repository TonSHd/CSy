---
title: 10 - Dictionaries
aliases: [Dictionaries, Dicts, Records]
tags: [language, dictionaries, reference]
verified: 2026-12-07
---

# 10 - Dictionaries

Dictionaries (records) are key → value stores that preserve insertion order.

## Basics

```csy
tally = {"rested": 0, "tired": 0};
tally["rested"] += 1;

person = {"name": "Alice", "age": 30};
bc::out>person["name"];

nested = {"user": {"name": "Bob", "id": 42}};
nested["user"]["id"];
```

- Assigning an existing key keeps its original position.
- Removing and re-adding a key moves it to the end.
- Printing, `bc::keys`, `bc::values`, `bc::items`, `bc::dict_merge` and JSON output follow insertion order.

## Operations

```csy
bc::keys(person);        # ["name", "age"]
bc::values(person);      # ["Alice", 30]
bc::items(person);       # [["name", "Alice"], ["age", 30]]
bc::has(person, "name"); # true
bc::contains(person, "name"); # same as has for dicts
bc::get(person, "nick", "none"); # default when missing

gone = bc::remove(tally, "tired");  # removes key and returns value; error if missing
merged = bc::dict_merge(dict1, dict2); # second overrides first
```

## Field access

```csy
person["name"];   # always works
person.name;      # works for string keys, but emits a deprecation warning
me::field;        # class field; equivalent to me["field"]
```

> [!warning] Prefer `::` or `["key"]` over `.`. The dot form is retained for compatibility and warns.

## Dicts and classes

Classes desugar to dicts:

```csy
class Dog(name):
    func bark(me):
        rt me::name + " says woof!";
    ::ext
::ext

d = Dog("Rex");
# internally {"name": "Rex", "bark": <function>}
```

See [[05 - Classes]].

## Equality and copying

- `==`/`!=` compare dicts by contents, recursively.
- Assignment aliases the same dict: `b = a; b["k"] = 1;` also changes `a`.
- Use `bc::copy(a)` for an independent copy of nested vectors, dicts and packed arrays. See [[11 - Packed Arrays]].
- A dict containing itself cannot be compared.

## Dictionaries in native functions

```csy
#inc basic as bc;
func tally_hits(counts, n):
    for i in thru n:
        counts["hits"] += 1;
    ::ext
    rt counts;
::ext

bc::out>tally_hits({"hits": 0, "misses": 0}, 1000);
```

Eligible native functions can create and return dictionaries, look up and
write string keys, apply numeric compound assignments, and use `bc::has`,
`bc::len`, and truth tests. Aliases still share changes, and replacing an
entry keeps its position.

Indexed reads use a type hint and check the actual value at each access. A
read of a differently typed entry can retry in the VM. See [[Native JIT]] for
the specialization and rollback rules.

## Troubleshooting cue

- `has no member`/index error → check key spelling and whether the key was inserted.
- `person.name` warning → use `person["name"]`.
- A value changed unexpectedly → look for aliasing and use `bc::copy`.

## Next

Continue with [[11 - Packed Arrays]] or [[15 - Special Syntax]].
