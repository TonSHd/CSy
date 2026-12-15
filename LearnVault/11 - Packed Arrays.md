---
title: 11 - Packed Arrays
aliases: [Packed Arrays, f64_array, i64_array]
tags: [ai, numeric, performance, reference]
verified: 2026-11-29
---

# 11 - Packed Arrays

Packed arrays are fixed-size, contiguous, mutable numeric buffers. They store raw doubles or 64-bit integers rather than tagged `Value`s.

## Packed Float64 arrays

```csy
weights = bc::f64_array(64);
weights[3] = 0.125;
weights[4] += 0.25;
weights[-1];             # last element

result = weights + 0.5;  # new f64_array
result = weights * 2.0;
result = weights * other_weights; # same length
```

- Fixed size; `bc::push` cannot grow them.
- Elementwise `+`, `-`, `*`, `/` work with scalars or equal-length arrays.
- Negative indices count from the end.
- Assignment shares the buffer; use `bc::copy(a)` for an independent copy.
- Native numeric functions can read, write and update an `f64_array` parameter; see [[Native JIT]].

## Packed Int64 arrays

```csy
values = bc::i64_array(3);        # initial value defaults to 0
values_with_default = bc::i64_array(100, 0);

values[0] = 9007199254740993;     # exact 64-bit integer
values[1] = 4;
values[2] = 5;
```

`bc::i64_array(length[, initial_value])` keeps values exact across the full signed 64-bit range. Like `f64_array`, it has fixed size and can be used by native numeric functions.

`bc::copy` gives both packed array types independent buffers.

## Checkpoint files (`.csyf64`)

```csy
bc::save_f64("model.csyf64", weights); # returns true
loaded = bc::load_f64("model.csyf64");
```

Format: 8-byte magic header, 8-byte little-endian count, raw little-endian doubles, 8-byte xxHash64 checksum. A 1000-value array is 8,024 bytes.

- Saves write a temporary file and rename it, so an ordinary failed save keeps the previous checkpoint. There is no durability/`fsync` guarantee; a hard kill or crash can leave a `.tmp.<pid>` file or fail to preserve the newest checkpoint.
- Maximum 134,217,728 values; old text format loads up to 16 million.
- Old text format cannot hold `NaN` or infinity.
- `bc::pi_digits` needs GMP at build time; see [[Compiler Internals]].

## Supported builtins

Elementwise math returns a new `f64_array`.

| Builtin | Result |
|---|---|
| `bc::len`, `bc::sum`, `bc::mean` | `int`, `float`, `float` |
| `bc::min(a)`, `bc::max(a)` | `float` |
| `bc::std(a)`, `bc::var(a)` | `float` |
| `bc::slice`, `bc::copy`, `bc::shuffle` | new `f64_array` |
| `bc::sqrt`, `exp`, `log`, `sin`, `cos`, … | new `f64_array` |
| `bc::softmax`, `bc::argmax` | new `f64_array` / vector |
| `bc::sort`, `bc::reverse` | new `f64_array` |
| `bc::shape` | `[length]` |
| `bc::dot` | `float` |
| `bc::join` | string |
| `a + b`, `a * b`, … | new `f64_array` |
| `bc::push` | error: fixed size |
| `bc::map`, `bc::filter`, `bc::reduce` | need a vector |

Convert nested vectors with `bc::to_f64(v)` or `bc::to_i64(v)`.

## Vector vs packed array

| Feature | Vector | Packed array |
|---|---|---|
| Size | Dynamic | Fixed |
| Storage | Tagged values | Raw doubles/integers |
| Performance | Slower VM iteration | Fast, JIT-friendly |
| AI usage | Convenient | Optimized |
| Heterogeneous values | Yes | No |

## AI usage

```csy
W1 = bc::f64_array(64 * 128);
b1 = bc::f64_array(128);
W2 = bc::f64_array(128 * 10);
b2 = bc::f64_array(10);

loss = ai::mlp_train(X, Y, W1, b1, W2, b2,
                     batch, input_width, hidden_width, output_width,
                     epochs, learning_rate, "sigmoid", "mean");
bc::save_f64("trained_w1.csyf64", W1);
```

See [[13 - AI Operations - Basics]] and [[AI - Compiled Models]].

> [!tip] Hot numeric loops should be inside plain functions over packed arrays. Closures that capture them are never compiled natively.

## Troubleshooting cue

- `bc::push` on array → convert to vector or preallocate a larger packed array.
- Checkpoint rejected → header, size or checksum mismatch; old text limit is 16M values.
- Assignment shares the packed array buffer. Use `bc::copy` when you need an independent array.

## Next

Continue with [[12 - Built-in Functions]] or [[Native JIT]].
