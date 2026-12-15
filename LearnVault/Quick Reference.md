---
title: Quick Reference
aliases: [Cheat Sheet, Cheatsheet]
tags: [reference, cheat-sheet]
verified: 2026-11-29
---

# Quick Reference

One-page cheat sheet. Follow the links for rules and caveats.

## Syntax skeleton

| Concept | Form | Note |
|---|---|---|
| Import | `#inc basic as bc;` | modules: `ai`, `path`, `fs`, `process`, `shell`, `tui`, `data` |
| Alias | `using bc::out as o;` | also `using #inc as import;` |
| Connect | `#connect "lib/math.csy" as m { double; };` | namespace = file name by default |
| Statement | `x = 1;` | missing `;` is a warning, compiler inserts one |
| Block | `if x: … ::ext` | indentation is not significant |
| Function | `func f(a, b = 1): rt a + b; ::ext` | defaults last, no defaults on methods |
| Return | `rt value;` | top-level `rt` makes later code unreachable |
| Output | `bc::out>x;`, `o>"a">x;` | wrap `>` comparisons in parentheses |
| Lambda | `x => x * 2`, `lambda x: x * 2` | one expression, closure support |
| Class | `class C(a): func m(me): … ::ext ::ext` | only methods in class body |
| Try | `try: … catch e: … ::ext` | runtime errors only |
| Comment | `# …`, `#* … *#` | block needs space/newline after `#*` |

## Values

`42`, `3.14`, `"s"`, `'s'`, `r"raw"`, `f"x={x}"`, `true`, `false`, `none`, `[1,2]`, `{"k":1}`, `bc::f64_array(n)`, `bc::i64_array(n)`.

## Operators (high → low)

`call ()`, `[]`, `::` → `**` → unary `! - + ~` → `* / % //` → `+ -` → `<< >>` → `&` → `^` → `|` → ordered comparisons/`in`/`not in` → `== !=` → word `not` → `&&`/`and` → `||`/`or` → conditional → assignment.

Full list: [[07 - Operators]].

## Loops

```csy
for i in thru 5: … ::ext          # 0..4
for i in thru 2, 5: … ::ext       # 2,3,4
for i in thru 10, 0, -3: … ::ext  # 10,7,4,1
for x in items: … ::ext           # vector/array/string/dict keys
while cond: … ::ext
skip; stop;                       # continue, break
```

## Most-used builtins

| Task | Call |
|---|---|
| Print | `bc::out>x;` / `bc::write(...)` / `bc::err(...)` |
| Length | `bc::len(x)` |
| Convert | `bc::str`, `bc::int`, `bc::float`, `bc::typeof` |
| Strings | `bc::upper/lower/trim/split/join/substr/find/replace/format` |
| Vectors | `bc::push/pop/insert/remove/slice/copy/sort/reverse/concat/zip/unique` |
| Dicts | `bc::keys/values/items/get/has/remove/dict_merge` |
| Math | `bc::sqrt/pow/sin/cos/log/floor/ceil/round/abs/min/max/sum/mean` |
| Random | `bc::seed`, `bc::random`, `bc::randint`, `bc::normal`, `bc::choice`, `bc::sample`, `bc::shuffle` |
| Files | `bc::read_file/write_file/append_file/read_lines/list_dir/file_exists` |
| Errors | `bc::raise`, `bc::assert` |
| Args | `bc::args()` (pass program args after `--`) |

## AI one-liners

```csy
#inc ai as ai;
Y = ai::dense(X, W, b, batch, in_w, out_w, "relu");
Z = ai::matmul(a, b, rows, inner, cols);
g = ai::dense_backward(X, W, Y, err, batch, in_w, out_w, "linear");
ai::sgd_step(W, g[0], lr);
loss = ai::mlp_train(X, Y, W1, b1, W2, b2, n, in_w, hid, out_w, epochs, lr, "sigmoid", "mean");
t = ai::compile(ai::model(batch, width), "softmax_ce", "mean");
```

## Commands

```bash
csyc main.csy                       # compile and run
csyc build project.csp -o app.cso   # build
csyc run app.cso                    # run object
csyc build main.csy --exe -o app    # standalone executable
csyc init myapp                     # new project
csyc doctor                         # system check
csyc --version
```

## Related

- [[MOC - Study Path]]
- [[MOC - Troubleshooting]]
