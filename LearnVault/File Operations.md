---
title: File Operations
aliases: [File I/O, bc files]
tags: [builtins, files, module]
verified: 2026-11-29
---

# File Operations

## Basic file I/O (bc)

```csy
bc::read_file(path);              # contents as string; none when missing
bc::write_file(path, content);
bc::append_file(path, content);
bc::read_lines(path);             # vector of lines, or none if unreadable
bc::file_exists(path);
bc::file_size(path);              # bytes
bc::list_dir(path);               # sorted names; error if unreadable
bc::is_dir(path);
bc::make_dir(path);               # creates parents too
bc::remove_file(path);            # false if missing; error for a directory
bc::rename_file(a, b);
bc::copy_file(a, b);              # overwrites target
bc::cwd(); bc::chdir("data");
```

> [!warning] `bc::read_file` on a directory is an error; on a missing file it returns `none`. Check the result before using it.

## Path and filesystem modules

```csy
#inc path as path;
#inc fs as fs;

config = path::join("settings", "app.json");
path::basename(config); path::dirname(config); path::extension(config);
path::normalize("data/../data/input.csv");  # lexical only, no symlink resolution
path::is_absolute("/var/tmp");

fs::exists(config); fs::is_file(config); fs::is_dir("data");
fs::list_dir("data"); fs::create_dir("new"); fs::remove_file("old.txt");
fs::read_file(config); fs::write_file(config, "x"); fs::append_file(config, "y"); fs::read_lines(config);
```

These functions operate on the Linux host filesystem; relative paths are relative to the process working directory. `path::extension(".env")` is empty.

> [!note] Imports and registered names
> `#inc path` / `#inc fs` enable the documented `path::` / `fs::` namespaces and their alias checks. The underlying `path_*` and `fs_*` builtins are registered at VM startup, so `path_join("data", "x")` and `bc::path_join("data", "x")` also work. Prefer the imported namespace in study code.

## Datasets and streams

For JSON, CSV, Parquet, `.bin`, text files and batch readers/writers see [[Datasets - JSON and CSV]] and [[Datasets - Parquet and Binary]].

## Environment and stdin

```csy
bc::getenv("HOME");     # none if unset
bc::setenv("MODE", "fast");
bc::input("prompt> ");  # one line, none at EOF
bc::read_stdin();       # everything remaining as one string
```

## Related

- [[06 - Module Imports]]
- [[Datasets - JSON and CSV]]
- [[16 - Error Handling]] - catching file errors
- [[20 - Common Errors]]
