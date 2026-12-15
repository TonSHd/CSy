---
title: Process and Shell
aliases: [process module, shell module]
tags: [module, process, troubleshooting]
verified: 2026-11-29
---

# Process and Shell

The imported `proc::` / `sh::` namespaces are the supported, compile-time-checked surface. The underlying process and shell builtins are registered globally in the VM; the import controls namespace validation and the documented approval workflow. See [[Compiler Internals]].

```csy
#inc process as proc;
#inc shell as sh;

result = proc::run("printf", ["hello"]);
script_result = sh::run("printf 'hello from Bash'");
exit_status = sh::interactive();
```

- `process::run(program, arguments, options?)` executes the program directly with an argument vector; it does **not** parse shell syntax.
- `shell::run(script, options?)` runs a non-interactive Bash script with `/bin/bash --noprofile --norc -c`. Use it for pipes and redirection.
- `shell::interactive()` starts an interactive Bash session and returns its exit status. It needs a real terminal.

## Options and result

Both option dictionaries accept:

| Key | Meaning |
|---|---|
| `cwd` | Working directory |
| `env` | String-to-string environment overrides |
| `timeout_ms` | `0` means no timeout; maximum `604800000` |
| `stream` | Also write captured output to the terminal |

Unknown options and invalid values are errors. The result is:

```csy
result["stdout"];
result["stderr"];
result["status"];
result["timed_out"];
```

Captured output is capped at **64 MiB total**. A timeout reports `status` `124`.

## Approval prompts

Each new external-command call site asks for approval while compiling:

```text
warning: <location>: this call can run an external command, including commands that modify or delete data or change system state
  1. I know what I'm doing.
  2. NO!
  3. I know what I'm doing. DON'T warn me again in THIS project directory
Choose 1, 2, or 3:
```

- `1` approves the call site; `2` denies it and stops compilation; `3` trusts the project directory.
- Approvals live in `$XDG_CONFIG_HOME/csyc/command-trust` or `~/.config/csyc/command-trust`, **not** in the project or `.csp`.
- A compiled object run without a matching local approval asks again.
- Commands recognized as `sudo`, `sudoedit`, `doas`, `pkexec`, `run0` or `su` need two runtime `y`/`yes` confirmations, including through wrappers such as `env`, `nice`, `timeout` or `xargs`, or when named inside shell/interpreter text. Wrapper/interpreter detection is broader than the examples.

### Why approvals expire

An approval is keyed to the canonical project root plus a site hash made from the source fingerprint, line, column and builtin name. Editing a call site (or moving it to another line/column) changes the key, while moving the project changes the root key. A `csyc run file.cso` that decides to rebuild from source also re-runs approval checks; see [[17 - Compiler Usage]] and [[Compiler Internals]].

> [!warning] The privilege check is best-effort, not a security boundary. It recognizes only some forms and can be bypassed by interactive shell wrappers. It does not make a destructive command safe.

## Related

- [[06 - Module Imports]]
- [[17 - Compiler Usage]]
- [[MOC - Troubleshooting]]
