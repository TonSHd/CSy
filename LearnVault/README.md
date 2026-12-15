---
title: LearnVault
aliases: [CSy Vault, Vault README]
tags: [meta, index]
verified: 2026-12-06
---

# LearnVault

Learn CSy from its first program through packed arrays, datasets, and AI models.
Open `LearnVault/` as an Obsidian vault or use the links below from a repository browser.

## Start here

- **New to CSy?** Build the compiler and run a [first program](00%20-%20Getting%20Started.md). Then follow the [study path](MOC%20-%20Study%20Path.md).
- **Already writing CSy?** Open the [quick reference](Quick%20Reference.md), [topic index](_Index.md), or [troubleshooting guide](MOC%20-%20Troubleshooting.md).
- **Ready to practice?** Try the [study exercises](Study%20Exercises.md) and run the programs in the [local examples map](Local%20Examples%20Map.md).
- **Working on the compiler?** Use the [compiler internals guide](Compiler%20Internals.md) for the source map and build stages.

## Conventions

- **Numbered notes (00–20)** are the core language path; unnumbered notes are reference, troubleshooting, cookbook and study-aid notes.
- Notes use YAML frontmatter for tags and a `verified` date. A `source` field is optional when a note points to specific implementation files or examples.
- `> [!warning]` means a rule that commonly causes compile/runtime errors.
- `> [!tip]` means a performance or ergonomics recommendation.
- `> [!question]` marks a claim that could not be confirmed from the compiler source (see [[Compiler Internals]]).
- Code fences use `csy` for CSy, `bash` for shell, `toml` for project files.
- The links on this page also work from a repository browser. Topic notes use Obsidian WikiLinks.

## How to use it for study

- Read notes in the order given by [[MOC - Study Path]]; the core numbered path and selected study notes end with "Next".
- Use Obsidian's graph view to see how syntax, builtins and AI topics connect.
- Use the outline pane: each note has short, scannable headings.
- Work through [[Study Exercises]]: predict the output, run it with a fresh compiler, then explain the result.
- Use [[Local Examples Map]] to find canonical programs and negative tests already in the repository.

## How to use it for troubleshooting

- Start from [[MOC - Troubleshooting]] and match the error message or symptom.
- Check [[Known Quirks]] and [[20 - Common Errors]] for known rules and mistakes.
- Read how diagnostics are formatted in [[Reading Diagnostics]] to find the exact line and fix hint.
- Confirm behavior with a minimal `.csy` file when a note and the compiler disagree; then update the note.

## Scope and source of truth

- LearnVault is the documentation source of truth for CSy. When behavior changes, update the relevant note in the same change.
- Check claims against the compiler sources in `src/` and, where possible, with the locally built `csyc`.
- The installed `/usr/bin/csyc` may be an older release than the source tree; trust the locally built compiler described in [[Compiler Internals]].

## Maintenance

When updating a note: keep the code examples runnable, keep links valid, and update the `verified` field. If the note depends on a specific implementation detail, name the relevant source file in its text.
