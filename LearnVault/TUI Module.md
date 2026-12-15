---
title: TUI Module
aliases: [Terminal UI, tui, Module TUI]
tags: [module, terminal]
verified: 2026-11-29
---

# TUI Module

Terminal control without external libraries. Always available; no dependencies.

```csy
#inc tui;
```

## Screen and cursor

```csy
tui::clear();
tui::goto(row, col);
tui::hide_cursor(); tui::show_cursor();
tui::alt_screen_on(); tui::alt_screen_off();
tui::flush();
```

## Styling

```csy
tui::bold(); tui::dim(); tui::reset();
tui::color(code);               # generic SGR escape hatch
tui::rgb(r, g, b);              # foreground true colour; components clamp to 0..255
tui::bg_rgb(r, g, b);           # background true colour; components clamp too
```

## Size and input

```csy
rows = tui::rows(); cols = tui::cols();
size = tui::size();             # [rows, cols]
tui::raw_on(); tui::raw_off();  # character-at-a-time input, no echo
key = tui::key();               # non-blocking; "" if none
```

> [!tip] Restoration is registered when cursor-hiding, alternate-screen or raw-mode functions are called: `atexit` covers normal exit, and handlers cover `SIGINT` / `SIGTERM` (including Ctrl+C). Other signals or abnormal termination are not guaranteed. Works on any Unix-like system with POSIX termios.

## Related

- [[06 - Module Imports]]
- [[12 - Built-in Functions]]
