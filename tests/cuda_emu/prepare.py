import re
import sys


def match_close(text, start, open_char, close_char):
    depth = 0
    i = start
    while i < len(text):
        c = text[i]
        if c == open_char:
            depth += 1
        elif c == close_char:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise SystemExit("unbalanced " + open_char)


def split_top(text):
    parts, depth, cur = [], 0, []
    for c in text:
        if c in "([{<" and c != "<":
            depth += 1
        if c in ")]}":
            depth -= 1
        if c == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(c)
    parts.append("".join(cur).strip())
    return parts


def main(source, target):
    text = open(source).read()
    text = re.sub(r"extern\s+__shared__\s+float\s+(\w+)\s*\[\s*\]\s*;", r"float* \1 = emu::shared_memory();", text)
    sync_names = {"__syncthreads"}
    for m in re.finditer(r"__device__[^;{}]*?\b(\w+)\s*\(", text):
        name = m.group(1)
        open_brace = text.find("{", m.end())
        semi = text.find(";", m.end())
        if open_brace == -1 or (semi != -1 and semi < open_brace):
            continue
        close = match_close(text, open_brace, "{", "}")
        if "__syncthreads" in text[open_brace:close] or "emu::shared_memory" in text[open_brace:close]:
            sync_names.add(name)
    fiber_kernels = set()
    for m in re.finditer(r"__global__\s+void\s+(\w+)\s*\(", text):
        name = m.group(1)
        paren = text.find("(", m.end() - 1)
        close_paren = match_close(text, paren, "(", ")")
        open_brace = text.find("{", close_paren)
        close = match_close(text, open_brace, "{", "}")
        body = text[open_brace:close]
        if any(token in body for token in sync_names):
            fiber_kernels.add(name)
    out = []
    pos = 0
    pattern = re.compile(r"(\w+)\s*<<<")
    while True:
        m = pattern.search(text, pos)
        if not m:
            out.append(text[pos:])
            break
        out.append(text[pos:m.start()])
        name = m.group(1)
        cfg_start = m.end()
        cfg_end = text.find(">>>", cfg_start)
        cfg = split_top(text[cfg_start:cfg_end])
        args_open = text.find("(", cfg_end)
        args_close = match_close(text, args_open, "(", ")")
        args = text[args_open + 1:args_close]
        grid, block = cfg[0], cfg[1]
        shared = cfg[2] if len(cfg) > 2 else "0"
        runner = "launch_fibers" if name in fiber_kernels else "launch_plain"
        out.append("emu::%s(dim3(%s), dim3(%s), %s, std::function<void()>([&]{ %s(%s); }))" % (runner, grid, block, shared, name, args))
        pos = args_close + 1
    open(target, "w").write("".join(out))
    print("fiber kernels:", sorted(fiber_kernels), file=sys.stderr)


main(sys.argv[1], sys.argv[2])
