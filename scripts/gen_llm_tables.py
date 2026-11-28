import os
import sys
import unicodedata

out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")


def ranges(pred):
    out = []
    start = None
    prev = None
    for cp in range(0x110000):
        if pred(chr(cp)):
            if start is None:
                start = cp
            prev = cp
        elif start is not None:
            out.append((start, prev))
            start = None
    if start is not None:
        out.append((start, prev))
    return out


def rows(items, per_line, fmt):
    cells = [fmt(x) for x in items]
    lines = []
    for i in range(0, len(cells), per_line):
        lines.append("    " + ", ".join(cells[i : i + per_line]))
    return ",\n".join(lines)


def emit_ranges(name, items):
    return "static const CodeRange %s[] = {\n%s\n};\n" % (name, rows(items, 6, lambda r: "{0x%X,0x%X}" % r))


letters = ranges(lambda c: unicodedata.category(c).startswith("L"))
marks = ranges(lambda c: unicodedata.category(c).startswith("M"))
numbers = ranges(lambda c: unicodedata.category(c).startswith("N"))
spaces = [(0x09, 0x0D), (0x20, 0x20), (0x85, 0x85), (0xA0, 0xA0), (0x1680, 0x1680), (0x2000, 0x200A),
          (0x2028, 0x2029), (0x202F, 0x202F), (0x205F, 0x205F), (0x3000, 0x3000)]

with open(os.path.join(out_dir, "llm_unicode.inc"), "w") as f:
    f.write("\n".join([emit_ranges("kLetterRanges", letters), emit_ranges("kMarkRanges", marks),
                       emit_ranges("kNumberRanges", numbers), emit_ranges("kSpaceRanges", spaces)]))


def skip(cp):
    return 0xAC00 <= cp <= 0xD7A3 or 0xD800 <= cp <= 0xDFFF


decomp = []
pool = []
for cp in range(0x110000):
    if skip(cp):
        continue
    c = chr(cp)
    d = unicodedata.normalize("NFD", c)
    if d != c:
        decomp.append((cp, len(pool), len(d)))
        pool.extend(ord(x) for x in d)

ccc = [(cp, unicodedata.combining(chr(cp))) for cp in range(0x110000) if not skip(cp) and unicodedata.combining(chr(cp))]

compose = []
for cp in range(0x110000):
    if skip(cp):
        continue
    d = unicodedata.decomposition(chr(cp))
    if not d or d.startswith("<"):
        continue
    parts = [int(x, 16) for x in d.split()]
    if len(parts) != 2 or unicodedata.normalize("NFC", chr(cp)) != chr(cp):
        continue
    compose.append((parts[0], parts[1], cp))
compose.sort()

with open(os.path.join(out_dir, "llm_nfc.inc"), "w") as f:
    f.write("static const DecompEntry kDecomp[] = {\n%s\n};\n\n" % rows(decomp, 4, lambda r: "{0x%X,%d,%d}" % r))
    f.write("static const unsigned kDecompPool[] = {\n%s\n};\n\n" % rows(pool, 8, lambda v: "0x%X" % v))
    f.write("static const CccEntry kCcc[] = {\n%s\n};\n\n" % rows(ccc, 6, lambda r: "{0x%X,%d}" % r))
    f.write("static const ComposeEntry kCompose[] = {\n%s\n};\n" % rows(compose, 4, lambda r: "{0x%X,0x%X,0x%X}" % r))

print(len(letters), len(marks), len(numbers), len(decomp), len(pool), len(ccc), len(compose))
