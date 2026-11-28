#!/usr/bin/env python3
import argparse
import collections
import glob
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VARIANT = re.compile(r"^  (\S+)\s+(\S+)\s+calls=(\d+)(\s+unused)?$")
DECLINE = re.compile(r"^  (\S+)\t(\S*)\t(.+?)  calls=(\d+)$")


def collect(csyc, program, cache, timeout):
    env = dict(os.environ, CSY_NATIVE_STATS="1", CSY_JIT_CACHE_DIR=cache)
    try:
        run = subprocess.run(
            [csyc, program],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=os.path.dirname(program),
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        return None
    variants, declined, mode = [], [], None
    for line in run.stderr.splitlines():
        if line.startswith("[csy-native-stats] variants"):
            mode = "v"
        elif line.startswith("[csy-native-stats] declined"):
            mode = "d"
        elif line.startswith("[csy-native-stats] summary"):
            mode = None
        elif mode == "v":
            m = VARIANT.match(line)
            if m:
                variants.append((m.group(1), m.group(2), int(m.group(3))))
        elif mode == "d":
            m = DECLINE.match(line)
            if m:
                declined.append((m.group(3), int(m.group(4))))
    return variants, declined


def main():
    parser = argparse.ArgumentParser(description="Count how many compiled native variants a set of programs actually calls.")
    parser.add_argument("programs", nargs="+", help="program files or glob patterns")
    parser.add_argument("--csyc", default=os.path.join(ROOT, "csyc"))
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--top", type=int, default=15)
    args = parser.parse_args()

    csyc = os.path.abspath(args.csyc)
    if not os.access(csyc, os.X_OK):
        print(f"csyc not found at {csyc}; build it first", file=sys.stderr)
        return 2
    files = []
    for pattern in args.programs:
        files.extend(os.path.abspath(p) for p in sorted(glob.glob(pattern)))
    work = tempfile.mkdtemp(prefix="csyc-variants-")
    per_program = []
    for index, program in enumerate(files):
        found = collect(csyc, program, os.path.join(work, str(index)), args.timeout)
        if found and found[0]:
            per_program.append((program, found[0], found[1]))

    emitted = used = 0
    by_kind = collections.Counter()
    by_kind_used = collections.Counter()
    reasons = collections.Counter()
    for _, variants, declined in per_program:
        for _, sig, calls in variants:
            kind = "float scalar parameter" if "F" in sig.split("+")[0] else "integer scalar parameters only"
            emitted += 1
            by_kind[kind] += 1
            if calls:
                used += 1
                by_kind_used[kind] += 1
        for reason, calls in declined:
            reasons[reason] += calls
    print(f"programs run: {len(files)}   with native variants: {len(per_program)}")
    if not emitted:
        return 0
    print(f"variants emitted: {emitted}   called: {used} ({100.0 * used / emitted:.1f}%)   never called: {emitted - used}")
    for kind in sorted(by_kind):
        print(f"  {kind:34} emitted {by_kind[kind]:5}   called {by_kind_used[kind]:5} ({100.0 * by_kind_used[kind] / by_kind[kind]:.0f}%)")
    if reasons:
        print("calls that ran in the VM instead: " + ", ".join(f"{r}: {c}" for r, c in sorted(reasons.items())))
    ranked = sorted(per_program, key=lambda item: -sum(1 for _, _, c in item[1] if not c))
    print(f"\n{'program':44} {'variants':>8} {'called':>7} {'never':>6}")
    for program, variants, _ in ranked[: args.top]:
        called = sum(1 for _, _, c in variants if c)
        print(f"{os.path.relpath(program, ROOT)[:44]:44} {len(variants):8} {called:7} {len(variants) - called:6}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
