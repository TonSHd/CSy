import json
import os
import subprocess
import sys

import numpy as np


def run(csyc, directory, probe, extra=()):
    cases = os.path.join(directory, "cases.json")
    proc = subprocess.run([csyc, probe, "--", directory, cases, *extra], capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout[-2000:])
        print(proc.stderr[-4000:])
        raise SystemExit("probe failed with status %d" % proc.returncode)
    return json.loads(proc.stdout)


def check(csyc, directory, probe, tolerance, extra=(), strict_generate=True):
    expected = json.load(open(os.path.join(directory, "expected.json")))
    if extra and extra[1] in ("8", "4"):
        quant = expected["quant"][extra[1]]
        expected = {"encode": expected["encode"], "logits": quant["logits"], "generate": quant["generate"]}
    got = run(csyc, directory, probe, extra)
    bad = 0
    for want, have in zip(expected["encode"], got["encode"]):
        if want["ids"] != have:
            bad += 1
            print("ENCODE MISMATCH", repr(want["text"]))
            print("  want", want["ids"])
            print("  got ", have)
    print("encode: %d cases, %d mismatches" % (len(expected["encode"]), bad))
    worst = 0.0
    for want, have in zip(expected["logits"], got["logits"]):
        a = np.array(want["last"])
        b = np.array(have)
        diff = float(np.max(np.abs(a - b)))
        scale = float(np.max(np.abs(a)))
        worst = max(worst, diff)
        top = int(np.argmax(a)) == int(np.argmax(b))
        print("logits %-40r max|diff|=%.2e scale=%.2f argmax_match=%s" % (want["text"][:38], diff, scale, top))
        if diff > tolerance * max(scale, 1.0) or not top:
            bad += 1
    gen_ok = expected["generate"]["decoded"] == got["generate"]
    print("generate match:", gen_ok)
    if not gen_ok and strict_generate:
        print("  want", repr(expected["generate"]["decoded"]))
        print("  got ", repr(got["generate"]))
        bad += 1
    return bad


if __name__ == "__main__":
    csyc = sys.argv[1]
    root = sys.argv[2]
    probe = os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe.csy")
    total = 0
    args = sys.argv[3:]
    device = []
    tolerance = 1e-3
    strict = True
    if args and args[0].startswith("--device="):
        spec = args.pop(0)[len("--device="):]
        kind, bits = spec.split(":")
        device = [kind, bits]
        tolerance = 3e-3 if bits == "16" or os.environ.get("CSY_LLM_BATCH") == "1" else 6e-2
        strict = True
    names = args if args else ["plain", "nested"]
    for name in names:
        print("==", name, device)
        total += check(csyc, os.path.join(root, name), probe, tolerance, device, strict)
    print("FAILED" if total else "PASSED")
    sys.exit(1 if total else 0)
