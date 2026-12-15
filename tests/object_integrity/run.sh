#!/usr/bin/env bash
set -eu
root="$(cd "$(dirname "$0")/../.." && pwd)"
csyc="${CSYC:-$root/csyc}"
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
export HOME="$work/home" XDG_CONFIG_HOME="$work/home/.config" CSY_NO_NATIVE_JIT=1
mkdir -p "$work/home"
cat >"$work/main.csy" <<'SRC'
#inc basic as bc;
bc::out>"object ok";
SRC
"$csyc" build "$work/main.csy" -o "$work/main.cso" >/dev/null 2>&1
[ "$("$csyc" run "$work/main.cso" 2>/dev/null)" = "object ok" ]
python3 - "$csyc" "$work/main.cso" "$work/mutated.cso" <<'PY'
import random
import hashlib
import subprocess
import sys

csyc, source, target = sys.argv[1:4]
good = open(source, "rb").read()
assert good[-64:] == hashlib.sha256(good[:-72]).hexdigest().encode()

def run(data):
    open(target, "wb").write(data)
    done = subprocess.run([csyc, "run", target], capture_output=True, text=True, timeout=30)
    return done.returncode, done.stdout, done.stderr

random.seed(11)
for _ in range(200):
    data = bytearray(good)
    data[random.randrange(len(data))] ^= 1 << random.randrange(8)
    code, out, _ = run(bytes(data))
    assert code == 1 and "object ok" not in out, "a modified object file was accepted"
for name, data in (("truncated", good[:-1]), ("trailer cut", good[:-72]), ("appended", good + b"x")):
    assert run(data)[0] == 1, name + " object file was accepted"
cleared = bytearray(good)
cleared[5] &= 0xEF
assert run(bytes(cleared))[0] == 1, "an object with the seal flag cleared was accepted"
assert "integrity check" in run(good[:80] + bytes([good[80] ^ 1]) + good[81:])[2]
PY
"$csyc" build "$work/main.csy" --legacy-object -o "$work/legacy.cso" >/dev/null 2>&1
[ "$("$csyc" "$work/legacy.cso" 2>/dev/null)" = "object ok" ]
mkdir "$work/project"
cat >"$work/project/main.csy" <<'SRC'
#inc basic as bc;
#connect "lib.csy";
bc::out>lib::answer();
SRC
printf 'func answer(): rt 1; ::ext\n' >"$work/project/lib.csy"
"$csyc" build "$work/project/main.csy" >/dev/null 2>&1
printf 'func answer(): rt 2; ::ext\n' >"$work/project/lib.csy"
touch -r "$work/project/main.cso" "$work/project/lib.csy"
[ "$("$csyc" run "$work/project/main.cso" 2>/dev/null)" = 2 ]
printf 'entry = "main.csy"\noutput = "app.cso"\n' >"$work/project/custom.csp"
"$csyc" build "$work/project/custom.csp" >/dev/null 2>&1
printf 'func answer(:\n' >"$work/project/lib.csy"
if "$csyc" run "$work/project/app.cso" >/dev/null 2>&1; then
    echo "stale object ran after a project dependency stopped parsing" >&2
    exit 1
fi
printf 'entry = "main.csy"\noutput = "app.cso"\n' >"$work/project/check.csp"
cp "$work/project/check.csp" "$work/project/log.csp"
if "$csyc" build "$work/project/log.csp" --log "$work/project/log.csp" >/dev/null 2>&1; then
    exit 1
fi
cmp "$work/project/check.csp" "$work/project/log.csp"
echo "object integrity tests passed"
