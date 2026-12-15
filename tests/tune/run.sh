#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
csyc="${CSYC:-$root/csyc}"
work="$(mktemp -d /tmp/csyc-tune-tests.XXXXXX)"
trap 'rm -rf -- "$work"' EXIT
export HOME="$work/home"
export XDG_CACHE_HOME="$work/home/.cache"
export CSY_JIT_CACHE_DIR="$work/jit"
mkdir -p "$HOME"
unset CSY_AI_TUNE_FILE CSY_AI_ISA CSY_AI_THREAD_MIN_WORK CSY_RUN_THREADS

cases="ai_matmul ai_gradcheck ai_mlp_fused ai_graph_grad ai_graph_equiv ai_graph_fused"

same_output() {
    local name="$1"
    "$csyc" "$root/tests/cases/$name.csy" 2>/dev/null >"$work/$name.out"
    diff -u "$root/tests/cases/$name.expected" "$work/$name.out" >/dev/null
}

all_same() {
    local label="$1" name
    for name in $cases; do
        if ! same_output "$name"; then
            printf 'tune test failed: %s differs (%s)\n' "$name" "$label" >&2
            exit 1
        fi
    done
}

tune_file="$work/tune.txt"
"$csyc" tune --quick --file "$tune_file" >"$work/tune.out"
if grep -q 'nothing to tune' "$work/tune.out"; then
    printf 'tune tests skipped: this machine has no generated kernels\n'
    exit 0
fi
head -n 1 "$tune_file" | grep -qx 'csyc-ai-tune 1'
grep -q '^cpu ' "$tune_file"
grep -q '^isa ' "$tune_file"
test "$(grep -c '^kernel ' "$tune_file")" -ge 2

all_same "default settings"

export CSY_AI_TUNE_FILE="$tune_file"
"$csyc" doctor | grep -q 'AI kernels: .*tuned for this CPU'
all_same "tuned file"

printf 'not a tuning file\n' >"$work/garbage.txt"
export CSY_AI_TUNE_FILE="$work/garbage.txt"
"$csyc" doctor | grep -q 'AI kernels: .*default settings'
all_same "corrupt tuning file"

sed 's/^cpu .*/cpu SomeOtherCpu/' "$tune_file" >"$work/other.txt"
export CSY_AI_TUNE_FILE="$work/other.txt"
"$csyc" doctor | grep -q 'AI kernels: .*default settings'
all_same "tuning file from another cpu"

sed 's/^kernel \([0-9]*\) \([0-9]*\) [0-9]* /kernel \1 \2 1 /' "$tune_file" >"$work/badblock.txt"
export CSY_AI_TUNE_FILE="$work/badblock.txt"
"$csyc" doctor | grep -q 'AI kernels: .*default settings'

unset CSY_AI_TUNE_FILE
for isa in portable avx2 avx512; do
    export CSY_AI_ISA="$isa"
    all_same "kernel tier $isa"
done
unset CSY_AI_ISA

export CSY_AI_THREAD_MIN_WORK=1000
for threads in 2 4; do
    export CSY_RUN_THREADS="$threads"
    all_same "threads $threads with a small work limit"
done
unset CSY_AI_THREAD_MIN_WORK CSY_RUN_THREADS

if "$csyc" tune --quick --file /proc/no-such-folder/tune.txt >"$work/fail.out" 2>&1; then
    printf 'tune test failed: an unwritable file was accepted\n' >&2
    exit 1
fi
grep -q 'could not be saved' "$work/fail.out"
if "$csyc" tune --bogus >/dev/null 2>&1; then
    printf 'tune test failed: a bad option was accepted\n' >&2
    exit 1
fi
printf 'tune tests passed\n'
