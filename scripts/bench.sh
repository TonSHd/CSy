#!/usr/bin/env bash
set -u
root="$(cd "$(dirname "$0")/.." && pwd)"
csyc="${CSYC:-$root/csyc}"
dir="$root/tests/bench"
runs="${RUNS:-3}"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
export CSY_JIT_CACHE_DIR="$work/cache"

now() { date +%s%N; }

run_checked() {
    "$@" >/dev/null 2>"$work/sample.err" && return 0
    cat "$work/sample.err" >&2
    return 1
}

best_ms() {
    local best=-1 i t0 t1 ms
    for i in $(seq "$runs"); do
        t0=$(now)
        run_checked "$@" || return
        t1=$(now)
        ms=$(( (t1 - t0) / 1000000 ))
        if [ "$best" -lt 0 ] || [ "$ms" -lt "$best" ]; then best=$ms; fi
    done
    echo "$best"
}

prime() {
    run_checked "$csyc" "$1" || return
    CSY_NATIVE_BACKEND=c run_checked "$csyc" "$1" || return
    # A forced x64 build can use C for variants the emitter skips.
    CC=/nonexistent/csy-no-cc CSY_NATIVE_BACKEND=x64 run_checked "$csyc" "$1"
}

printf '%-12s %8s %8s %8s %8s %8s\n' case vm c x64-only auto cpp
for src in "$dir"/*.csy; do
    name="$(basename "$src" .csy)"
    prime "$src" || exit 1
    vm=$(CSY_NO_NATIVE_JIT=1 best_ms "$csyc" "$src") || exit 1
    c=$(CSY_NATIVE_BACKEND=c best_ms "$csyc" "$src") || exit 1
    x=$(best_ms env CC=/nonexistent/csy-no-cc CSY_NATIVE_BACKEND=x64 "$csyc" "$src") || exit 1
    a=$(best_ms "$csyc" "$src") || exit 1
    cpp="-"
    if [ -f "$dir/cpp/$name.cpp" ]; then
        g++ -O2 -o "$work/$name" "$dir/cpp/$name.cpp" && cpp=$(best_ms "$work/$name") || exit 1
    fi
    printf '%-12s %8s %8s %8s %8s %8s\n' "$name" "$vm" "$c" "$x" "$a" "$cpp"
done
