#!/usr/bin/env bash
set -u
root="$(cd "$(dirname "$0")/.." && pwd)"
csyc="${CSYC:-$root/csyc}"
dir="$root/tests/bench_ai"
runs="${RUNS:-5}"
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

declare -A flops=(
    [matmul_256]=671088640
    [matmul_512]=1610612736
    [matmul_1024]=4294967296
    [mlp_small]=209715200
    [mlp_medium]=3355443200
    [mlp_wide]=5998387200
    [classifier]=873000000
    [classifier_graph]=621281280
)

printf '%-14s %8s %9s\n' case ms gflops
for src in "$dir"/*.csy; do
    name="$(basename "$src" .csy)"
    run_checked "$csyc" "$src" || exit 1
    ms=$(best_ms "$csyc" "$src") || exit 1
    rate=$(awk -v f="${flops[$name]:-0}" -v ms="$ms" 'BEGIN { if (ms > 0 && f > 0) printf "%.1f", f / (ms * 1e6); else printf "-" }')
    printf '%-14s %8s %9s\n' "$name" "$ms" "$rate"
done
