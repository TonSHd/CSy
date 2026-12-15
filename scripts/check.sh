#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
csyc="${CSYC:-$root/csyc}"
if [[ $# -gt 1 || ($# -eq 1 && $1 != --full) ]]; then
    echo 'Usage: scripts/check.sh [--full]' >&2
    exit 2
fi
if [[ ! -x "$csyc" ]]; then
    printf 'Build CSy first or set CSYC to the compiler path (%s)\n' "$csyc" >&2
    exit 2
fi
if ! command -v python3 >/dev/null; then
    echo 'The CSy checks require Python 3' >&2
    exit 2
fi

export CSYC="$(realpath "$csyc")"
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
cp -R "$root/tests" "$work/tests"
cd "$work"
export XDG_CONFIG_HOME="$work/config" XDG_CACHE_HOME="$work/cache" XDG_DATA_HOME="$work/data"
export XDG_STATE_HOME="$work/state" CSY_JIT_CACHE_DIR="$work/jit"
export CSY_RUN_THREADS="${CSY_RUN_THREADS:-2}"
unset CSY_NO_NATIVE_JIT CSY_NATIVE_BACKEND CSY_NATIVE_STATS

read -r cc_executable _ <<< "${CC:-cc}"
has_c=false
has_x64=false
required=()
if command -v "$cc_executable" >/dev/null; then
    has_c=true
    required+=(c)
fi
if [[ "$(uname -m)" == x86_64 ]]; then
    has_x64=true
    required+=(x64)
fi
if ((${#required[@]})); then
    required+=(auto)
fi

printf '\n== Language and AI cases ==\n'
DIFTEST_REQUIRE_NATIVE="${required[*]}" bash "$root/scripts/difftest.sh" "$work/tests/cases"

printf '\n== Source workflow, artifacts, processes and tuning ==\n'
for suite in source_workflow object_integrity process tune; do
    bash "$root/tests/$suite/run.sh"
done
if $has_c; then
    bash "$root/tests/native_aot/run.sh"
    bash "$root/tests/native_cache/run.sh"
fi
if $has_c && $has_x64; then
    printf '\n== Native completion and differential stress ==\n'
    for suite in ignored_calls local_vectors vector_elements; do
        python3 "$root/scripts/check_native_$suite.py" --csyc "$CSYC" --cases "$work/tests/cases"
    done
    python3 "$root/scripts/native_stress.py" --csyc "$CSYC" --output "$work/stress"
else
    printf '\nFocused native checks require x86-64 and a C compiler.\n'
fi

printf '\n== Emulated CUDA AI ==\n'
bash "$root/scripts/cuda_emulated_check.sh"
if [[ ${1:-} == --full ]]; then
    printf '\n== LLM inference and model artifacts ==\n'
    bash "$root/scripts/llm_test.sh"
fi
printf '\nCSy checks passed\n'
