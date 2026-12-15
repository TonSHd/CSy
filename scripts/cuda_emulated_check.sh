#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
csyc="$(realpath "${CSYC:-$root/csyc}")"
[[ -x "$csyc" ]] || { echo "build csyc first" >&2; exit 2; }
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
if ! bash "$root/tests/cuda_emu/build.sh" "$work" >"$work/build.log" 2>&1; then
    cat "$work/build.log" >&2
    exit 1
fi
export CSY_AI_CUDA_LIBRARY="$work/libcsy_ai_cuda.so"
mkdir "$work/tests"
cp -R "$root/tests/fixtures" "$work/tests/fixtures"
cd "$work"

graph="$("$csyc" "$root/examples/ml/check_cuda_graph_parity.csy" 2>&1)" || { printf '%s\n' "$graph" >&2; exit 1; }
[[ "$(printf '%s\n' "$graph" | grep -c '^true$' || true)" -eq 32 && "$(printf '%s\n' "$graph" | grep -c '^false$' || true)" -eq 0 ]] || { echo "graph parity failed on the emulated device" >&2; exit 1; }
lm="$("$csyc" "$root/examples/ml/check_cuda_lm_parity.csy" 2>&1)" || { printf '%s\n' "$lm" >&2; exit 1; }
[[ "$(printf '%s\n' "$lm" | grep -c '^ok  ' || true)" -eq 28 && "$(printf '%s\n' "$lm" | grep -c '^FAIL' || true)" -eq 0 ]] || { echo "language-model parity failed on the emulated device" >&2; exit 1; }
layers="$("$csyc" "$root/examples/ml/check_cuda_layers_parity.csy" 2>&1)" || { printf '%s\n' "$layers" >&2; exit 1; }
[[ "$(printf '%s\n' "$layers" | grep -c '^ok  ' || true)" -eq 57 && "$(printf '%s\n' "$layers" | grep -c '^FAIL' || true)" -eq 0 ]] || { echo "layer parity failed on the emulated device" >&2; exit 1; }
accept="$("$csyc" "$root/examples/ml/accept_gpu_multimodal.csy" 2>&1)" || { printf '%s\n' "$accept" >&2; exit 1; }
[[ "$(printf '%s\n' "$accept" | grep -c '^FAIL' || true)" -eq 0 ]] && grep -Fxq 'GPU acceptance passed' <<<"$accept" || { echo "acceptance example failed on the emulated device" >&2; exit 1; }
echo "emulated CUDA check passed"
