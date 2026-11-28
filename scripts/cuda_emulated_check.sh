#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
[[ -x "$root/csyc" ]] || { echo "build csyc first" >&2; exit 2; }
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
"$root/tests/cuda_emu/build.sh" "$work" >/dev/null 2>&1
export CSY_AI_CUDA_LIBRARY="$work/libcsy_ai_cuda.so"
cd "$root"

graph="$(./csyc examples/ml/check_cuda_graph_parity.csy 2>&1)"
[[ "$(printf '%s\n' "$graph" | grep -c '^true$' || true)" -eq 32 && "$(printf '%s\n' "$graph" | grep -c '^false$' || true)" -eq 0 ]] || { echo "graph parity failed on the emulated device" >&2; exit 1; }
lm="$(./csyc examples/ml/check_cuda_lm_parity.csy 2>&1)"
[[ "$(printf '%s\n' "$lm" | grep -c '^ok  ' || true)" -eq 28 && "$(printf '%s\n' "$lm" | grep -c '^FAIL' || true)" -eq 0 ]] || { echo "language-model parity failed on the emulated device" >&2; exit 1; }
layers="$(./csyc examples/ml/check_cuda_layers_parity.csy 2>&1)"
[[ "$(printf '%s\n' "$layers" | grep -c '^ok  ' || true)" -eq 57 && "$(printf '%s\n' "$layers" | grep -c '^FAIL' || true)" -eq 0 ]] || { echo "layer parity failed on the emulated device" >&2; exit 1; }
accept="$(./csyc examples/ml/accept_gpu_multimodal.csy 2>&1)"
[[ "$(printf '%s\n' "$accept" | grep -c '^FAIL' || true)" -eq 0 ]] && grep -Fxq 'GPU acceptance passed' <<<"$accept" || { echo "acceptance example failed on the emulated device" >&2; exit 1; }
echo "emulated CUDA check passed"
