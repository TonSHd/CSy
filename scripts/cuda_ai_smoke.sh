#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
command -v nvidia-smi >/dev/null || { echo "nvidia-smi is required for the CUDA AI smoke test" >&2; exit 2; }
nvidia-smi -L >/dev/null
gpu_name="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
[[ -f "$root/third_party/csy_ai_cuda/libcsy_ai_cuda.so" ]] || {
    echo "CUDA AI plugin is missing; run 'make cuda' first" >&2
    exit 2
}

run_csy() {
    local file="$1" status=0
    RUN_OUTPUT="$(cd "$root" && ./csyc "$file" 2>&1)" || status=$?
    printf '%s\n' "$RUN_OUTPUT"
    if [[ "$status" -ne 0 ]]; then
        echo "$file exited with status $status" >&2
        exit 1
    fi
}

run_csy examples/ml/train_persistent_gpu_mlp.csy
output="$RUN_OUTPUT"
clean="$(printf '%s\n' "$output" | sed '/^\[csy\]/d')"
true_count="$(printf '%s\n' "$clean" | grep -c '^true$' || true)"
[[ "$true_count" -eq 36 ]] || { echo "CUDA/CPU parity, loss decrease, clipping, AdamW/momentum accumulation, memory, checkpoint replay, dense-stack, residual-graph, or classification assertion failed" >&2; exit 1; }
grep -Fxq 'cuda' <<<"$clean" || { echo "CSy trainer did not report the CUDA backend" >&2; exit 1; }
grep -Fxq "$gpu_name" <<<"$clean" || { echo "CSy trainer device does not match nvidia-smi" >&2; exit 1; }
grep -Fxq '40' <<<"$clean" || { echo "the persistent CUDA trainer did not complete 40 updates" >&2; exit 1; }
grep -Fxq '41' <<<"$clean" || { echo "the restored compiled CUDA trainer did not replay update 41" >&2; exit 1; }
grep -Fxq '10' <<<"$clean" || { echo "the three-layer CUDA trainer did not complete 10 updates" >&2; exit 1; }
grep -Fxq '20' <<<"$clean" || { echo "the CUDA classifier did not complete 20 updates" >&2; exit 1; }
run_csy examples/ml/check_cuda_graph_parity.csy
parity_output="$RUN_OUTPUT"
parity_clean="$(printf '%s\n' "$parity_output" | sed '/^\[csy\]/d')"
parity_true="$(printf '%s\n' "$parity_clean" | grep -c '^true$' || true)"
parity_false="$(printf '%s\n' "$parity_clean" | grep -c '^false$' || true)"
[[ "$parity_false" -eq 0 && "$parity_true" -eq 28 ]] || { echo "CPU/CUDA parity or device-memory assertion failed ($parity_true true, $parity_false false of 28)" >&2; exit 1; }
run_csy examples/ml/check_cuda_lm_parity.csy
lm_output="$RUN_OUTPUT"
lm_ok="$(printf '%s\n' "$lm_output" | grep -c '^ok  ' || true)"
lm_fail="$(printf '%s\n' "$lm_output" | grep -c '^FAIL' || true)"
[[ "$lm_fail" -eq 0 && "$lm_ok" -eq 28 ]] || { echo "CPU/CUDA language-model parity assertion failed ($lm_ok passed, $lm_fail failed of 28)" >&2; exit 1; }
run_csy examples/ml/check_cuda_layers_parity.csy
layers_output="$RUN_OUTPUT"
layers_ok="$(printf '%s\n' "$layers_output" | grep -c '^ok  ' || true)"
layers_fail="$(printf '%s\n' "$layers_output" | grep -c '^FAIL' || true)"
[[ "$layers_fail" -eq 0 && "$layers_ok" -eq 38 ]] || { echo "CPU/CUDA layer parity assertion failed ($layers_ok passed, $layers_fail failed of 38)" >&2; exit 1; }
run_csy examples/ml/accept_gpu_multimodal.csy
accept_output="$RUN_OUTPUT"
accept_fail="$(printf '%s\n' "$accept_output" | grep -c '^FAIL' || true)"
[[ "$accept_fail" -eq 0 ]] && grep -Fxq 'GPU acceptance passed' <<<"$accept_output" || { echo "GPU multimodal acceptance failed" >&2; exit 1; }
grep -Fq "device $gpu_name" <<<"$accept_output" || { echo "acceptance device does not match nvidia-smi" >&2; exit 1; }
echo "CUDA AI smoke test passed"
