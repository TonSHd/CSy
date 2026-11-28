#!/usr/bin/env bash
set -eu
root="$(cd "$(dirname "$0")/.." && pwd)"
csyc="${CSYC:-$root/csyc}"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
python3 "$root/tests/llm/make_tiny.py" "$work"
python3 "$root/tests/llm/make_tiny.py" "$work" mid
python3 "$root/tests/llm/make_tiny.py" "$work" wide
python3 "$root/tests/llm/check.py" "$csyc" "$work" plain nested mid wide
python3 "$root/tests/llm/fuzz_tokenizer.py" "$csyc" "$work/plain" 1500
for bits in 16 8 4; do
    python3 "$root/tests/llm/check.py" "$csyc" "$work" --device=emulate:$bits plain nested
done
for bits in 8 4; do
    CSY_LLM_BATCH=1 python3 "$root/tests/llm/check.py" "$csyc" "$work" --device=emulate:$bits plain nested
done
for bits in 16 8; do
    python3 "$root/tests/llm/check.py" "$csyc" "$work" --device=emulate:$bits wide
done
for model in plain nested wide; do
    for bits in 16 8 4; do
        "$csyc" "$root/tests/llm/quantize_roundtrip.csy" -- "$work/$model" "$work/$model-$bits.csyq" $bits emulate | tail -1 | grep -q '"max_logit_diff":0.0,"same_generation":true' \
            && echo "ok   quantized file $model $bits-bit loads identically" \
            || { echo "FAIL quantized file $model $bits-bit"; exit 1; }
    done
done
CSY_LLM_BATCH=1 python3 "$root/tests/llm/check.py" "$csyc" "$work" --device=emulate:8 wide
"$csyc" build "$root/tests/llm/embedded.csy" --exe --no-native --embed-model "$work/wide-8.csyq" -o "$work/embedded_app" > /dev/null 2>&1
from_exe="$("$work/embedded_app" emulate | tail -1)"
from_file="$("$csyc" "$root/tests/llm/embedded.csy" -- emulate "$work/wide-8.csyq" 2>/dev/null | tail -1)"
if [ -n "$from_exe" ] && [ "$from_exe" = "$from_file" ]; then
    echo "ok   embedded model in a standalone executable matches the file"
else
    echo "FAIL embedded model in a standalone executable"
    exit 1
fi
if [ -x "$root/src/llm_quant.o" ] || [ -f "$root/src/llm_quant.o" ]; then
    g++ -std=c++17 -O2 -pthread -I"$root/src" "$root/tests/llm/kernel_test.cpp" \
        "$root/src/llm_quant.o" "$root/src/llm_gpu_emu.o" "$root/src/llm_tensors.o" "$root/src/ai_pool.o" \
        "$root/src/json.o" "$root/src/resource.o" "$root/src/value.o" -o "$work/kernel_test"
    "$work/kernel_test"
fi
if [ "${GPU:-0}" = "1" ]; then
    for bits in 16 8 4; do
        python3 "$root/tests/llm/check.py" "$csyc" "$work" --device=gpu:$bits plain nested
    done
    for bits in 8 4; do
        CSY_LLM_BATCH=1 python3 "$root/tests/llm/check.py" "$csyc" "$work" --device=gpu:$bits plain nested
    done
    for bits in 16 8 4; do
        python3 "$root/tests/llm/check.py" "$csyc" "$work" --device=gpu:$bits wide
    done
    for model in plain nested wide; do
        for bits in 16 8 4; do
            "$csyc" "$root/tests/llm/quantize_roundtrip.csy" -- "$work/$model" "$work/$model-gpu-$bits.csyq" $bits gpu | tail -1 | grep -q '"max_logit_diff":0.0,"same_generation":true' \
                && echo "ok   quantized file on the gpu $model $bits-bit loads identically" \
                || { echo "FAIL quantized file on the gpu $model $bits-bit"; exit 1; }
        done
    done
fi
