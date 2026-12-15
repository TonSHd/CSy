#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
csyc="$(realpath "${CSYC:-$root/csyc}")"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cp -R "$root/tests/llm" "$work/suite"
suite="$work/suite"
python3 "$suite/make_tiny.py" "$work"
python3 "$suite/make_tiny.py" "$work" mid
python3 "$suite/make_tiny.py" "$work" wide
python3 "$suite/check.py" "$csyc" "$work" plain nested mid wide
python3 "$suite/fuzz_tokenizer.py" "$csyc" "$work/plain" 1500
for bits in 16 8 4; do
    python3 "$suite/check.py" "$csyc" "$work" --device=emulate:$bits plain nested
done
for bits in 8 4; do
    CSY_LLM_BATCH=1 python3 "$suite/check.py" "$csyc" "$work" --device=emulate:$bits plain nested
done
for bits in 16 8; do
    python3 "$suite/check.py" "$csyc" "$work" --device=emulate:$bits wide
done
for model in plain nested wide; do
    for bits in 16 8 4; do
        "$csyc" "$suite/quantize_roundtrip.csy" -- "$work/$model" "$work/$model-$bits.csyq" $bits emulate | tail -1 | grep -q '"max_logit_diff":0.0,"same_generation":true' \
            && echo "ok   quantized file $model $bits-bit loads identically" \
            || { echo "FAIL quantized file $model $bits-bit"; exit 1; }
    done
done
CSY_LLM_BATCH=1 python3 "$suite/check.py" "$csyc" "$work" --device=emulate:8 wide
"$csyc" build "$suite/embedded.csy" --exe --no-native --embed-model "$work/wide-8.csyq" -o "$work/embedded_app" > /dev/null 2>&1
from_exe="$("$work/embedded_app" emulate | tail -1)"
from_file="$("$csyc" "$suite/embedded.csy" -- emulate "$work/wide-8.csyq" 2>/dev/null | tail -1)"
if [ -n "$from_exe" ] && [ "$from_exe" = "$from_file" ]; then
    echo "ok   embedded model in a standalone executable matches the file"
else
    echo "FAIL embedded model in a standalone executable"
    exit 1
fi
src="$root/src"
"${CXX:-c++}" -std=c++17 -O2 -pthread -I"$src" "$suite/kernel_test.cpp" \
    "$src/llm_quant.cpp" "$src/llm_gpu_emu.cpp" "$src/llm_tensors.cpp" "$src/ai_pool.cpp" \
    "$src/json.cpp" "$src/resource.cpp" "$src/value.cpp" "$src/ir.cpp" -o "$work/kernel_test"
"$work/kernel_test"
if [ "${GPU:-0}" = "1" ]; then
    for bits in 16 8 4; do
        python3 "$suite/check.py" "$csyc" "$work" --device=gpu:$bits plain nested
    done
    for bits in 8 4; do
        CSY_LLM_BATCH=1 python3 "$suite/check.py" "$csyc" "$work" --device=gpu:$bits plain nested
    done
    for bits in 16 8 4; do
        python3 "$suite/check.py" "$csyc" "$work" --device=gpu:$bits wide
    done
    for model in plain nested wide; do
        for bits in 16 8 4; do
            "$csyc" "$suite/quantize_roundtrip.csy" -- "$work/$model" "$work/$model-gpu-$bits.csyq" $bits gpu | tail -1 | grep -q '"max_logit_diff":0.0,"same_generation":true' \
                && echo "ok   quantized file on the gpu $model $bits-bit loads identically" \
                || { echo "FAIL quantized file on the gpu $model $bits-bit"; exit 1; }
        done
    done
fi
