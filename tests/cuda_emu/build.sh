#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
out="${1:-$root/third_party/csy_ai_cuda_emu}"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir -p "$out"
for file in "$root"/src/ai_cuda_runtime.cu; do
    python3 "$here/prepare.py" "$file" "$work/$(basename "$file" .cu).cpp"
done
g++ -std=c++17 -O1 -g -fPIC -shared -I"$here/include" -I"$root/src" "$work"/*.cpp -o "$out/libcsy_ai_cuda.so"
echo "$out/libcsy_ai_cuda.so"
