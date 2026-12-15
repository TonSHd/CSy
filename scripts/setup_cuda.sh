#!/usr/bin/env bash
set -euo pipefail

DATA_HOME="${XDG_DATA_HOME:-${HOME:?HOME is not set}/.local/share}"
DEST="$DATA_HOME/csyc/cuda"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "CSy: fetching real NVIDIA CUDA support (~600MB, one time)..."

pip download \
    nvidia-cuda-runtime-cu12 \
    nvidia-cublas-cu12 \
    --no-deps -d "$TMP"

mkdir -p "$DEST"
for whl in "$TMP"/*.whl; do
    echo "extracting $(basename "$whl")..."
    python3 -m zipfile -e "$whl" "$DEST"
done
chmod -R go-w "$DEST"

echo "Done. CUDA support is installed in $DEST and nv:: (or cuda::) will pick it up automatically from now on."
