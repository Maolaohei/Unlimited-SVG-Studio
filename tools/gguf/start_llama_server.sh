#!/usr/bin/env bash
# Unlimited-SVG-Studio llama-server launcher (Linux/macOS)
# Usage: start_llama_server.sh [--spec] [--cpu-vision] [--port N]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MODEL="${USVG_GGUF_MODEL:-$ROOT/models/gguf/markldn/Unlimited-SVG-Q8_0.gguf}"
MMPROJ="${USVG_GGUF_MMPROJ:-$ROOT/models/gguf/markldn/mmproj-Unlimited-SVG-F16.gguf}"
SERVER="${USVG_LLAMA_BIN:-$ROOT/bin/llama-vulkan/llama-server}"
PORT=8080; EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --spec) EXTRA+=(--spec-type ngram-map-k4v --spec-ngram-map-k4v-size-n 8 --spec-ngram-map-k4v-size-m 8 --spec-ngram-map-k4v-min-hits 2 --spec-draft-n-max 32) ;;
    --cpu-vision) EXTRA+=(--no-mmproj-offload) ;;
    --port) PORT="$2"; shift ;;
  esac; shift
done
export TEMP="$ROOT/tmp" TMP="$ROOT/tmp"; mkdir -p "$ROOT/tmp"
exec "$SERVER" -m "$MODEL" --mmproj "$MMPROJ" -ngl 999 -fa on -c 32768 -np 1 -b 2048 -ub 512 -t 6 --cache-type-k f16 --cache-type-v f16 --fit off --host 127.0.0.1 --port "$PORT" "${EXTRA[@]}"
