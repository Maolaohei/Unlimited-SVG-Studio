#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
export TEMP="$ROOT/tmp" TMP="$ROOT/tmp"
mkdir -p "$ROOT/tmp"
exec "$ROOT/.venv/bin/python" "$ROOT/app.py" "${1:-127.0.0.1:7860}"
