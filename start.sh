#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -f "$ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT/.env"
  set +a
fi

: "${USVG_DATA_DIR:=$ROOT}"
export USVG_DATA_DIR
export HF_HOME="${HF_HOME:-$USVG_DATA_DIR/cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$USVG_DATA_DIR/cache/torch}"
export GRADIO_TEMP_DIR="${GRADIO_TEMP_DIR:-$USVG_DATA_DIR/tmp/gradio}"
export TEMP="${TEMP:-$USVG_DATA_DIR/tmp}"
export TMP="${TMP:-$USVG_DATA_DIR/tmp}"
export NO_PROXY="localhost,127.0.0.1"
export no_proxy="localhost,127.0.0.1"
export GRADIO_ANALYTICS_ENABLED="False"
export PYTHONUTF8="1"
export PYTHONIOENCODING="utf-8"
mkdir -p "$USVG_DATA_DIR/tmp/gradio" "$USVG_DATA_DIR/outputs"

if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
  echo "Python environment not found at $ROOT/.venv. Run scripts/install.sh first." >&2
  exit 1
fi
exec "$ROOT/.venv/bin/python" "$ROOT/app.py" "$@"
