#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND="auto"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend)
      BACKEND="${2:-auto}"; shift 2 ;;
    --backend=*)
      BACKEND="${1#*=}"; shift ;;
    *)
      echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

case "$BACKEND" in
  auto|cuda|xpu|cpu) ;;
  *) echo "Invalid backend: $BACKEND (expected auto|cuda|xpu|cpu)" >&2; exit 2 ;;
esac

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
export UV_CACHE_DIR="${UV_CACHE_DIR:-$USVG_DATA_DIR/cache/uv}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$USVG_DATA_DIR/cache/pip}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$USVG_DATA_DIR/cache/uv-python}"
mkdir -p "$USVG_DATA_DIR" "$USVG_DATA_DIR/cache" "$USVG_DATA_DIR/tmp/gradio" "$USVG_DATA_DIR/outputs"

if [[ "$BACKEND" == "auto" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    BACKEND="cuda"
  elif command -v lspci >/dev/null 2>&1 && lspci 2>/dev/null | grep -Eiq "Intel.*(Arc|Graphics)"; then
    BACKEND="xpu"
  else
    BACKEND="cpu"
  fi
fi

case "$BACKEND" in
  cuda) TORCH_INDEX="https://download.pytorch.org/whl/cu128" ;;
  xpu) TORCH_INDEX="https://download.pytorch.org/whl/xpu" ;;
  *) TORCH_INDEX="https://download.pytorch.org/whl/cpu" ;;
esac

cd "$ROOT"
if command -v uv >/dev/null 2>&1; then
  echo "[install] Using uv; backend=$BACKEND"
  if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
    uv venv --python 3.12 "$ROOT/.venv"
  fi
  PYTHON="$ROOT/.venv/bin/python"
  uv pip install --python "$PYTHON" --index-url "$TORCH_INDEX" torch torchvision
  uv pip install --python "$PYTHON" -r "$ROOT/requirements.txt"
else
  echo "[install] uv not found; using venv + pip"
  if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
    if command -v python3.12 >/dev/null 2>&1; then
      python3.12 -m venv "$ROOT/.venv"
    else
      python3 -m venv "$ROOT/.venv"
    fi
  fi
  PYTHON="$ROOT/.venv/bin/python"
  "$PYTHON" -m pip install --upgrade pip
  "$PYTHON" -m pip install --index-url "$TORCH_INDEX" torch torchvision
  "$PYTHON" -m pip install -r "$ROOT/requirements.txt"
fi

echo "[install] Complete. Backend=$BACKEND"
echo "[install] Launch with: bash start.sh"
"$PYTHON" -c "import torch; print('torch', torch.__version__); print('cuda', torch.cuda.is_available()); print('xpu', hasattr(torch, 'xpu') and torch.xpu.is_available())"
