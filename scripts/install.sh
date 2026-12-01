#!/usr/bin/env bash
# Unlimited-SVG-Studio installer (Linux/macOS)
# Default: lightweight (no PyTorch). --with-pytorch [cuda|xpu|cpu] adds the torch backend.
set -euo pipefail
VARIANT="cuda"; WITH=0
while [ $# -gt 0 ]; do
  case "$1" in
    --with-pytorch) WITH=1; VARIANT="${2:-cuda}"; shift ;;
  esac; shift
done
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p tmp cache outputs
python3 -m venv .venv
VP="$ROOT/.venv/bin/python"
"$VP" -m pip install -U pip
"$VP" -m pip install -r requirements.txt
if [ "$WITH" = "1" ]; then
  case "$VARIANT" in
    cuda) "$VP" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 ;;
    xpu)  "$VP" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu ;;
    *)    "$VP" -m pip install torch torchvision ;;
  esac
  "$VP" -m pip install -r requirements-pytorch.txt
fi
echo "Install complete. Copy .env.example to .env, then run ./start.sh"
