#!/usr/bin/env bash
# Unlimited-SVG-Studio installer (Linux/macOS)
# Engines: vtracer (pip) + llama.cpp (download GGUF models + llama-server binary, see tools/gguf/)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p tmp cache outputs
python3 -m venv .venv
VP="$ROOT/.venv/bin/python"
"$VP" -m pip install -U pip
"$VP" -m pip install -r requirements.txt
echo "Install complete. Get GGUF models + llama-server per tools/gguf/model_setup.md,"
echo "copy .env.example to .env and edit paths, then run ./start.sh"
