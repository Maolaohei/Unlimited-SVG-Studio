# -*- coding: utf-8 -*-
"""Portable config: relative paths, .env parsing, zero-C-drive cache injection."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip())


_load_dotenv(ROOT / ".env")
USVG_PORTABLE_CACHE = os.environ.get("USVG_PORTABLE_CACHE", "1") == "1"


def _ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


TMP_DIR = _ensure_dir(Path(os.environ.get("USVG_TMP_DIR", ROOT / "tmp")))
CACHE_DIR = _ensure_dir(Path(os.environ.get("USVG_CACHE_DIR", ROOT / "cache")))
HF_CACHE = _ensure_dir(CACHE_DIR / "huggingface")
GRADIO_TEMP = _ensure_dir(TMP_DIR / "gradio")
MODELS_DIR = Path(os.environ.get("USVG_MODELS_DIR", ROOT / "models"))
GGUF_DIR = Path(os.environ.get("USVG_GGUF_DIR", MODELS_DIR / "gguf"))
LLAMA_BIN = Path(os.environ.get("USVG_LLAMA_BIN", ROOT / "bin" / "llama-vulkan" / "llama-server.exe"))
OUTPUTS_DIR = _ensure_dir(ROOT / "outputs")

GGUF_MODEL = os.environ.get("USVG_GGUF_MODEL", str(GGUF_DIR / "markldn" / "Unlimited-SVG-Q8_0.gguf"))
GGUF_MMPROJ = os.environ.get("USVG_GGUF_MMPROJ", str(GGUF_DIR / "markldn" / "mmproj-Unlimited-SVG-F16.gguf"))
HF_MODEL_ID = os.environ.get("USVG_HF_MODEL_ID", "baidu/Unlimited-SVG")
LLAMA_HOST = os.environ.get("USVG_LLAMA_HOST", "127.0.0.1")
LLAMA_PORT = int(os.environ.get("USVG_LLAMA_PORT", "8080"))
OPENAI_BASE = os.environ.get("USVG_OPENAI_BASE", "")  # e.g. http://host:8080/v1
OPENAI_KEY = os.environ.get("USVG_OPENAI_KEY", "none")
OPENAI_MODEL = os.environ.get("USVG_OPENAI_MODEL", "")

if USVG_PORTABLE_CACHE:
    for var, target in (("HF_HOME", HF_CACHE), ("TEMP", TMP_DIR), ("TMP", TMP_DIR), ("GRADIO_TEMP_DIR", GRADIO_TEMP)):
        os.environ[var] = str(target)
    sys.argv += []  # no-op keep
