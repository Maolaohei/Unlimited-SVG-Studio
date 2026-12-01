"""Central configuration and portable runtime bootstrap for Unlimited-SVG Studio.

Import this module before importing torch, transformers, gradio, or huggingface_hub.
It loads a local .env file, redirects all heavyweight caches into the project by
default, and exposes a single immutable settings object.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
VERSION = "1.0.0"
_DOTENV_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _read_dotenv(path: Path) -> dict[str, str]:
    """Small dependency-free .env reader.

    Supports KEY=value, optional 'export ', comments, and matching single or
    double quotes. Existing process environment values always win.
    """
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return values
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not _DOTENV_KEY.match(key):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        values[key] = value
    return values


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on", "y"}


def _path_from(value: str | None, default: Path, relative_to: Path) -> Path:
    if not value:
        return default
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = relative_to / candidate
    return candidate.resolve()


# Load .env before reading any setting. External environment variables win.
for _key, _value in _read_dotenv(BASE_DIR / ".env").items():
    os.environ.setdefault(_key, _value)

PORTABLE_CACHE = _as_bool(os.getenv("USVG_PORTABLE_CACHE"), True)
DATA_DIR = _path_from(os.getenv("USVG_DATA_DIR"), BASE_DIR, BASE_DIR)
CACHE_DIR = DATA_DIR / "cache"
TEMP_DIR = DATA_DIR / "tmp"
OUTPUT_DIR = _path_from(os.getenv("USVG_OUTPUT_DIR"), DATA_DIR / "outputs", DATA_DIR)

# Portable cache mode: respect explicit external values, otherwise keep every
# mutable cache inside USVG_DATA_DIR. This block must run before heavy imports.
if PORTABLE_CACHE:
    _portable_defaults = {
        "HF_HOME": CACHE_DIR / "huggingface",
        "TORCH_HOME": CACHE_DIR / "torch",
        "GRADIO_TEMP_DIR": TEMP_DIR / "gradio",
        "TEMP": TEMP_DIR,
        "TMP": TEMP_DIR,
        "UV_CACHE_DIR": CACHE_DIR / "uv",
        "PIP_CACHE_DIR": CACHE_DIR / "pip",
        "UV_PYTHON_INSTALL_DIR": CACHE_DIR / "uv-python",
    }
    for _key, _value in _portable_defaults.items():
        if not os.environ.get(_key):
            os.environ[_key] = str(_value)

# Keep local WebUI traffic away from system proxies and telemetry.
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

if os.getenv("HF_ENDPOINT"):
    os.environ["HF_ENDPOINT"] = os.environ["HF_ENDPOINT"].rstrip("/")

for _directory in (DATA_DIR, CACHE_DIR, TEMP_DIR, OUTPUT_DIR, Path(os.environ["GRADIO_TEMP_DIR"]) if PORTABLE_CACHE else TEMP_DIR / "gradio"):
    _directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class AppSettings:
    base_dir: Path = BASE_DIR
    data_dir: Path = DATA_DIR
    cache_dir: Path = CACHE_DIR
    temp_dir: Path = TEMP_DIR
    output_dir: Path = OUTPUT_DIR
    portable_cache: bool = PORTABLE_CACHE
    model_id: str = os.getenv("USVG_MODEL_ID", "baidu/Unlimited-SVG").strip()
    device: str = os.getenv("USVG_DEVICE", "auto").strip().lower()
    skip_remote_patch: bool = _as_bool(os.getenv("USVG_SKIP_REMOTE_PATCH"), False)
    host: str = os.getenv("USVG_HOST", "127.0.0.1").strip()
    port: int = int(os.getenv("USVG_PORT", "7860"))
    open_browser: bool = _as_bool(os.getenv("USVG_OPEN_BROWSER"), True)
    hf_endpoint: str = os.getenv("HF_ENDPOINT", "").strip()


settings = AppSettings()

__all__ = [
    "BASE_DIR", "VERSION", "AppSettings", "settings", "PORTABLE_CACHE",
    "DATA_DIR", "CACHE_DIR", "TEMP_DIR", "OUTPUT_DIR",
]
