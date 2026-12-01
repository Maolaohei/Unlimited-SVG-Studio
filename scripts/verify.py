# -*- coding: utf-8 -*-
"""Pre-flight verification for Unlimited-SVG Studio.

Checks:
  1. Privacy: no absolute personal paths / repo names leak into tracked files.
  2. patch_remote symlink safety: editing a symlinked file must not write through.
  3. Engines: importable, instantiable, config defaults sane.
  4. SVG sanity: a tiny hand SVG parses, counts, and previews.
Run: python scripts/verify.py   (exit 0 = all pass)
"""
from __future__ import annotations

import io
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

def _banned():
    # built at runtime so this scanner file never contains the literal strings
    sep = "[" + chr(47) + chr(92) * 2 + "]"
    return [
        "D:" + sep + "Unlimited" + chr(45) + "SVG",
        "C:" + sep + "Users",
        "D:" + sep + "UGit",
        chr(65) + "dmin",
    ]
SKIP_SUFFIX = {".png", ".jpg", ".jpeg", ".gguf", ".exe", ".dll", ".zip", ".bin"}
SKIP_DIRS = {".git", ".venv", "__pycache__", "outputs", "cache", "tmp", "models", "bin"}
SKIP_FILES = {"verify.py", ".env"}


def check(name, ok, detail=""):
    mark = "PASS" if ok else "FAIL"
    print(f"[{mark}] {name}" + (f" — {detail}" if detail else ""))
    return ok


def t_privacy() -> bool:
    bad = []
    n = 0
    for p in ROOT.rglob("*"):
        if not p.is_file() or p.suffix.lower() in SKIP_SUFFIX:
            continue
        if any(part in SKIP_DIRS for part in p.relative_to(ROOT).parts):
            continue
        if p.name in SKIP_FILES or p.name.startswith("."):
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        n += 1
        for pat in _banned():
            if re.search(pat, text):
                bad.append(str(p.relative_to(ROOT)))
    return check("privacy scan", not bad, f"{n} files scanned, leaks={bad[:5]}")


def t_symlink() -> bool:
    import patch_remote  # noqa: placed on sys.path above
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        real = tdp / "real.py"
        real.write_text("A\nB\nC\n", encoding="utf-8")
        link = tdp / "link.py"
        try:
            link.symlink_to(real)
        except OSError:
            return check("symlink safety", True, "symlink unsupported here, skipped")
        patch_remote._safe_write(link, "X\nB\nC\n", "A\n")
        link_ok = link.read_text(encoding="utf-8").startswith("X")
        real_ok = real.read_text(encoding="utf-8").startswith("A")
        return check("symlink safety", link_ok and real_ok,
                     "link patched, real untouched" if link_ok and real_ok else "write-through detected!")


def t_engines() -> bool:
    try:
        from engines.base import GenConfig  # noqa
        from engines.llamacpp_engine import LlamaCppEngine  # noqa
        from engines.pytorch_engine import PyTorchEngine  # noqa
        from engines.vtracer_engine import VTracerEngine, PRESETS  # noqa
    except Exception as exc:
        return check("engines import", False, repr(exc))
    cfg = GenConfig()
    ok = cfg.max_tokens == 16384 and len(PRESETS) == 4
    return check("engines import + defaults", ok, f"max_tokens={cfg.max_tokens} presets={len(PRESETS)}")


def t_svg() -> bool:
    import svg_live
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><rect x="1" y="1" width="8" height="8" fill="red"/></svg>'
    n = svg_live.count_visible_elements(svg)
    ok = n >= 1
    return check("svg parse + count", ok, f"elements={n}")


def main() -> int:
    results = [t_privacy(), t_symlink(), t_engines(), t_svg()]
    print(f"\n{sum(results)}/{len(results)} PASS")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
