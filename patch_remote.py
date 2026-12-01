"""Idempotent remote-code patcher for baidu/Unlimited-SVG.

The patcher works on a model snapshot and, when present, the Transformers
dynamic-module cache. It adds SDPA support and device-neutral vision handoff
hooks. CUDA users keep native CUDA calls; XPU/CPU users get device rewrites.

Every modified .py file receives a one-time .py.orig backup. Re-running the
patcher is a no-op.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

SKIP_DIRS = {".git", "__pycache__", ".mypy_cache", ".pytest_cache"}
HELPER_MARKER = "# [Unlimited-SVG-Studio] vision device helpers"
DEFAULT_DEVICE = "auto"


@dataclass
class PatchStats:
    files_scanned: int = 0
    files_changed: int = 0
    backups_created: int = 0
    skipped: bool = False
    roots: list[str] = field(default_factory=list)

    def add(self, other: "PatchStats") -> None:
        self.files_scanned += other.files_scanned
        self.files_changed += other.files_changed
        self.backups_created += other.backups_created
        self.skipped = self.skipped or other.skipped
        self.roots.extend(other.roots)

    def as_dict(self) -> dict:
        return {
            "files_scanned": self.files_scanned,
            "files_changed": self.files_changed,
            "backups_created": self.backups_created,
            "skipped": self.skipped,
            "roots": self.roots,
        }


def resolve_target_device(target_device: str = "auto") -> str:
    value = (target_device or "auto").strip().lower()
    if value != "auto":
        if value not in {"cuda", "xpu", "cpu"}:
            raise ValueError(f"Unsupported target device: {target_device!r}")
        return value
    try:
        import torch
    except Exception:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        return "xpu"
    return "cpu"


def _backup_once(path: Path, original: str) -> bool:
    backup = path.with_name(path.name + ".orig")
    if backup.exists():
        return False
    backup.write_text(original, encoding="utf-8")
    return True


def _patch_device_literals(text: str, target_device: str) -> str:
    if target_device == "cuda":
        return text
    target = target_device
    replacements = [
        (".cuda()", f'.to("{target}")'),
        ('torch.autocast("cuda"', f'torch.autocast("{target}"'),
        ("torch.autocast('cuda'", f"torch.autocast('{target}'"),
        ('device="cuda"', f'device="{target}"'),
        ("device='cuda'", f"device='{target}'"),
        ('"cuda:"', f'"{target}:"'),
        ("'cuda:'", f"'{target}:'"),
    ]
    if target_device == "xpu":
        replacements.append(("torch.cuda", "torch.xpu"))
    for old, new in replacements:
        text = text.replace(old, new)
    return text


def _patch_sdpa_decoder(text: str) -> str:
    if "class UnlimitedSVGForCausalLM" in text and "_supports_sdpa" not in text:
        text = re.sub(
            r"(class\s+UnlimitedSVGForCausalLM\s*\([^)]*\)\s*:\s*\n)",
            r"\1\n    _supports_sdpa = True\n",
            text,
            count=1,
        )

    if "LlamaSdpaAttention" not in text:
        text = re.sub(
            r"(from\s+transformers\.models\.llama\.modeling_llama\s+import\s*\(\s*\n\s*LlamaAttention\s*,\s*\n)",
            r"\1    LlamaSdpaAttention,\n",
            text,
            count=1,
        )

    if '"mha_sdpa"' not in text:
        text = re.sub(
            r'(^[ \t]*[\'"]mha_eager[\'"]\s*:\s*LlamaAttention\s*,\s*$)',
            lambda m: m.group(1) + '\n    "mha_sdpa": LlamaSdpaAttention,',
            text,
            count=1,
            flags=re.MULTILINE,
        )
    return text


def _helper_block(default_device: str) -> str:
    return f"""

{HELPER_MARKER}
def _usvg_studio_owner_device(owner, default="{default_device}"):
    value = getattr(owner, "_vision_device", None)
    if value is None and hasattr(owner, "model"):
        value = getattr(owner.model, "_vision_device", None)
    return value or default


def _usvg_studio_owner_dtype(owner, default):
    value = getattr(owner, "_vision_dtype", None)
    if value is None and hasattr(owner, "model"):
        value = getattr(owner.model, "_vision_dtype", None)
    return value or default
"""


def _ensure_helpers(text: str, default_device: str) -> str:
    if HELPER_MARKER in text:
        return text
    if "UnlimitedSVGModel" not in text and "UnlimitedSVGForCausalLM" not in text:
        return text
    return text.rstrip() + _helper_block(default_device)


def _patch_vision_hooks(text: str, default_device: str) -> str:
    # Original vision pack: inject dtype-aware device movement without naming a backend.
    pair = re.compile(
        r"^(?P<indent>[ \t]*)patches = image\[0\]\s*\n"
        r"(?P=indent)image_ori = image\[1\]",
        re.MULTILINE,
    )
    text = pair.sub(
        lambda m: (
            f'{m.group("indent")}patches = image[0].to(_usvg_studio_owner_device(self, "{default_device}"), '
            'dtype=_usvg_studio_owner_dtype(self, torch.bfloat16))\n'
            f'{m.group("indent")}image_ori = image[1].to(_usvg_studio_owner_device(self, "{default_device}"), '
            'dtype=_usvg_studio_owner_dtype(self, torch.bfloat16))'
        ),
        text,
        count=1,
    )

    # Original projector calls: keep the result on the active vision device.
    for name in ("global_features", "local_features"):
        pattern = re.compile(
            rf"^(?P<indent>[ \t]*){name} = self\.projector\({name}\)(?!\.)",
            re.MULTILINE,
        )
        text = pattern.sub(
            lambda m: (
                f'{m.group("indent")}{name} = self.projector({name}).to('
                f'_usvg_studio_owner_device(self, "{default_device}"), '
                'dtype=_usvg_studio_owner_dtype(self, torch.bfloat16))'
            ),
            text,
        )

    # Image crops and originals moved lazily by the generate helper.
    for obj in ("images_crop", "images_ori"):
        text = re.sub(
            rf"{obj}\.to\((['\"])(?:xpu|cuda)\1\)",
            f'{obj}.to(_usvg_studio_owner_device(self, "{default_device}"))',
            text,
        )
        text = re.sub(
            rf"{obj}\.cuda\(\)",
            f'{obj}.to(_usvg_studio_owner_device(self, "{default_device}"))',
            text,
        )

    return _ensure_helpers(text, default_device)


def patch_text(text: str, target_device: str = "auto") -> str:
    target = resolve_target_device(target_device)
    text = _patch_device_literals(text, target)
    text = _patch_sdpa_decoder(text)
    text = _patch_vision_hooks(text, target)
    return text


def patch_file(path: Path, target_device: str = "auto") -> tuple[int, bool]:
    try:
        original = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return 0, False
    updated = patch_text(original, target_device)
    if updated == original:
        return 0, False
    backup_created = _backup_once(path, original)
    path.write_text(updated, encoding="utf-8")
    return 1, backup_created


def patch_tree(root: Path, target_device: str = "auto") -> PatchStats:
    target = resolve_target_device(target_device)
    stats = PatchStats(roots=[str(root)])
    if not root.exists() or not root.is_dir():
        return stats
    for path in sorted(root.rglob("*.py")):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        stats.files_scanned += 1
        changed, backup = patch_file(path, target)
        stats.files_changed += changed
        stats.backups_created += int(backup)
    return stats


def patch_model(
    model_path: str | Path,
    target_device: str = "auto",
    hf_home: str | Path | None = None,
    skip: bool = False,
) -> PatchStats:
    if skip:
        return PatchStats(skipped=True, roots=[str(model_path)])
    target = resolve_target_device(target_device)
    total = PatchStats()
    total.add(patch_tree(Path(model_path), target))

    if hf_home:
        modules = Path(hf_home) / "modules" / "transformers_modules"
        if modules.exists() and modules.resolve() != Path(model_path).resolve():
            total.add(patch_tree(modules, target))
    return total


def _iter_cuda_references(root: Path) -> list[str]:
    refs: list[str] = []
    if not root.exists():
        return refs
    pattern = re.compile(r"\.cuda\(|torch\.cuda|device\s*=\s*['\"]cuda")
    for path in root.rglob("*.py"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except Exception:
            continue
        for number, line in enumerate(lines, 1):
            if pattern.search(line):
                refs.append(f"{path.relative_to(root)}:{number}: {line.strip()}")
    return refs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Patch baidu/Unlimited-SVG remote code")
    parser.add_argument("--model-path", help="Local model snapshot directory")
    parser.add_argument("--model-id", default=os.getenv("USVG_MODEL_ID", "baidu/Unlimited-SVG"))
    parser.add_argument("--target-device", default=os.getenv("USVG_DEVICE", "auto"))
    parser.add_argument("--hf-home", default=os.getenv("HF_HOME"))
    parser.add_argument("--skip", action="store_true", help="Skip all writes")
    args = parser.parse_args(argv)
    if args.skip or os.getenv("USVG_SKIP_REMOTE_PATCH", "0").lower() in {"1", "true", "yes"}:
        print(json.dumps({"skipped": True}, ensure_ascii=False))
        return 0
    if args.model_path:
        model_path = Path(args.model_path)
    else:
        from huggingface_hub import snapshot_download
        model_path = Path(snapshot_download(args.model_id))
    stats = patch_model(model_path, args.target_device, args.hf_home)
    payload = stats.as_dict()
    payload["model_path"] = str(model_path)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if resolve_target_device(args.target_device) != "cuda":
        leftovers = _iter_cuda_references(Path(model_path))
        if leftovers:
            print("Remaining active CUDA references:", file=sys.stderr)
            print(chr(10).join(leftovers), file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
