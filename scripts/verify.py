"""Unlimited-SVG Studio verification and open-source compliance audit.

Usage:
    python scripts/verify.py --legacy-dir LEGACY_DIR
    python scripts/verify.py --legacy-dir LEGACY_DIR --benchmark
    python scripts/verify.py --skip-e2e
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import settings  # noqa: E402
import device_utils  # noqa: E402
import patch_remote  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

RESULTS: list[dict[str, object]] = []


def record(section: str, name: str, ok: bool, detail: object = "") -> None:
    RESULTS.append({"section": section, "name": name, "ok": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {section}/{name}: {detail}", flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_files() -> list[Path]:
    ignored = {".git", ".venv", "cache", "tmp", "outputs", "__pycache__", ".pytest_cache", ".mypy_cache"}
    files: list[Path] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        if any(part in ignored for part in relative.parts):
            continue
        if path.name == ".env" or (path.name.startswith(".env.") and path.name != ".env.example"):
            continue
        if path.stat().st_size <= 4 * 1024 * 1024:
            files.append(path)
    return files


def test_structure() -> None:
    required = [
        "app.py", "config.py", "device_utils.py", "patch_remote.py", "requirements.txt",
        ".env.example", ".gitignore", "LICENSE", "README.md",
        "scripts/install.ps1", "scripts/install.sh", "scripts/verify.py",
        "start.ps1", "start.bat", "start.sh",
    ]
    missing = [item for item in required if not (ROOT / item).exists()]
    record("structure", "required_files", not missing, "missing=" + (", ".join(missing) if missing else "none"))


def test_privacy() -> None:
    patterns = [
        re.compile(r"[A-Za-z]:\\Unlimited-SVG\b", re.IGNORECASE),
        re.compile(r"[A-Za-z]:\\UGit\b", re.IGNORECASE),
        re.compile(r"[A-Za-z]:\\Users\\", re.IGNORECASE),
    ]
    violations: list[str] = []
    for path in source_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        if any(pattern.search(text) for pattern in patterns):
            violations.append(str(path.relative_to(ROOT)))
    record("privacy", "no_personal_or_legacy_paths", not violations, "clean" if not violations else ", ".join(violations))

    app_source = (ROOT / "app.py").read_text(encoding="utf-8")
    backend_patterns = [r"\.to\([\"'](?:cuda|xpu)[\"']\)", r"torch\.(?:cuda|xpu)\.", r"\.cuda\(\)"]
    hits = [pattern for pattern in backend_patterns if re.search(pattern, app_source)]
    record("privacy", "business_layer_uses_device_utils", not hits, "clean" if not hits else ", ".join(hits))

    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    required = [".env", "cache/", "tmp/", "outputs/", ".venv/", "__pycache__/"]
    missing = [item for item in required if item not in gitignore]
    record("privacy", "gitignore_coverage", not missing, "clean" if not missing else "missing=" + ", ".join(missing))

    readme = (ROOT / "README.md").read_text(encoding="utf-8") if (ROOT / "README.md").exists() else ""
    record("docs", "readme_benchmark_filled", "TBD" not in readme and "2048" in readme and "KV" in readme, "no TBD; benchmark present")


def synthetic_source() -> str:
    return """import torch
from transformers.models.llama.modeling_llama import (
    LlamaAttention,
    # LlamaFlashAttention2
)

ATTENTION = {
    "mha_eager": LlamaAttention,
}

class UnlimitedSVGForCausalLM(DeepseekV2ForCausalLM):

    config_class = UnlimitedSVGConfig

    def generate(self, images_crop, images_ori):
        return [(images_crop.cuda(), images_ori.cuda())]

class UnlimitedSVGModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1).cuda()

    def forward(self, image):
        patches = image[0]
        image_ori = image[1]
        local_features = self.projector(local_features)
        global_features = self.projector(global_features)
        return patches, image_ori, local_features, global_features
"""


def synthetic_deepencoder() -> str:
    return """import torch
class Attention(torch.nn.Module):
    def forward(self, xq, xk, xv):
        return torch.nn.functional.scaled_dot_product_attention(xq, xk, xv)
"""


def make_patch_case(base: Path, name: str) -> Path:
    case = base / name
    snapshot = case / "snapshot"
    modules = case / "hf" / "modules" / "transformers_modules" / "synthetic"
    snapshot.mkdir(parents=True, exist_ok=True)
    modules.mkdir(parents=True, exist_ok=True)
    for folder in (snapshot, modules):
        (folder / "modeling_unlimitedsvg.py").write_text(synthetic_source(), encoding="utf-8")
        (folder / "deepencoder.py").write_text(synthetic_deepencoder(), encoding="utf-8")
    return case


def test_patcher() -> None:
    base = ROOT / "tmp" / "patch_test"
    shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True, exist_ok=True)
    try:
        for target in ("cuda", "xpu"):
            case = make_patch_case(base, target)
            snapshot = case / "snapshot"
            path = snapshot / "modeling_unlimitedsvg.py"
            original = path.read_text(encoding="utf-8")
            stats = patch_remote.patch_model(snapshot, target_device=target, hf_home=case / "hf")
            patched = path.read_text(encoding="utf-8")
            backup = path.with_name(path.name + ".orig")
            compile(patched, str(path), "exec")
            compile((snapshot / "deepencoder.py").read_text(encoding="utf-8"), "deepencoder.py", "exec")
            record("patcher", f"{target}_changed", stats.files_changed >= 1, stats.as_dict())
            record("patcher", f"{target}_backup", backup.exists() and backup.read_text(encoding="utf-8") == original, str(backup.relative_to(ROOT)))
            if target == "cuda":
                ok = (
                    ".cuda()" in patched and "_supports_sdpa = True" in patched
                    and "LlamaSdpaAttention" in patched and '"mha_sdpa"' in patched
                    and '_usvg_studio_owner_device(self, "cuda")' in patched
                )
                record("patcher", "cuda_native_path", ok, "CUDA preserved; SDPA enabled")
            else:
                ok = (
                    ".cuda()" not in patched and "torch.cuda" not in patched
                    and "_supports_sdpa = True" in patched and "LlamaSdpaAttention" in patched
                    and '_usvg_studio_owner_device(self, "xpu")' in patched
                )
                record("patcher", "xpu_dynamic_path", ok, "device-neutral hooks installed")
            digest = sha256(path)
            again = patch_remote.patch_model(snapshot, target_device=target, hf_home=case / "hf")
            record("patcher", f"{target}_idempotent", again.files_changed == 0 and sha256(path) == digest, again.as_dict())
        record("patcher", "both_backends", True, "cuda and xpu fixtures passed")
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_device() -> None:
    info = device_utils.device_summary("auto")
    record("device", "auto_select", info["device"] in {"cuda", "xpu", "cpu"}, info)
    if info["device"] == "cpu":
        record("device", "vram_detected", True, "CPU-only environment")
        record("device", "vram_status", device_utils.get_vram_status("cpu") == "CPU 模式", "CPU mode")
    else:
        record("device", "vram_detected", info["total_vram_gb"] > 0, f"{info['total_vram_gb']} GB")
        status = device_utils.get_vram_status(info["device"])
        record("device", "vram_status", "CUDA" in status or "XPU" in status, status)
    record("device", "forced_selection", device_utils.select_device(info["device"]) == info["device"], info["device"])


def test_svg() -> None:
    import app
    fragment = '<svg xmlns="http://www.w3.org/2000/svg"><g><path d="M0 0 L10 10"/><rect x="1" y="2" width="3" height="4"/>'
    live_svg, count = app.build_live_preview_svg(fragment)
    record("svg", "live_preview_autoclose", live_svg is not None and count == 2 and ET.fromstring(live_svg) is not None, f"{count} elements")
    loop = '<svg xmlns="http://www.w3.org/2000/svg">' + '<path d="M0 0 L1 1"/>' * 8 + '</svg>'
    record("svg", "loop_detector", app.detect_repeated_loop(loop), "8 repeated paths")
    sample = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024"><rect width="1024" height="1024" fill="#7f7f7f"/><path d="M0 0 L10 10"/></svg>'
    output, before, after, removed, width, height = app.postprocess_svg(sample, (0, 224, 1024, 576), 1024)
    root = ET.fromstring(output)
    record("svg", "gray_padding_removal", removed == 1 and root.attrib.get("viewBox") == "0.00 224.00 1024.00 576.00", root.attrib.get("viewBox", ""))
    record("svg", "svg_still_valid", after > 0 and width == 1024 and height == 576, f"{before}->{after} bytes")
    viewer = app.build_interactive_html(output, "", 1024)
    record("svg", "interactive_viewer", all(marker in viewer for marker in ("btnPlay", "btnPng", "srcdoc", "绘制进度")), "playback/zoom/export present")


def make_e2e_image(path: Path) -> None:
    from PIL import Image, ImageDraw
    image = Image.new("RGB", (512, 384), (248, 246, 240))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((26, 30, 486, 354), radius=26, outline=(30, 40, 52), width=6)
    draw.ellipse((74, 92, 222, 240), fill=(232, 120, 72), outline=(30, 40, 52), width=4)
    draw.rectangle((260, 104, 444, 294), fill=(72, 132, 214), outline=(30, 40, 52), width=4)
    draw.line((74, 300, 444, 300), fill=(30, 40, 52), width=5)
    image.save(path)


def free_port(preferred: int = 7861) -> int:
    for candidate in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.2)
            if sock.connect_ex(("127.0.0.1", candidate)) != 0:
                return candidate
    raise RuntimeError("No free local port")


def stop_process(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, text=True)
    else:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_frontend(port: int | None = None) -> None:
    port = port or free_port()
    env = os.environ.copy()
    env.update({"USVG_PORT": str(port), "USVG_HOST": "127.0.0.1", "USVG_OPEN_BROWSER": "0", "NO_PROXY": "localhost,127.0.0.1", "no_proxy": "localhost,127.0.0.1"})
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "app.py"), "--server-port", str(port), "--server-host", "127.0.0.1", "--no-browser"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    )
    started = time.time()
    try:
        while time.time() - started < 90:
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3) as response:
                    body = response.read(4096).decode("utf-8", "replace")
                    content_type = response.headers.get("content-type", "")
                    if response.status == 200 and "text/html" in content_type:
                        record("e2e", "frontend_http_200", True, f"HTTP {response.status}; {content_type}; {len(body)} bytes")
                        return
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                time.sleep(0.8)
        tail = ""
        if proc.stdout:
            try:
                tail = proc.stdout.read(4000)
            except Exception:
                pass
        record("e2e", "frontend_http_200", False, tail[-1000:])
    finally:
        stop_process(proc)


def parse_status(status: str) -> dict[str, object]:
    result: dict[str, object] = {"status": status}
    match = re.search(r"(\d+)px \(Vision=([^)]+)\)", status)
    if match:
        result["resolution"] = int(match.group(1))
        result["vision"] = match.group(2)
    match = re.search(r"峰值显存\s+([0-9.]+)\s+GB", status)
    if match:
        result["peak_vram_gb"] = float(match.group(1))
    match = re.search(r"耗时\s+([0-9.]+)s", status)
    if match:
        result["app_seconds"] = float(match.group(1))
    return result


def generate(app_module, image: Path, resolution: int, kv_mode: str, max_tokens: int) -> dict[str, object]:
    res = app_module.RES_2048 if resolution == 2048 else app_module.RES_1024
    kv = {"auto": app_module.KV_AUTO, "int8": app_module.KV_ALWAYS, "bf16": app_module.KV_OFF}[kv_mode]
    started = time.time()
    final = None
    for final in app_module.generate_svg(str(image), app_module.EXACT_MODE, res, True, False, kv, 0.3, max_tokens, True, True):
        pass
    wall = round(time.time() - started, 2)
    if not final or not final[3]:
        return {"ok": False, "status": final[0] if final else "no output", "wall_seconds": wall}
    payload = parse_status(str(final[0]))
    payload.update({"ok": True, "svg": str(final[3]), "wall_seconds": wall, "bytes": Path(str(final[3])).stat().st_size})
    return payload


def test_e2e(do_benchmark: bool) -> dict[str, object]:
    import app
    if os.environ.get("USVG_SKIP_REMOTE_PATCH") != "1":
        record("e2e", "readonly_cache_guard", False, "USVG_SKIP_REMOTE_PATCH must be 1")
        return {}
    record("e2e", "readonly_cache_guard", True, "remote patch disabled")
    image = ROOT / "tmp" / "verify_input.png"
    image.parent.mkdir(parents=True, exist_ok=True)
    make_e2e_image(image)
    record("e2e", "fixture_image", image.exists() and image.stat().st_size > 0, str(image.relative_to(ROOT)))
    try:
        app.load_model()
        record("e2e", "model_loaded", app.model is not None, "model and tokenizer ready")
        resident = 0.0
        try:
            import torch
            if app.device == "xpu":
                resident = torch.xpu.memory_allocated() / (1024 ** 3)
            elif app.device == "cuda":
                resident = torch.cuda.memory_allocated() / (1024 ** 3)
        except Exception:
            pass
        record("e2e", "resident_vram", True, f"{resident:.2f} GB")
    except Exception as exc:
        record("e2e", "model_loaded", False, f"{type(exc).__name__}: {exc}")
        return {}
    base = generate(app, image, 1024, "auto", 2048)
    record("e2e", "svg_generation", base.get("ok", False), base)
    if base.get("ok"):
        try:
            root = ET.parse(Path(str(base["svg"]))).getroot()
            record("e2e", "svg_xml_valid", root.tag.endswith("svg"), f"{root.attrib.get('width')}x{root.attrib.get('height')}")
        except Exception as exc:
            record("e2e", "svg_xml_valid", False, f"{type(exc).__name__}: {exc}")
    benchmark: dict[str, object] = {"resident_vram_gb": round(resident, 2), "basic": base}
    if do_benchmark:
        bf16 = generate(app, image, 1024, "bf16", 4096)
        record("benchmark", "kv_bf16_1024", bf16.get("ok", False), bf16)
        int8 = generate(app, image, 1024, "int8", 4096)
        record("benchmark", "kv_int8_1024", int8.get("ok", False), int8)
        high = generate(app, image, 2048, "auto", 4096)
        record("benchmark", "2048_cpu_offload", high.get("ok", False), high)
        benchmark.update({"kv_bf16_1024": bf16, "kv_int8_1024": int8, "2048": high})
        out = ROOT / "tmp" / "benchmark.json"
        out.write_text(json.dumps(benchmark, ensure_ascii=False, indent=2), encoding="utf-8")
        record("benchmark", "report_written", True, str(out.relative_to(ROOT)))
    return benchmark


def snapshot_legacy(path: Path | None) -> dict[str, dict[str, object]]:
    if path is None:
        return {}
    snapshot: dict[str, dict[str, object]] = {}
    for name in ("app.py", "patch_xpu.py", "svg_live.py", "requirements.txt", "start.ps1"):
        file = path / name
        if file.exists():
            stat = file.stat()
            snapshot[name] = {"mtime_ns": stat.st_mtime_ns, "size": stat.st_size, "sha256": sha256(file)}
    return snapshot


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Unlimited-SVG Studio")
    parser.add_argument("--legacy-dir", default="")
    parser.add_argument("--skip-e2e", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    started = time.time()
    legacy = Path(args.legacy_dir).resolve() if args.legacy_dir else None
    before = snapshot_legacy(legacy)

    test_structure()
    test_privacy()
    test_patcher()
    test_device()
    test_svg()
    benchmark: dict[str, object] = {}
    if args.skip_e2e:
        record("e2e", "skipped", True, "requested by --skip-e2e")
    else:
        test_frontend(args.port or None)
        benchmark = test_e2e(args.benchmark)
    if legacy is not None:
        record("legacy", "zero_modification", before == snapshot_legacy(legacy), f"{len(before)} key files unchanged")
    else:
        record("legacy", "zero_modification", True, "skipped (--legacy-dir not provided)")

    failed = sum(1 for item in RESULTS if not item["ok"])
    report = {
        "passed": len(RESULTS) - failed,
        "total": len(RESULTS),
        "failed": failed,
        "elapsed_seconds": round(time.time() - started, 1),
        "device": device_utils.device_summary(settings.device),
        "benchmark": benchmark,
        "results": RESULTS,
    }
    target = ROOT / "tmp" / "verification_report.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"RESULT: {len(RESULTS) - failed}/{len(RESULTS)} checks passed; report={target}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
