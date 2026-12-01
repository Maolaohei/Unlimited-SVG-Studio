"""Unlimited-SVG Studio — a portable local WebUI for baidu/Unlimited-SVG.

The application keeps all mutable paths relative to the repository, selects
CUDA / Intel XPU / CPU through device_utils, and can stream a stroke-by-stroke
SVG preview while the model is generating.
"""
from __future__ import annotations

import argparse
import base64
import gc
import html
import io
import json
import os
import queue
import re
import threading
import time
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

# config must run before torch / transformers / gradio / huggingface_hub imports.
from config import VERSION, settings

import gradio as gr
import torch
from huggingface_hub import snapshot_download
from PIL import Image, ImageChops, ImageOps
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import (
    AutoModel,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)
from transformers.cache_utils import Cache

import device_utils
import patch_remote

ET.register_namespace("", "http://www.w3.org/2000/svg")

EXACT_MODE = "精确模式（图表 / Logo / CAD / 文字）"
NATURAL_MODE = "自然模式（风景 / 人物 / 复杂插画）"
CUSTOM_MODE = "自定义温度"
RES_1024 = "标准档 1024×1024（省显存 / 适合 Logo 与常规图）"
RES_2048 = "高清档 2048×2048（适合 CAD / 密集小字 / 复杂 UI）"
KV_AUTO = "自动（推荐：最大长度 > 12288 时启 INT8，短图用 BF16 提速）"
KV_ALWAYS = "始终开启 INT8（最省显存）"
KV_OFF = "始终关闭（原生 BF16，最高速度）"

VISIBLE_TAGS = ("path", "rect", "circle", "ellipse", "polygon", "polyline", "line", "text")
VOID_TAGS = ("br", "img", "input", "meta", "link", "hr")

model = None
tokenizer = None
original_generate = None
runtime_info: list[str] = []
device = "cpu"
compute_dtype = torch.bfloat16
GENERATION_LOCK = threading.Lock()
ACTIVE_STOP_EVENT: threading.Event | None = None
HISTORY_MAP: dict[str, str] = {}


def _runtime_device_label() -> str:
    return {
        "cuda": "NVIDIA CUDA",
        "xpu": "Intel XPU",
        "cpu": "CPU",
    }.get(device, device.upper())


def get_runtime_summary() -> str:
    if model is None:
        try:
            info = device_utils.device_summary(settings.device)
            return (
                f"Unlimited-SVG Studio v{VERSION} · 待加载模型 · "
                f"设备={info['name']} ({info['device'].upper()}) · "
                f"显存={info['total_vram_gb']:.1f} GB"
            )
        except Exception as exc:
            return f"Unlimited-SVG Studio v{VERSION} · 设备检测失败：{type(exc).__name__}"
    return (
        f"Unlimited-SVG Studio v{VERSION} · 设备={device_utils.get_device_name(device)} "
        f"({_runtime_device_label()}) · {device_utils.get_vram_status(device)}"
    )


def flatten_alpha(image: Image.Image) -> Image.Image:
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def trim_whitespace(image: Image.Image, tolerance: int = 8) -> Image.Image:
    if image.width < 8 or image.height < 8:
        return image
    bg = Image.new(image.mode, image.size, image.getpixel((0, 0)))
    diff = ImageChops.difference(image, bg)
    diff = ImageChops.add(diff, diff, 2.0, -tolerance)
    bbox = diff.getbbox()
    return image.crop(bbox) if bbox else image


def pad_with_box(image: Image.Image, img_size: int):
    iw, ih = image.size
    ratio = iw / ih
    if ratio > 1.0:
        content_w = img_size
        content_h = max(1, round(ih / iw * img_size))
    else:
        content_h = img_size
        content_w = max(1, round(iw / ih * img_size))
    pad_x = round((img_size - content_w) * 0.5)
    pad_y = round((img_size - content_h) * 0.5)
    canvas = ImageOps.pad(
        image, (img_size, img_size), method=Image.Resampling.BICUBIC, color=(127, 127, 127)
    )
    return canvas, (pad_x, pad_y, content_w, content_h)


def image_to_data_uri(image: Image.Image) -> str:
    buf = io.BytesIO()
    rgb = image.convert("RGB")
    max_side = 1600
    if max(rgb.size) > max_side:
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    rgb.save(buf, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def resolve_model_path() -> str:
    candidate = Path(settings.model_id).expanduser()
    if not candidate.is_absolute():
        candidate = settings.base_dir / candidate
    if candidate.exists():
        return str(candidate.resolve())
    return snapshot_download(settings.model_id)


def audit_visual_sdpa(model_path: str) -> int:
    count = 0
    for path in Path(model_path).rglob("*.py"):
        try:
            text = path.read_text(encoding="utf-8")
        except Exception:
            continue
        count += text.count("scaled_dot_product_attention")
    return count


def _quantize_decoder_only(model_obj):
    from torchao.quantization import Int8WeightOnlyConfig, quantize_

    targets = [
        (name, module)
        for name, module in model_obj.named_modules()
        if isinstance(module, torch.nn.Linear) and name.startswith("model.layers.")
    ]
    quantized = 0
    for _, module in targets:
        if module.weight.numel() < 1024:
            continue
        try:
            quantize_(module, Int8WeightOnlyConfig(set_inductor_config=False))
            quantized += 1
        except Exception:
            continue
    return quantized, len(targets)


def _load_auto_model(model_path: str, attn_impl: str, options: dict):
    return AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=compute_dtype,
        attn_implementation=attn_impl,
        **options,
    ).eval()


def load_model() -> None:
    global model, tokenizer, original_generate, runtime_info, device, compute_dtype
    if model is not None:
        return

    runtime_info = []
    device = device_utils.select_device(settings.device)
    compute_dtype = device_utils.get_compute_dtype(device)
    runtime_info.append(f"Device={device_utils.get_device_name(device)} ({_runtime_device_label()})")

    model_path = resolve_model_path()
    patch_stats = patch_remote.patch_model(
        model_path,
        target_device=device,
        hf_home=os.getenv("HF_HOME"),
        skip=settings.skip_remote_patch,
    )
    if patch_stats.skipped:
        runtime_info.append("RemotePatch=skipped(USVG_SKIP_REMOTE_PATCH=1)")
    else:
        runtime_info.append(
            f"RemotePatch={patch_stats.files_changed} file(s), backups={patch_stats.backups_created}"
        )
    sdpa_count = audit_visual_sdpa(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    options = {"low_cpu_mem_usage": True}
    weights = list(Path(model_path).glob("model*.safetensors"))
    if len(weights) == 1:
        with safe_open(weights[0], framework="pt", device="cpu") as shard:
            if shard.metadata() is None:
                options = {"low_cpu_mem_usage": False, "state_dict": load_file(weights[0])}

    loaded_attn = "sdpa"
    try:
        model = _load_auto_model(model_path, "sdpa", options)
    except Exception as exc:
        loaded_attn = "eager"
        runtime_info.append(f"Attention=eager (SDPA fallback: {type(exc).__name__})")
        model = _load_auto_model(model_path, "eager", options)
    else:
        runtime_info.append("Attention=SDPA")

    try:
        quantized, total = _quantize_decoder_only(model)
        if quantized:
            runtime_info.append(f"Quant=INT8(torchao {quantized}/{total} decoder linears)")
        else:
            runtime_info.append("Quant=BF16(torchao found no eligible layers)")
    except Exception as exc:
        runtime_info.append(f"Quant=BF16(skip INT8: {type(exc).__name__})")

    model = model.to(device)
    model.model._vision_device = device
    model.model._vision_dtype = torch.bfloat16
    original_generate = model.generate
    runtime_info.append(f"VisionSDPA={sdpa_count} ops")
    runtime_info.append(f"ResidentVRAM={device_utils.get_vram_status(device)}")


def set_vision_offload(enabled: bool) -> None:
    if model is None or not hasattr(model, "model"):
        return
    target = "cpu" if enabled else device
    dtype = torch.float32 if enabled else torch.bfloat16
    for name in ("sam_model", "vision_model", "projector"):
        sub = getattr(model.model, name, None)
        if sub is not None:
            sub.to(target, dtype=dtype)
    model.model._vision_device = target
    model.model._vision_dtype = dtype


class Int8KVCache(Cache):
    """8-bit KV cache using optimum-quanto qint8 per-token quantization."""

    def __init__(self, num_layers: int, target_device: str):
        super().__init__()
        self.num_layers = num_layers
        self.device = target_device
        self._qkeys = [None] * num_layers
        self._qvalues = [None] * num_layers
        self._lengths = [0] * num_layers
        self._seen_tokens = 0
        try:
            from optimum.quanto import qint8, quantize_weight
            self._quantize_weight = quantize_weight
            self._qint8 = qint8
        except Exception:
            self._quantize_weight = None
            self._qint8 = None

    def _quantize(self, tensor: torch.Tensor):
        if self._quantize_weight is None:
            raise RuntimeError("optimum-quanto is unavailable")
        t = tensor.contiguous()
        shape = tuple(t.shape)
        flat = t.reshape(-1, shape[-1])
        scale = flat.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
        qtensor = self._quantize_weight(flat, self._qint8, axis=-1, scale=scale, optimized=False)
        return qtensor, shape

    @staticmethod
    def _dequantize(entry):
        qtensor, shape = entry
        return qtensor.dequantize().reshape(shape)

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, cache_kwargs=None):
        if layer_idx >= self.num_layers:
            raise IndexError(f"layer_idx {layer_idx} >= num_layers {self.num_layers}")
        if self._qkeys[layer_idx] is None:
            keys = key_states.contiguous()
            values = value_states.contiguous()
        else:
            keys = torch.cat([self._dequantize(self._qkeys[layer_idx]), key_states], dim=-2)
            values = torch.cat([self._dequantize(self._qvalues[layer_idx]), value_states], dim=-2)
        self._qkeys[layer_idx] = self._quantize(keys)
        self._qvalues[layer_idx] = self._quantize(values)
        self._lengths[layer_idx] = keys.shape[-2]
        if layer_idx == 0:
            self._seen_tokens += key_states.shape[-2]
        return keys, values

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if 0 <= layer_idx < len(self._lengths):
            return self._lengths[layer_idx]
        return 0

    def get_max_cache_shape(self):
        return None

    def reset(self):
        self._qkeys = [None] * self.num_layers
        self._qvalues = [None] * self.num_layers
        self._lengths = [0] * self.num_layers
        self._seen_tokens = 0

    def __len__(self):
        return sum(1 for item in self._qkeys if item is not None)


class CancelStoppingCriteria(StoppingCriteria):
    def __init__(self, stop_event: threading.Event):
        super().__init__()
        self.stop_event = stop_event

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        return self.stop_event.is_set()


def request_stop():
    global ACTIVE_STOP_EVENT
    event = ACTIVE_STOP_EVENT
    if event is not None:
        event.set()
        return "⏹ 收到停止请求，当前 token 结束后退出并抢救已绘制内容..."
    return "当前没有运行中的生成任务。"


def _kv_enabled(kv_mode: str, max_tokens: int) -> bool:
    if kv_mode == KV_ALWAYS:
        return True
    if kv_mode == KV_OFF:
        return False
    return int(max_tokens) > 12288


# ---------------------------------------------------------------------------
# SVG live preview / playback / post-processing helpers
# ---------------------------------------------------------------------------

def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _strip_incomplete_tail(fragment: str) -> str:
    return re.sub(r"<[^>]*$", "", fragment)


def _truncate_unclosed_block(fragment: str, tag: str) -> str:
    opens = list(re.finditer(r"<" + tag + r"\b[^>]*>", fragment, re.IGNORECASE))
    closes = list(re.finditer(r"</" + tag + r"\s*>", fragment, re.IGNORECASE))
    if len(opens) > len(closes):
        return fragment[: opens[-1].start()]
    return fragment


def build_live_preview_svg(raw_text: str):
    """Return (valid_svg_or_None, visible_element_count)."""
    if not raw_text:
        return None, 0
    match = re.search(r"<svg\b[^>]*>", raw_text, re.IGNORECASE | re.DOTALL)
    if not match:
        return None, 0
    fragment = raw_text[match.start():]
    close = re.search(r"</svg\s*>", fragment, re.IGNORECASE)
    if close:
        fragment = fragment[: close.end()]
    else:
        fragment = _strip_incomplete_tail(fragment)
        for block in ("defs", "style"):
            fragment = _truncate_unclosed_block(fragment, block)

    stack: list[str] = []
    for token in re.findall(r"<[^>]+>", fragment):
        if token.startswith("</"):
            close_match = re.match(r"</\s*([A-Za-z0-9:_-]+)", token)
            if not close_match:
                continue
            tag = _local_tag(close_match.group(1))
            if stack and stack[-1] == tag:
                stack.pop()
            elif tag in stack:
                while stack and stack[-1] != tag:
                    stack.pop()
                if stack:
                    stack.pop()
        elif token.startswith("<!") or token.startswith("<?"):
            continue
        else:
            open_match = re.match(r"<\s*([A-Za-z0-9:_-]+)", token)
            if not open_match:
                continue
            tag = _local_tag(open_match.group(1))
            if token.rstrip().endswith("/>") or tag.lower() in VOID_TAGS:
                continue
            stack.append(tag)
    if not fragment.lower().rstrip().endswith("</svg>"):
        fragment += "".join("</" + tag + ">" for tag in reversed(stack) if tag.lower() not in VOID_TAGS)
    if not fragment.lower().rstrip().endswith("</svg>"):
        fragment += "</svg>"
    try:
        ET.fromstring(fragment)
    except Exception:
        return None, 0
    count = len(re.findall(r"<(?:" + "|".join(VISIBLE_TAGS) + r")\b", fragment, re.IGNORECASE))
    return fragment, count


def build_live_html(svg_code: str | None, elem_count: int) -> str:
    if not svg_code:
        return ""
    return (
        "<style>"
        ".live-wrap{position:relative;width:100%;min-height:420px;background:#f8f9fa;border:1px solid #ddd;"
        "border-radius:10px;padding:14px;overflow:auto;box-sizing:border-box}"
        ".live-badge{position:absolute;top:10px;left:12px;background:#111;color:#fff;font:12px/1.5 sans-serif;"
        "padding:5px 9px;border-radius:999px;z-index:2;opacity:.9}"
        ".live-svg{display:flex;align-items:center;justify-content:center;min-height:380px}"
        ".live-svg svg{width:100%;height:auto;max-height:560px;display:block;margin:auto}"
        "</style>"
        '<div class="live-wrap"><div class="live-badge">实时绘制中 · 已生成 ' + str(elem_count) + ' 笔</div>'
        '<div class="live-svg">' + svg_code + "</div></div>"
    )


def _float_or_zero(value, default=0.0):
    try:
        return float(str(value).strip())
    except Exception:
        return default


def _is_gray_fill(fill: str) -> bool:
    value = (fill or "").strip().lower().replace(" ", "")
    return value in (
        "#7f7f7f", "#808080", "rgb(127,127,127)", "rgb(128,128,128)",
        "gray", "grey", "#7e7e7e", "#818181",
    )


def _remove_full_gray_rect(root, img_size: int):
    removed = 0
    for parent in list(root.iter()):
        for child in list(parent):
            if _local_tag(child.tag) != "rect":
                continue
            attrs = child.attrib
            fill = attrs.get("fill", "")
            style = attrs.get("style", "")
            if "fill:" in style:
                fill = style.split("fill:", 1)[1].split(";", 1)[0]
            if not _is_gray_fill(fill):
                continue
            x = _float_or_zero(attrs.get("x", 0))
            y = _float_or_zero(attrs.get("y", 0))
            w = _float_or_zero(attrs.get("width", 0))
            h = _float_or_zero(attrs.get("height", 0))
            if x <= img_size * 0.02 and y <= img_size * 0.02 and w >= img_size * 0.95 and h >= img_size * 0.95:
                parent.remove(child)
                removed += 1
    return removed


def _slim_svg_text(text: str) -> str:
    def fix_number(match):
        value = float(match.group(1))
        return ("%.2f" % value).rstrip("0").rstrip(".")

    text = re.sub(r"(?<![\w#])(-?\d+\.\d{3,})(?![\w])", fix_number, text)
    text = re.sub(r"<g\b[^>]*>\s*</g>", "", text, flags=re.IGNORECASE)
    return text


def postprocess_svg(svg_code: str, pad_info: tuple[int, int, int, int], img_size: int,
                    remove_gray: bool = True, slim: bool = True):
    before_bytes = len(svg_code.encode("utf-8"))
    pad_x, pad_y, content_w, content_h = pad_info
    try:
        root = ET.fromstring(svg_code)
    except Exception:
        return svg_code, before_bytes, before_bytes, 0, content_w, content_h

    removed = _remove_full_gray_rect(root, img_size) if remove_gray else 0
    vb_raw = root.attrib.get("viewBox") or root.attrib.get("viewbox")
    if vb_raw:
        parts = [part for part in re.split(r"[\s,]+", vb_raw.strip()) if part]
        if len(parts) == 4:
            vx, vy, vw, vh = [float(part) for part in parts]
        else:
            vx, vy, vw, vh = 0.0, 0.0, float(img_size), float(img_size)
    else:
        vx, vy, vw, vh = 0.0, 0.0, float(img_size), float(img_size)

    new_vb = (
        vx + (pad_x / img_size) * vw,
        vy + (pad_y / img_size) * vh,
        max(0.01, (content_w / img_size) * vw),
        max(0.01, (content_h / img_size) * vh),
    )
    root.set("viewBox", "%.2f %.2f %.2f %.2f" % new_vb)
    root.set("width", "%.2f" % content_w)
    root.set("height", "%.2f" % content_h)

    try:
        text = ET.tostring(root, encoding="unicode")
    except Exception:
        text = svg_code
    if slim:
        text = _slim_svg_text(text)
    try:
        ET.fromstring(text)
    except Exception:
        text = svg_code
        after_bytes = len(text.encode("utf-8"))
        return text, before_bytes, after_bytes, removed, content_w, content_h
    after_bytes = len(text.encode("utf-8"))
    return text, before_bytes, after_bytes, removed, content_w, content_h


def detect_repeated_loop(text: str) -> bool:
    if not text:
        return False
    tags = re.findall(r"<(?:" + "|".join(VISIBLE_TAGS) + r")\b[^>]*>", text, re.IGNORECASE)
    if len(tags) >= 8 and len(set(tags[-8:])) == 1:
        return True
    if len(text) >= 120:
        tail = text[-120:]
        if len(tail) >= 60 and text.count(tail) >= 5:
            return True
    return False


def trim_loop_tail(text: str) -> str:
    tags = re.findall(r"<(?:" + "|".join(VISIBLE_TAGS) + r")\b[^>]*>", text, re.IGNORECASE)
    if len(tags) >= 8 and len(set(tags[-8:])) == 1:
        last = tags[-1]
        positions = [match.start() for match in re.finditer(re.escape(last), text)]
        if len(positions) >= 8:
            text = text[: positions[-8]]
    if len(text) >= 120:
        tail = text[-120:]
        if len(tail) >= 60 and text.count(tail) >= 5:
            while text.endswith(tail):
                text = text[:-len(tail)]
    return text


def _viewbox_from_svg(svg_code: str, fallback: int = 1024):
    try:
        root = ET.fromstring(svg_code)
        vb = root.attrib.get("viewBox") or root.attrib.get("viewbox")
        if vb:
            parts = [float(item) for item in re.split(r"[\s,]+", vb.strip()) if item]
            if len(parts) == 4 and parts[2] > 0 and parts[3] > 0:
                return parts
    except Exception:
        pass
    return [0.0, 0.0, float(fallback), float(fallback)]


def build_interactive_html(svg_code: str, image_data_uri: str = "", canvas_size: int = 1024) -> str:
    vb = _viewbox_from_svg(svg_code, canvas_size)
    svg_json = json.dumps(svg_code)
    image_json = json.dumps(image_data_uri)
    vb_json = json.dumps(vb)
    doc = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box} html,body{margin:0;height:100%;font:13px -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#202124;color:#e8eaed}
#app{display:flex;flex-direction:column;height:100%;min-height:680px}
.toolbar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:8px 10px;background:#2b2c2f;border-bottom:1px solid #444}
.toolbar button,.toolbar select,.toolbar input[type=range]{font:12px inherit}
.toolbar button{background:#3c4043;color:#eee;border:1px solid #555;border-radius:6px;padding:5px 9px;cursor:pointer}
.toolbar button:hover{background:#4a4d51}
.toolbar button.active{background:#8ab4f8;color:#111}
.toolbar .spacer{flex:1}
#viewport{position:relative;flex:1;overflow:hidden;background:#fff;touch-action:none;min-height:460px}
#viewport.checker{background-color:#eee;background-image:linear-gradient(45deg,#ccc 25%,transparent 25%),linear-gradient(-45deg,#ccc 25%,transparent 25%),linear-gradient(45deg,transparent 75%,#ccc 75%),linear-gradient(-45deg,transparent 75%,#ccc 75%);background-size:24px 24px;background-position:0 0,0 12px,12px -12px,-12px 0}
#viewport.dark{background:#333}
#transform{position:absolute;left:0;top:0;width:100%;height:100%;transform-origin:0 0;will-change:transform}
#svg-host,#orig{position:absolute;left:0;top:0;width:100%;height:100%}
#svg-host svg{width:100%;height:100%;display:block}
#orig{object-fit:fill;opacity:0;pointer-events:none;transition:opacity .08s}
#hint{position:absolute;right:10px;bottom:10px;background:rgba(0,0,0,.65);padding:5px 8px;border-radius:6px;color:#fff;font-size:11px}
.bottom{display:flex;flex-wrap:wrap;gap:10px;align-items:center;padding:8px 10px;background:#2b2c2f;border-top:1px solid #444}
.bottom input[type=range]{min-width:160px}
#stepLabel{min-width:110px;text-align:center;font-variant-numeric:tabular-nums}
#compareWrap{display:flex;gap:8px;align-items:center}
</style></head><body>
<div id="app">
  <div class="toolbar">
    <button id="btnPlay">▶ 播放</button>
    <button id="btnReset">重置视图</button>
    <span>背景</span>
    <button class="bgBtn active" data-bg="white">白底</button>
    <button class="bgBtn" data-bg="checker">棋盘格</button>
    <button class="bgBtn" data-bg="dark">深灰</button>
    <span class="spacer"></span>
    <button id="btnPng">导出 PNG (2x)</button>
  </div>
  <div id="viewport" class="white">
    <div id="transform"><div id="svg-host"></div><img id="orig" alt="original"></div>
    <div id="hint">滚轮缩放 · 左键拖拽 · 双击重置</div>
  </div>
  <div class="bottom">
    <span>绘制进度</span><input id="step" type="range" min="0" max="1" value="1"><span id="stepLabel">第 1 / 1 笔</span>
    <span>倍速</span><select id="speed"><option value="1">1x</option><option value="3">3x</option><option value="10">10x</option></select>
    <div id="compareWrap"><span>原图</span><input id="opacity" type="range" min="0" max="100" value="0"><button id="btnHold">按住对比原图</button></div>
  </div>
</div>
<script>
const svgCode = __SVG__;
const imageData = __IMAGE__;
const viewBox = __VIEWBOX__;
const host = document.getElementById('svg-host');
const orig = document.getElementById('orig');
host.innerHTML = svgCode;
const svg = host.querySelector('svg');
if (imageData) { orig.src = imageData; } else { document.getElementById('compareWrap').style.display = 'none'; }
const all = Array.from(svg.querySelectorAll('path,rect,circle,ellipse,polygon,polyline,line,text'));
const nodes = all.filter(n => !(n.closest && n.closest('defs')));
let step = nodes.length;
const slider = document.getElementById('step');
slider.max = String(Math.max(1,nodes.length));
slider.value = String(step);
function setStep(k){
  step = Math.max(0, Math.min(nodes.length, Number(k)));
  nodes.forEach((n,i)=> { n.style.display = i < step ? '' : 'none'; });
  slider.value = String(step);
  document.getElementById('stepLabel').textContent = '第 ' + step + ' / ' + nodes.length + ' 笔';
}
setStep(step);
slider.addEventListener('input', e => setStep(e.target.value));
let timer = null;
function play(){
  if (timer) return;
  if (step >= nodes.length) setStep(0);
  document.getElementById('btnPlay').textContent = '⏸ 暂停';
  const speed = Number(document.getElementById('speed').value || 1);
  timer = setInterval(()=> { if (step >= nodes.length) { pause(); return; } setStep(step+1); }, 1000/speed);
}
function pause(){ if(timer){clearInterval(timer);timer=null;} document.getElementById('btnPlay').textContent='▶ 播放'; }
document.getElementById('btnPlay').addEventListener('click', ()=> timer ? pause() : play());
document.getElementById('speed').addEventListener('change', ()=> { if(timer){pause();play();} });
let scale=1, tx=0, ty=0;
const view = document.getElementById('viewport');
const trans = document.getElementById('transform');
function apply(){ trans.style.transform = 'translate(' + tx + 'px,' + ty + 'px) scale(' + scale + ')'; }
view.addEventListener('wheel', e=> {
  e.preventDefault();
  const rect=view.getBoundingClientRect();
  const mx=e.clientX-rect.left, my=e.clientY-rect.top;
  const old=scale; scale=Math.max(.2, Math.min(20, scale * (e.deltaY<0?1.12:1/1.12)));
  tx = mx - (mx-tx)*(scale/old); ty = my - (my-ty)*(scale/old); apply();
}, {passive:false});
let dragging=false, lx=0, ly=0;
view.addEventListener('pointerdown', e=> { if(e.button!==0) return; dragging=true; lx=e.clientX; ly=e.clientY; view.setPointerCapture(e.pointerId); });
view.addEventListener('pointermove', e=> { if(!dragging) return; tx += e.clientX-lx; ty += e.clientY-ly; lx=e.clientX; ly=e.clientY; apply(); });
view.addEventListener('pointerup', ()=> dragging=false);
view.addEventListener('pointercancel', ()=> dragging=false);
view.addEventListener('dblclick', ()=> { scale=1;tx=0;ty=0;apply(); });
document.getElementById('btnReset').addEventListener('click', ()=> {scale=1;tx=0;ty=0;apply();});
document.querySelectorAll('.bgBtn').forEach(b=> b.addEventListener('click', ()=> {
  document.querySelectorAll('.bgBtn').forEach(x=>x.classList.remove('active')); b.classList.add('active');
  view.className = b.dataset.bg;
}));
const opacity = document.getElementById('opacity');
opacity.addEventListener('input', ()=> { orig.style.opacity = String(Number(opacity.value)/100); });
const hold = document.getElementById('btnHold');
hold.addEventListener('pointerdown', ()=> { orig.style.opacity='1'; });
hold.addEventListener('pointerup', ()=> { orig.style.opacity=String(Number(opacity.value)/100); });
hold.addEventListener('pointerleave', ()=> { orig.style.opacity=String(Number(opacity.value)/100); });
document.getElementById('btnPng').addEventListener('click', ()=> {
  const clone = svg.cloneNode(true);
  const w = (viewBox[2] || 1024), h = (viewBox[3] || 1024);
  clone.setAttribute('width', String(w)); clone.setAttribute('height', String(h));
  const xml = new XMLSerializer().serializeToString(clone);
  const blob = new Blob([xml], {type:'image/svg+xml;charset=utf-8'});
  const url = URL.createObjectURL(blob);
  const img = new Image();
  img.onload = ()=> {
    const canvas=document.createElement('canvas'); canvas.width=Math.round(w*2); canvas.height=Math.round(h*2);
    const ctx=canvas.getContext('2d'); ctx.drawImage(img,0,0,canvas.width,canvas.height);
    canvas.toBlob(b=> { const a=document.createElement('a'); a.href=URL.createObjectURL(b); a.download='unlimited-svg-2x.png'; a.click(); URL.revokeObjectURL(a.href); }, 'image/png');
    URL.revokeObjectURL(url);
  };
  img.src=url;
});
</script></body></html>"""
    doc = doc.replace("__SVG__", svg_json).replace("__IMAGE__", image_json).replace("__VIEWBOX__", vb_json)
    return '<iframe style="width:100%;height:700px;border:1px solid #ddd;border-radius:10px;background:#202124" sandbox="allow-scripts allow-downloads" srcdoc="' + html.escape(doc, quote=True) + '"></iframe>'


def generate_svg(image_path, mode, resolution, enable_trim, auto_small, kv_mode, custom_temp,
                 max_tokens, remove_gray, slim_svg):
    global ACTIVE_STOP_EVENT
    if not image_path:
        raise gr.Error("请先上传一张图片。")
    if not GENERATION_LOCK.acquire(blocking=False):
        yield "⏳ 已有生成任务在运行，请等待当前任务结束。", "", "", None
        return
    stop_event = threading.Event()
    ACTIVE_STOP_EVENT = stop_event
    vision_offload = False
    try:
        yield "⏳ 正在加载模型（首次约 15 秒）...", "", "", None
        load_model()
        total_vram = device_utils.get_total_vram_gb(device)
        requested = 2048 if "2048" in resolution else 1024
        with Image.open(image_path) as image:
            processed = flatten_alpha(ImageOps.exif_transpose(image))
            if enable_trim:
                processed = trim_whitespace(processed)
        smart_note = ""
        if requested == 2048 and auto_small and max(processed.size) <= 1024:
            img_size = 1024
            vision_mode = f"{_runtime_device_label()}-SDPA"
            smart_note = "（原图长边≤1024，自动使用 1024 档）"
        elif requested == 2048 and device != "cpu" and total_vram < 16.0:
            img_size = 2048
            vision_mode = "CPU-Offload"
            vision_offload = True
        else:
            img_size = requested
            vision_mode = f"{_runtime_device_label()}-SDPA"

        canvas, pad_info = pad_with_box(processed, img_size)
        image_data_uri = image_to_data_uri(processed)
        if vision_offload:
            set_vision_offload(True)

        if mode == EXACT_MODE:
            temperature = 0.0
        elif mode == NATURAL_MODE:
            temperature = 0.6
        else:
            temperature = float(custom_temp)
        use_kv = _kv_enabled(kv_mode, int(max_tokens))
        kv_label = "INT8" if use_kv else "BF16"

        device_utils.reset_peak_memory(device)
        run_info: list[str] = []
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=False, timeout=0.2)
        result: dict[str, object] = {}

        def patched_generate(*args, **kwargs):
            kwargs.pop("temperature", None)
            kwargs.update(
                max_new_tokens=int(max_tokens),
                no_repeat_ngram_size=0,
                repetition_penalty=1.0,
            )
            if temperature <= 0.0:
                kwargs["do_sample"] = False
            else:
                kwargs["do_sample"] = True
                kwargs["temperature"] = temperature
            kwargs["streamer"] = streamer
            kwargs["stopping_criteria"] = StoppingCriteriaList([CancelStoppingCriteria(stop_event)])
            cache_obj = None
            if use_kv:
                try:
                    cache_obj = Int8KVCache(model.config.num_hidden_layers, device)
                    kwargs["past_key_values"] = cache_obj
                except Exception as exc:
                    run_info.append(f"KV=BF16(init failed: {type(exc).__name__})")
                    cache_obj = None
            try:
                output = original_generate(*args, **kwargs)
                if cache_obj is not None:
                    run_info.append("KV=INT8(optimum-quanto)")
                return output
            except Exception as exc:
                if cache_obj is not None:
                    kwargs.pop("past_key_values", None)
                    run_info.append(f"KV=BF16(fallback: {type(exc).__name__})")
                    return original_generate(*args, **kwargs)
                raise

        model.generate = patched_generate
        started = time.time()
        stamp = time.strftime("%Y%m%d_%H%M%S")
        raw_file = settings.output_dir / f"svg_{stamp}.txt"
        svg_file = settings.output_dir / f"svg_{stamp}.svg"
        user_stopped = False
        loop_tripped = False

        with TemporaryDirectory(dir=str(settings.temp_dir)) as directory:
            prepared = Path(directory) / "input.png"
            canvas.save(prepared)

            def worker():
                try:
                    result["raw"] = model.infer(
                        tokenizer,
                        prompt="<image> SVG:",
                        image_file=str(prepared),
                        output_path=directory,
                        base_size=img_size,
                        image_size=img_size,
                        crop_mode=False,
                        eval_mode=True,
                    )
                except Exception:
                    result["error"] = traceback.format_exc()
                finally:
                    result["done"] = True
                    try:
                        streamer.on_finalized_text("", stream_end=True)
                    except Exception:
                        pass

            thread = threading.Thread(target=worker, daemon=True)
            thread.start()
            raw_text = ""
            last_emit = 0.0
            last_live_svg = None
            last_live_count = 0
            while True:
                chunk = None
                try:
                    chunk = streamer.text_queue.get(timeout=0.15)
                except queue.Empty:
                    pass
                if chunk:
                    raw_text += chunk
                if detect_repeated_loop(raw_text) and not loop_tripped:
                    loop_tripped = True
                    stop_event.set()
                    run_info.append("⚠️ 检测到重复循环已自动熔断并抢救有效图形（已移除重复尾部）")
                now = time.time()
                if now - last_emit >= 0.8 or result.get("done"):
                    new_live_svg, new_count = build_live_preview_svg(raw_text)
                    if new_live_svg:
                        last_live_svg, last_live_count = new_live_svg, new_count
                    live_svg, elem_count = last_live_svg, last_live_count
                    elapsed = now - started
                    token_count = len(tokenizer.encode(raw_text, add_special_tokens=False)) if raw_text else 0
                    token_speed = token_count / max(elapsed, 0.01)
                    status = (
                        f"⏳ 绘制中... 已生成 {elem_count} 个图元 | {token_count} tokens "
                        f"({token_speed:.1f} tok/s) | 耗时 {elapsed:.1f}s | "
                        f"{device_utils.get_vram_status(device)} | {img_size}px (Vision={vision_mode}) | KV={kv_label}"
                    )
                    if not result.get("done"):
                        yield status, build_live_html(live_svg, elem_count), raw_text, None
                    last_emit = now
                if result.get("done") and streamer.text_queue.empty():
                    break
            thread.join(timeout=5)
            user_stopped = stop_event.is_set() and not loop_tripped

        if result.get("error"):
            yield f"❌ 推理失败：{str(result['error']).splitlines()[-1][:300]}", "", "", None
            return
        raw = str(result.get("raw") or raw_text)
        if loop_tripped:
            raw = trim_loop_tail(raw)
        svg_match = re.search(r"<svg\b.*?</svg>", raw or "", re.DOTALL | re.IGNORECASE)
        if svg_match:
            svg_code = svg_match.group()
        else:
            svg_code, _ = build_live_preview_svg(raw or raw_text)
        if not svg_code:
            yield "⚠️ 未生成可解析的 SVG，请重试或增加最大生成长度。", build_live_html(None, 0), raw or raw_text, None
            return
        final_svg, before_bytes, after_bytes, removed_gray, out_w, out_h = postprocess_svg(
            svg_code, pad_info, img_size, remove_gray=remove_gray, slim=slim_svg
        )
        raw_file.write_text(raw or "", encoding="utf-8")
        svg_file.write_text(final_svg, encoding="utf-8")
        device_utils.synchronize(device)
        elapsed = time.time() - started
        peak_gb = device_utils.get_peak_vram_gb(device)
        gc.collect()
        device_utils.empty_cache(device)
        size_note = " / ".join([
            f"{before_bytes} B -> {after_bytes} B" if slim_svg else f"{after_bytes} B",
            f"去灰边={removed_gray}",
            f"输出比例={out_w}x{out_h}",
        ])
        notes = []
        if user_stopped:
            notes.append("⏹ 已手动停止，已抢救有效图形")
        if loop_tripped:
            notes.append("⚠️ 检测到重复循环已自动熔断并抢救有效图形（已移除重复尾部）")
        if smart_note:
            notes.append(smart_note)
        meta = " | ".join(runtime_info + run_info)
        status = (
            f"✅ 完成！耗时 {elapsed:.1f}s | {img_size}px (Vision={vision_mode}) | "
            f"峰值显存 {peak_gb:.2f} GB | {meta} | KV={kv_label} | {size_note} | 已保存 {svg_file.name}"
        )
        if notes:
            status = " | ".join(notes) + " | " + status
        final_html = build_interactive_html(final_svg, image_data_uri, img_size)
        yield status, final_html, final_svg, str(svg_file)
    finally:
        if vision_offload:
            try:
                set_vision_offload(False)
            except Exception:
                pass
        if model is not None and original_generate is not None:
            try:
                model.generate = original_generate
            except Exception:
                pass
        ACTIVE_STOP_EVENT = None
        GENERATION_LOCK.release()


def history_labels():
    global HISTORY_MAP
    HISTORY_MAP = {}
    files = sorted(settings.output_dir.glob("svg_*.svg"), key=lambda path: path.stat().st_mtime, reverse=True)[:12]
    labels = []
    for path in files:
        mtime = time.strftime("%m-%d %H:%M:%S", time.localtime(path.stat().st_mtime))
        label = f"{path.name} | {mtime} | {path.stat().st_size / 1024:.1f} KB"
        HISTORY_MAP[label] = path.name
        labels.append(label)
    return labels


def refresh_history():
    labels = history_labels()
    return gr.update(choices=labels, value=labels[0] if labels else None)


def load_history(label):
    name = HISTORY_MAP.get(str(label))
    if not name:
        return "未选择历史记录。", "", "", None
    path = settings.output_dir / name
    if not path.exists():
        return "历史文件不存在。", "", "", None
    svg = path.read_text(encoding="utf-8")
    return (
        f"📂 已载入历史记录：{name} | {path.stat().st_size / 1024:.1f} KB",
        build_interactive_html(svg, "", 1024),
        svg,
        str(path),
    )


INITIAL_HISTORY = history_labels()

with gr.Blocks(title="Unlimited-SVG Studio") as demo:
    gr.Markdown(
        "## Unlimited-SVG Studio\n"
        "本地矢量转换工作台 · CUDA / Intel Arc XPU / CPU 自动适配 · "
        "实时逐笔预览与绘制回放"
    )
    runtime_box = gr.Textbox(value=get_runtime_summary(), label="运行环境", interactive=False)
    with gr.Row():
        with gr.Column(scale=1):
            img_input = gr.Image(type="filepath", label="上传图片（支持拖拽 / Ctrl+V 粘贴）")
            mode_radio = gr.Radio(
                choices=[EXACT_MODE, NATURAL_MODE, CUSTOM_MODE],
                value=EXACT_MODE,
                label="生成模式",
            )
            res_radio = gr.Radio(
                choices=[RES_1024, RES_2048],
                value=RES_1024,
                label="输入分辨率档位",
            )
            with gr.Accordion("显存与高级参数", open=False):
                trim_chk = gr.Checkbox(value=True, label="自动裁切四周纯色留白")
                auto_small_chk = gr.Checkbox(value=True, label="原图小于 1024px 时自动使用 1024 档")
                kv_mode_radio = gr.Radio(choices=[KV_AUTO, KV_ALWAYS, KV_OFF], value=KV_AUTO, label="8-bit KV Cache 策略")
                remove_gray_chk = gr.Checkbox(value=True, label="自动去除灰边、还原原图比例")
                slim_chk = gr.Checkbox(value=True, label="精简 SVG 体积（保留 2 位小数 & 移除空组）")
                temp_slider = gr.Slider(0.0, 0.8, value=0.3, step=0.1, label="自定义 Temperature")
                max_tokens_slider = gr.Slider(2048, 30000, value=16384, step=1024, label="最大生成长度 (max_new_tokens)")
            with gr.Row():
                run_btn = gr.Button("开始转换为 SVG", variant="primary")
                stop_btn = gr.Button("停止生成", variant="stop")
        with gr.Column(scale=1):
            status_box = gr.Textbox(label="运行状态与显存监控", interactive=False)
            with gr.Tabs():
                with gr.Tab("SVG 效果预览"):
                    svg_preview = gr.HTML()
                with gr.Tab("SVG 源码"):
                    svg_code_box = gr.Code(language="html", label="SVG 代码")
            download_file = gr.File(label="下载 .svg 文件")
    with gr.Tab("历史生成记录"):
        history_dropdown = gr.Dropdown(choices=INITIAL_HISTORY, value=INITIAL_HISTORY[0] if INITIAL_HISTORY else None, label="最近 12 条生成记录")
        history_refresh = gr.Button("刷新列表")
        history_status = gr.Textbox(label="历史状态", interactive=False)
        history_preview = gr.HTML()
        with gr.Accordion("历史 SVG 源码", open=False):
            history_code = gr.Code(language="html", label="历史 SVG 代码")
        history_file = gr.File(label="下载历史 SVG")

    run_btn.click(
        fn=generate_svg,
        inputs=[img_input, mode_radio, res_radio, trim_chk, auto_small_chk, kv_mode_radio,
                temp_slider, max_tokens_slider, remove_gray_chk, slim_chk],
        outputs=[status_box, svg_preview, svg_code_box, download_file],
    )
    stop_btn.click(fn=request_stop, outputs=status_box, concurrency_limit=4)
    history_dropdown.change(load_history, inputs=history_dropdown, outputs=[history_status, history_preview, history_code, history_file])
    history_refresh.click(refresh_history, outputs=history_dropdown)


def _parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Unlimited-SVG Studio")
    parser.add_argument("--server-port", type=int, default=None)
    parser.add_argument("--server-host", default=None)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--self-test", action="store_true", help="Generate one SVG and exit")
    parser.add_argument("--image", default="")
    parser.add_argument("--resolution", choices=["1024", "2048"], default="1024")
    parser.add_argument("--kv-mode", choices=["auto", "int8", "bf16"], default="auto")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--output-json", default="")
    return parser.parse_args(argv)


def run_self_test(args) -> int:
    if not args.image:
        raise SystemExit("--self-test requires --image")
    mode = EXACT_MODE
    resolution = RES_2048 if args.resolution == "2048" else RES_1024
    kv_mode = {"auto": KV_AUTO, "int8": KV_ALWAYS, "bf16": KV_OFF}[args.kv_mode]
    final = None
    started = time.time()
    for final in generate_svg(args.image, mode, resolution, True, False, kv_mode, 0.3, args.max_tokens, True, True):
        print(final[0], flush=True)
    payload = {
        "ok": bool(final and final[3]),
        "status": final[0] if final else "",
        "svg": final[3] if final else "",
        "wall_seconds": round(time.time() - started, 2),
        "device": device,
        "device_name": device_utils.get_device_name(device) if model is not None else "",
        "peak_vram_gb": round(device_utils.get_peak_vram_gb(device), 2),
    }
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return 0 if payload["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.self_test:
        return run_self_test(args)
    host = args.server_host or settings.host
    port = args.server_port or settings.port
    open_browser = settings.open_browser and not args.no_browser
    demo.queue(max_size=4, default_concurrency_limit=4).launch(
        server_name=host,
        server_port=port,
        inbrowser=open_browser,
        show_error=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
