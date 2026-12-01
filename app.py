# -*- coding: utf-8 -*-
"""Unlimited-SVG Studio — three-engine SVG workbench.

Engines: vtracer (instant CPU trace) | llama.cpp (GGUF on Vulkan) | pytorch (native XPU/CUDA/CPU).
Run: python app.py  (config in .env, see .env.example)
"""
from __future__ import annotations

import html
import json
import os
import time

import gradio as gr

import config
import svg_live
from engines.base import GenConfig
from engines.llamacpp_engine import LlamaCppEngine
from engines.pytorch_engine import KV_ALWAYS, KV_AUTO, KV_OFF, PyTorchEngine
from engines.vtracer_engine import VTracerEngine

ENGINES = {
    "vtracer": VTracerEngine(),
    "llamacpp": LlamaCppEngine(),
    "pytorch": PyTorchEngine(),
}


def _esc(s):
    return html.escape(s or "")


def generate_flow(
    image,
    engine_name,
    size,
    temperature,
    ngram,
    max_tokens,
    sharpen,
    kv_mode,
    speculative,
    progress=gr.Progress(track_tqdm=False),
):
    """Yields (live_html, status_md, svg_text) until done; saves outputs at the end."""
    if image is None:
        yield "", "❌ 请先上传图片", ""
        return
    engine = ENGINES[engine_name]
    cfg = GenConfig(
        max_tokens=int(max_tokens),
        temperature=float(temperature),
        ngram_repeat=int(ngram),
        speculative=bool(speculative),
    )
    t0 = time.time()
    acc = []
    live_html = ""
    ev = None
    try:
        if engine_name == "pytorch":
            stream = engine.generate(
                str(image), cfg, size=int(size), trim=True, remove_gray=True,
                slim=True, sharpen=bool(sharpen), kv_mode=kv_mode, smart=True,
            )
        else:
            stream = engine.generate(str(image), cfg)
        for ev in stream:
            if ev.kind == "token":
                acc.append(ev.text)
                now = time.time()
                kb = len("".join(acc)) / 1024.0
                if now - getattr(generate_flow, "_last", 0.0) >= svg_live.adaptive_refresh_interval(kb):
                    generate_flow._last = now
                    partial = "".join(acc)
                    try:
                        live_html = svg_live.build_live_preview_svg(partial)
                    except Exception:
                        pass
                    n_path = svg_live.count_visible_elements(partial)
                    tail = _esc(svg_live.stream_tail(partial))
                    stage = _esc(svg_live.extract_stream_stage(partial))
                    yield live_html, (
                        "🔄 **" + engine_name + "** 解码中 · 阶段 " + stage
                        + " · " + str(len(partial)) + " 字符 · " + str(n_path) + " 笔\n\n"
                        + "\u0060\u0060\u0060text\n" + tail + "\n\u0060\u0060\u0060"
                    ), partial
            elif ev.kind == "status":
                label = ev.text or str((ev.meta or {}).get("event", ""))
                if label:
                    yield live_html, "ℹ️ " + engine_name + ": " + _esc(label), "".join(acc)
            elif ev.kind == "error":
                yield live_html, "❌ " + _esc(ev.text), "".join(acc)
                return
            elif ev.kind == "done":
                break
    except Exception as exc:
        yield live_html, "❌ 异常: " + _esc(repr(exc)), "".join(acc)
        return

    svg_text = ev.text if (ev is not None and ev.kind == "done") else "".join(acc)
    meta = (ev.meta or {}) if ev is not None else {}
    if not svg_text or "<svg" not in svg_text:
        yield live_html, "❌ 未生成有效 SVG（" + engine_name + "）", "".join(acc)[-2000:]
        return
    try:
        svg_text = svg_live.postprocess_svg(svg_text)
    except Exception:
        pass
    n_path = svg_live.count_visible_elements(svg_text)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_svg = config.OUTPUTS_DIR / ("svg_" + stamp + "_" + engine_name + ".svg")
    out_svg.write_text(svg_text, encoding="utf-8")
    (config.OUTPUTS_DIR / ("svg_" + stamp + "_" + engine_name + ".txt")).write_text(
        json.dumps({"engine": engine_name, "meta": meta, "chars": len(svg_text)},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    total = time.time() - t0
    lines = ["✅ **" + engine_name + "** 完成 · " + str(n_path) + " 笔 · "
             + str(len(svg_text)) + " 字符 · " + str(round(total, 1)) + "s"]
    for k in ("vision_s", "first_token", "tokens", "vision_mode", "kv", "natural_close"):
        if k in meta:
            lines.append("- " + k + ": " + str(meta[k]))
    try:
        live_html = svg_live.build_interactive_html(svg_text)
    except Exception:
        live_html = svg_live.build_live_preview_svg(svg_text)
    yield live_html, "\n".join(lines), svg_text


def stop_flow(engine_name):
    ENGINES[engine_name].stop()
    return "⏹ 已请求停止"


with gr.Blocks(title="Unlimited-SVG Studio") as demo:
    gr.Markdown("# 🎨 Unlimited-SVG Studio\n位图 → 矢量 SVG：vtracer 即时描摹 / llama.cpp GGUF / PyTorch 原生")
    with gr.Row():
        with gr.Column(scale=4):
            image_in = gr.Image(label="输入图片", type="filepath", image_mode="RGBA")
            engine = gr.Radio(["vtracer", "llamacpp", "pytorch"], value="llamacpp", label="引擎")
            with gr.Accordion("采样参数", open=False):
                res_radio = gr.Radio([1024, 2048], value=2048, label="分辨率档（仅 pytorch）")
                temp_sl = gr.Slider(0.0, 1.0, step=0.05, value=0.0,
                                    label="temperature（vtracer: >0 = detail 预设）")
                ngram_sl = gr.Slider(0, 64, step=1, value=35,
                                     label="no_repeat_ngram（pytorch）；llama.cpp 用 DRY")
                maxtok_sl = gr.Slider(1024, 32768, step=1024, value=16384, label="max tokens")
                sharpen_chk = gr.Checkbox(value=True, label="细节锐化（仅 pytorch）")
            with gr.Accordion("llama.cpp / 显存选项", open=False):
                spec_chk = gr.Checkbox(value=False, label="ngram-map-k4v 推测解码（llama.cpp）")
                kv_radio = gr.Radio([KV_AUTO, KV_ALWAYS, KV_OFF], value=KV_AUTO,
                                    label="KV 量化（仅 pytorch）")
            go_btn = gr.Button("🚀 生成 SVG", variant="primary")
            stop_btn = gr.Button("⏹ 停止")
        with gr.Column(scale=6):
            live_html = gr.HTML(label="实时预览")
            status_md = gr.Markdown("待命")
            svg_out = gr.Textbox(label="SVG 代码", lines=6, max_lines=16)

    go_btn.click(
        generate_flow,
        [image_in, engine, res_radio, temp_sl, ngram_sl, maxtok_sl, sharpen_chk, kv_radio, spec_chk],
        [live_html, status_md, svg_out],
        concurrency_limit=1,
    )
    stop_btn.click(stop_flow, [engine], [status_md], queue=False)

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=int(os.environ.get("USVG_PORT", "7861")),
        inbrowser=True,
    )
