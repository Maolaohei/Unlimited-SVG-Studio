# -*- coding: utf-8 -*-
r"""Native PyTorch engine (CUDA / Intel Arc XPU / CPU).

Faithful port of the upstream reference pipeline: remote-code patching via
patch_remote (symlink-safe), SDPA attention, MoE single-token fast path,
SAM row-chunked rel-pos attention at 2048px, streaming decode with loop
breaker, INT8-KV options and vision CPU offload fallback."""
from __future__ import annotations

import gc
import os
import queue
import re
import threading
import time
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory

from .base import BaseSVGEngine, GenConfig, StreamEvent

try:
    from .. import config
    from .. import device_utils
    from .. import preprocess as pp
    from .. import svg_live
    from .. import patch_remote
except Exception:
    config = None
    import device_utils  # type: ignore
    import preprocess as pp  # type: ignore
    import svg_live  # type: ignore
    import patch_remote  # type: ignore


def _cfg(name, default):
    if config is not None and hasattr(config, name):
        return getattr(config, name)
    return os.environ.get(name, default)


KV_AUTO = "auto"
KV_ALWAYS = "int8"
KV_OFF = "off"


class PyTorchEngine(BaseSVGEngine):
    name = "pytorch"

    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.original_generate = None
        self.device = "cpu"
        self.runtime_info = []
        self.active_stop = None
        self.lock = threading.Lock()

    # ---------- model loading ----------
    def load(self) -> None:
        with self.lock:
            if self.model is not None:
                return
            import torch
            from transformers import AutoTokenizer
            from huggingface_hub import snapshot_download

            self.device = device_utils.best_device()
            self.runtime_info = []
            model_id = _cfg("HF_MODEL_ID", "baidu/Unlimited-SVG")
            model_path = snapshot_download(model_id)
            patched = patch_remote.patch_tree(model_path, device=self.device)
            sdpa_count = patch_remote.audit_visual_sdpa(Path(model_path))
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

            options = {"low_cpu_mem_usage": True}
            weights = list(Path(model_path).glob("model*.safetensors"))
            if len(weights) == 1:
                try:
                    from safetensors import safe_open
                    from safetensors.torch import load_file
                    with safe_open(weights[0], framework="pt", device="cpu") as shard:
                        if shard.metadata() is None:
                            options = {"low_cpu_mem_usage": False, "state_dict": load_file(weights[0])}
                except Exception:
                    pass

            perf_mode = os.environ.get("USVG_PERF_MODE", "fast").strip().lower()
            attn_used = "sdpa"
            try:
                model = self._load(model_path, "sdpa", options, torch)
            except Exception as exc:
                attn_used = "eager"
                self.runtime_info.append(f"Attention=eager(SDPA fallback: {type(exc).__name__})")
                model = self._load(model_path, "eager", options, torch)
            else:
                self.runtime_info.append("Attention=SDPA")

            if perf_mode == "fast":
                model = model.to(self.device)
                self.runtime_info.append("Quant=BF16(fast mode)")
            else:
                try:
                    from .pytorch_quant import quantize_decoder_only  # optional
                    q, t = quantize_decoder_only(model, torch)
                    self.runtime_info.append(f"Quant=INT8({q}/{t})" if q else "Quant=BF16")
                except Exception as exc:
                    self.runtime_info.append(f"Quant=BF16(INT8 skipped: {type(exc).__name__})")
                model = model.to(self.device)

            model.model._vision_device = self.device
            model.model._vision_dtype = torch.bfloat16
            self.model = model
            self.original_generate = model.generate
            self.runtime_info.append(f"Perf={perf_mode}")
            self.runtime_info.append(f"VisionSDPA={sdpa_count} ops")
            self.runtime_info.append(f"Patch={patched} files")

    def _load(self, model_path, attn, options, torch):
        from transformers import AutoModel
        return AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_safetensors=True,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn,
            **options,
        ).eval()

    def set_vision_offload(self, enabled: bool):
        import torch
        if self.model is None or not hasattr(self.model, "model"):
            return
        target = "cpu" if enabled else self.device
        dtype = torch.float32 if enabled else torch.bfloat16
        for name in ("sam_model", "vision_model", "projector"):
            sub = getattr(self.model.model, name, None)
            if sub is not None:
                sub.to(target, dtype=dtype)
        self.model.model._vision_device = target
        self.model.model._vision_dtype = dtype

    # ---------- generation ----------
    def generate(self, image_path: str, cfg: GenConfig, size: int = 2048,
                 trim: bool = True, remove_gray: bool = True, slim: bool = True,
                 sharpen: bool = False, kv_mode: str = KV_AUTO, smart: bool = True):
        import torch
        from PIL import Image, ImageOps
        from transformers import TextIteratorStreamer, StoppingCriteria, StoppingCriteriaList

        from ..kv_int8 import Int8KVCache  # optional module

        if not image_path:
            raise ValueError("image_path required")
        if not self.lock.acquire(blocking=False):
            yield StreamEvent("error", "busy: another generation is running", {})
            return
        stop_event = threading.Event()
        self.active_stop = stop_event
        vision_offload = False
        try:
            yield StreamEvent("status", "loading model", {})
            self.load()
            model, tokenizer = self.model, self.tokenizer

            with Image.open(image_path) as im:
                processed = pp.flatten_alpha(ImageOps.exif_transpose(im))
                if sharpen:
                    processed = pp.sharpen_mild(processed)
                if trim:
                    processed, _box = pp.trim_whitespace(processed, return_box=True)
            img_size = size
            vision_mode = "XPU-RowChunked" if self.device == "xpu" else "SDPA"

            temp = cfg.temperature
            if smart and temp < 0:
                temp = 0.6 if pp.looks_like_complex(processed) else 0.0

            canvas, pad_info = pp.pad_with_box(processed, img_size, return_box=True)
            image_data_uri = pp.image_to_data_uri(processed)

            if kv_mode == KV_AUTO:
                use_kv = int(cfg.max_tokens) > 12288
            else:
                use_kv = kv_mode == KV_ALWAYS
            if os.environ.get("USVG_PERF_MODE", "fast") == "fast" and kv_mode != KV_ALWAYS:
                use_kv = False
            kv_label = "INT8" if use_kv else "BF16(DynamicCache)"

            if self.device == "xpu":
                try:
                    torch.xpu.reset_peak_memory_stats()
                except Exception:
                    pass

            run_info = list(self.runtime_info)
            streamer = TextIteratorStreamer(tokenizer, skip_prompt=True,
                                            skip_special_tokens=False, timeout=0.2)
            result = {}

            def patched_generate(*args, **kwargs):
                nonlocal kv_label
                kwargs.pop("temperature", None)
                kwargs.update(
                    max_new_tokens=int(cfg.max_tokens),
                    no_repeat_ngram_size=int(cfg.ngram_repeat),
                    repetition_penalty=1.0,
                )
                if temp <= 0.0:
                    kwargs["do_sample"] = False
                else:
                    kwargs["do_sample"] = True
                    kwargs["temperature"] = temp
                kwargs["streamer"] = streamer
                kwargs["stopping_criteria"] = StoppingCriteriaList(
                    [_make_cancel_criteria(stop_event)])
                cache_obj = None
                if use_kv:
                    try:
                        cache_obj = Int8KVCache(model.config.num_hidden_layers, self.device)
                        kwargs["past_key_values"] = cache_obj
                    except Exception as exc:
                        run_info.append(f"KV=BF16(init failed: {type(exc).__name__})")
                        cache_obj = None
                try:
                    out = self.original_generate(*args, **kwargs)
                    if cache_obj is not None:
                        run_info.append("KV=INT8(optimum-quanto)")
                    return out
                except Exception as exc:
                    if cache_obj is not None:
                        kwargs.pop("past_key_values", None)
                        kv_label = "BF16(DynamicCache)"
                        run_info.append(f"KV=BF16(fallback: {type(exc).__name__})")
                        return self.original_generate(*args, **kwargs)
                    raise

            model.generate = patched_generate
            t0 = time.time()
            t_first = None
            loop_tripped = False

            with TemporaryDirectory(dir=str(_cfg("TMP_DIR", "tmp"))) as directory:
                prepared = Path(directory) / "input.png"
                canvas.save(prepared)

                def run_infer():
                    return model.infer(
                        tokenizer, prompt="<image> SVG:", image_file=str(prepared),
                        output_path=directory, base_size=img_size, image_size=img_size,
                        crop_mode=False, eval_mode=True,
                    )

                def worker():
                    nonlocal vision_offload, vision_mode
                    try:
                        result["raw"] = run_infer()
                    except Exception:
                        err = traceback.format_exc()
                        oom = ("OUT_OF_RESOURCES" in err or "out of memory" in err.lower()
                               or "DEVICE_LOST" in err)
                        if oom and vision_mode == "XPU-RowChunked" and not vision_offload and self.device == "xpu":
                            run_info.append("2048 XPU OOM -> vision CPU offload retry")
                            try:
                                torch.xpu.empty_cache()
                            except Exception:
                                pass
                            vision_offload = True
                            vision_mode = "CPU-Offload"
                            self.set_vision_offload(True)
                            try:
                                result["raw"] = run_infer()
                            except Exception:
                                result["error"] = traceback.format_exc()
                        else:
                            result["error"] = err
                    finally:
                        result["done"] = True
                        try:
                            streamer.on_finalized_text("", stream_end=True)
                        except Exception:
                            pass

                threading.Thread(target=worker, daemon=True).start()
                raw_text = ""
                last_emit = 0.0
                while True:
                    chunk = None
                    try:
                        chunk = streamer.text_queue.get(timeout=0.15)
                    except queue.Empty:
                        pass
                    if chunk:
                        if t_first is None:
                            t_first = time.time()
                            yield StreamEvent("status", "first token", {"vision_s": t_first - t0})
                        raw_text += chunk
                        yield StreamEvent("token", chunk, {})
                    if svg_live.detect_repeated_loop(raw_text) and not loop_tripped:
                        loop_tripped = True
                        stop_event.set()
                        run_info.append("loop breaker tripped; tail trimmed")
                    now = time.time()
                    if now - last_emit >= 0.8 or result.get("done"):
                        n_tok = len(raw_text) // 3
                        yield StreamEvent("status", svg_live.extract_stream_stage(raw_text),
                                          {"chars": len(raw_text), "approx_tokens": n_tok,
                                           "elapsed": now - t0})
                        last_emit = now
                    if result.get("done") and streamer.text_queue.empty():
                        break

            if result.get("error"):
                yield StreamEvent("error", result["error"].splitlines()[-1][:300], {})
                return
            raw = result.get("raw") or raw_text
            if loop_tripped:
                raw = svg_live.trim_loop_tail(raw)
            m = re.search(r"<svg\b.*?</svg>", raw or "", re.DOTALL | re.IGNORECASE)
            svg_code = m.group() if m else None
            if not svg_code:
                svg_code, _ = svg_live.build_live_preview_svg(raw or raw_text)
            if not svg_code:
                yield StreamEvent("error", "no parsable SVG produced", {"raw": raw[:2000]})
                return
            final_svg, b_bytes, a_bytes, removed, out_w, out_h = svg_live.postprocess_svg(
                svg_code, tuple(pad_info), img_size, remove_gray=remove_gray, slim=slim)
            drawable = svg_live.count_visible_elements(final_svg)
            yield StreamEvent("done", final_svg, {
                "engine": self.name, "paths": drawable,
                "bytes": (b_bytes, a_bytes), "removed_gray": removed,
                "size": (out_w, out_h), "img_size": img_size,
                "vision_mode": vision_mode, "kv": kv_label,
                "run_info": run_info, "loop_tripped": loop_tripped,
                "total": time.time() - t0, "data_uri": image_data_uri,
                "raw": raw,
            })
        finally:
            if vision_offload:
                try:
                    self.set_vision_offload(False)
                except Exception:
                    pass
            if self.model is not None and self.original_generate is not None:
                try:
                    self.model.generate = self.original_generate
                except Exception:
                    pass
            self.active_stop = None
            self.lock.release()
            gc.collect()

    def stop(self):
        ev = self.active_stop
        if ev is not None:
            ev.set()

    def unload(self):
        self.model = None
        self.tokenizer = None
        gc.collect()


def _make_cancel_criteria(ev):
    try:
        from transformers import StoppingCriteria
    except Exception:
        class _Fallback:
            def __init__(self, ev):
                self.ev = ev
            def __call__(self, input_ids, scores, **kw):
                return self.ev.is_set()
        return _Fallback(ev)

    class _CancelCriteria(StoppingCriteria):
        def __init__(self, ev):
            self.ev = ev

        def __call__(self, input_ids, scores, **kw) -> bool:
            return self.ev.is_set()
    return _CancelCriteria(ev)
