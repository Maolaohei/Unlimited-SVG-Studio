# -*- coding: utf-8 -*-
"""llama.cpp engine: local llama-server hosting or external OpenAI-compatible API.

Streaming via SSE; DRY anti-loop by default; optional ngram-map-k4v speculative
decoding; client-side abort stops generation by disconnecting the slot."""
from __future__ import annotations

import base64
import json
import os
import shutil
import signal
import subprocess
import time
import urllib.request

from .base import BaseSVGEngine, GenConfig, StreamEvent

try:  # portable paths when run inside the studio repo
    from .. import config
except Exception:  # standalone use
    config = None


def _cfg(name, default):
    if config is not None and hasattr(config, name):
        return getattr(config, name)
    return os.environ.get(name, default)


class LlamaCppEngine(BaseSVGEngine):
    name = "llamacpp"

    def __init__(self):
        self.proc = None
        self.base = None
        self.mode = None  # "local" | "external"
        self._stop = False
        self._conn = None

    # ---------- server lifecycle ----------
    def load(self) -> None:
        self._stop = False
        ext = _cfg("OPENAI_BASE", "")
        if ext:
            self.base = ext.rstrip("/")
            self.mode = "external"
            self._wait_health()
            return
        model = _cfg("GGUF_MODEL", "")
        mmproj = _cfg("GGUF_MMPROJ", "")
        binp = _cfg("LLAMA_BIN", "")
        for label, p in (("model", model), ("mmproj", mmproj), ("llama-server binary", binp)):
            if not p or not os.path.exists(p):
                raise FileNotFoundError(f"llama.cpp {label} not found: {p}")
        host = _cfg("LLAMA_HOST", "127.0.0.1")
        port = int(_cfg("LLAMA_PORT", "8080"))
        self.base = f"http://{host}:{port}"
        self.mode = "local"
        exe = shutil.which(binp) or binp
        argv = [
            exe, "-m", model, "--mmproj", mmproj,
            "-ngl", "999", "-fa", "on", "-c", "32768", "-np", "1",
            "-b", "2048", "-ub", "512", "-t", "6",
            "--cache-type-k", "f16", "--cache-type-v", "f16",
            "--fit", "off", "--host", host, "--port", str(port),
        ]
        env = dict(os.environ)
        tmp = _cfg("TMP_DIR", "")
        if tmp:
            env.setdefault("TEMP", str(tmp))
            env.setdefault("TMP", str(tmp))
        self.proc = subprocess.Popen(
            argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            cwd=os.path.dirname(exe), env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._wait_health()

    def _wait_health(self, timeout: float = 180.0) -> None:
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self._stop:
                raise RuntimeError("stopped during server startup")
            try:
                with urllib.request.urlopen(self.base + "/health", timeout=3) as r:
                    if r.status == 200:
                        return
            except Exception:
                pass
            time.sleep(1.0)
        raise TimeoutError("llama-server did not become healthy in time")

    # ---------- generation ----------
    @staticmethod
    def _b64(path: str) -> str:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()

    def generate(self, image_path: str, cfg: GenConfig):
        if not self.base:
            self.load()
        img = self._b64(image_path)
        prompt = "SVG:"
        spec = bool(cfg.speculative)
        if self.mode == "external":
            req = {
                "model": _cfg("OPENAI_MODEL", "") or "x",
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + img}},
                    {"type": "text", "text": prompt},
                ]}],
                "max_tokens": cfg.max_tokens,
                "temperature": cfg.temperature,
                "top_p": cfg.top_p,
                "stream": True,
            }
            path = "/v1/chat/completions"
            if spec:
                req.update(self._spec_params())
        else:
            req = {
                "prompt": prompt,
                "image_data": [{"data": img, "id": 1}],
                "n_predict": cfg.max_tokens,
                "temperature": cfg.temperature,
                "top_p": cfg.top_p,
                "stream": True,
                "cache_prompt": True,
                "samplers": ["dry", "top_k", "top_p", "temp"],
                "dry_multiplier": cfg.dry_multiplier,
                "dry_base": cfg.dry_base,
                "dry_allowed_length": cfg.dry_allowed_length,
                "dry_penalty_last_n": cfg.dry_penalty_last_n,
            }
            if spec:
                req.update(self._spec_params())
            path = "/completion"
        yield from self._stream(req, path)

    def _spec_params(self) -> dict:
        return {
            "spec_type": "ngram-map-k4v",
            "spec_ngram_map_k4v_size_n": 8,
            "spec_ngram_map_k4v_size_m": 8,
            "spec_ngram_map_k4v_min_hits": 2,
            "spec_draft_n_max": 32,
        }

    def _stream(self, req: dict, path: str):
        t0 = time.time()
        first = None
        n = 0
        text = []
        body = json.dumps(req).encode()
        r = urllib.request.Request(self.base + path, data=body, headers={"Content-Type": "application/json"})
        try:
            self._conn = urllib.request.urlopen(r, timeout=7200)
            for line in self._conn:
                if self._stop:
                    break
                line = line.decode("utf-8", "replace").strip()
                if not line:
                    continue
                if line.startswith("data:"):
                    line = line[5:].strip()
                if line == "[DONE]":
                    break
                try:
                    j = json.loads(line)
                except Exception:
                    continue
                if path.startswith("/v1"):
                    d = j.get("choices", [{}])[0].get("delta", {})
                    piece = d.get("content") or ""
                    done = j.get("choices", [{}])[0].get("finish_reason")
                else:
                    piece = j.get("content", "")
                    done = "eos" if (j.get("stop") and j.get("stop_type") == "eos") else None
                if piece:
                    if first is None:
                        first = time.time() - t0
                        yield StreamEvent("status", "", {"event": "first_token", "at": first})
                    n += 1
                    text.append(piece)
                    yield StreamEvent("token", piece, {"n": n})
                if done:
                    break
        except Exception as e:
            if not self._stop:
                yield StreamEvent("error", repr(e), {})
        finally:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None
        svg = "".join(text)
        i = svg.find("<svg")
        if i > 0:
            svg = svg[i:]
        j = svg.find("</svg>")
        if j >= 0:
            svg = svg[: j + 6]
        yield StreamEvent("done", svg, {
            "engine": self.name, "tokens": n, "first_token": first,
            "total": time.time() - t0, "natural_close": j >= 0,
        })

    def stop(self) -> None:
        self._stop = True
        conn, self._conn = self._conn, None
        if conn is not None:
            try:
                conn.close()  # disconnect aborts the server-side slot
            except Exception:
                pass

    def unload(self) -> None:
        self.stop()
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.send_signal(signal.SIGTERM)
            except Exception:
                pass
            try:
                self.proc.wait(timeout=10)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        self.proc = None
        self.base = None
