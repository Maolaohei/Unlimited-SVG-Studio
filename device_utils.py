# -*- coding: utf-8 -*-
"""CUDA / Intel Arc XPU / CPU abstraction without hard backend coupling."""
from __future__ import annotations

import os


def best_device() -> str:
    try:
        import torch
    except Exception:
        return "cpu"
    if os.environ.get("USVG_FORCE_CPU") == "1":
        return "cpu"
    try:
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return "xpu"
    except Exception:
        pass
    try:
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def device_total_mem(device: str) -> int:
    try:
        import torch
        if device == "xpu":
            return int(torch.xpu.get_device_properties(0).total_memory)
        if device == "cuda":
            return int(torch.cuda.get_device_properties(0).total_memory)
    except Exception:
        pass
    return 0


def device_summary() -> str:
    d = best_device()
    m = device_total_mem(d)
    return f"{d} ({m / 1024 ** 3:.1f} GiB)" if m else d
