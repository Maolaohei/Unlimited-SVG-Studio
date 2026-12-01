"""Unified CUDA / Intel XPU / CPU device abstraction.

All backend-specific torch calls in the application go through this module.
"""
from __future__ import annotations

from typing import Any

import torch


_VALID_PREFERENCES = {"auto", "cuda", "xpu", "cpu"}


def normalize_preference(pref: str | None) -> str:
    value = (pref or "auto").strip().lower()
    if value not in _VALID_PREFERENCES:
        raise ValueError(f"Unsupported device preference: {pref!r}; expected one of {sorted(_VALID_PREFERENCES)}")
    return value


def available_devices() -> list[str]:
    devices: list[str] = []
    if torch.cuda.is_available():
        devices.append("cuda")
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        devices.append("xpu")
    devices.append("cpu")
    return devices


def select_device(pref: str = "auto") -> str:
    """Return 'cuda', 'xpu', or 'cpu' using auto priority cuda -> xpu -> cpu."""
    preference = normalize_preference(pref)
    if preference == "auto":
        if torch.cuda.is_available():
            return "cuda"
        xpu = getattr(torch, "xpu", None)
        if xpu is not None and xpu.is_available():
            return "xpu"
        return "cpu"
    if preference == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("USVG_DEVICE=cuda requested, but CUDA is not available.")
    if preference == "xpu":
        xpu = getattr(torch, "xpu", None)
        if xpu is None or not xpu.is_available():
            raise RuntimeError("USVG_DEVICE=xpu requested, but Intel XPU is not available.")
    return preference


def _backend(device: str | torch.device | None) -> str:
    device = select_device(device) if isinstance(device, str) and device in _VALID_PREFERENCES else str(device or "cpu")
    return device.split(":", 1)[0].lower()


def get_device_name(device: str | torch.device | None = None) -> str:
    kind = _backend(device)
    if kind == "cuda":
        return torch.cuda.get_device_name(0)
    if kind == "xpu":
        return torch.xpu.get_device_name(0)
    return "CPU"


def get_total_vram_gb(device: str | torch.device | None = None) -> float:
    kind = _backend(device)
    try:
        if kind == "cuda":
            return torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if kind == "xpu":
            return torch.xpu.get_device_properties(0).total_memory / (1024 ** 3)
    except Exception:
        pass
    return 0.0


def _allocated_gb(kind: str) -> float:
    try:
        if kind == "cuda":
            return torch.cuda.memory_allocated() / (1024 ** 3)
        if kind == "xpu":
            return torch.xpu.memory_allocated() / (1024 ** 3)
    except Exception:
        pass
    return 0.0


def _reserved_gb(kind: str) -> float:
    try:
        if kind == "cuda":
            return torch.cuda.memory_reserved() / (1024 ** 3)
        if kind == "xpu":
            return torch.xpu.memory_reserved() / (1024 ** 3)
    except Exception:
        pass
    return 0.0


def get_peak_vram_gb(device: str | torch.device | None = None) -> float:
    kind = _backend(device)
    try:
        if kind == "cuda":
            return torch.cuda.max_memory_allocated() / (1024 ** 3)
        if kind == "xpu":
            return torch.xpu.max_memory_allocated() / (1024 ** 3)
    except Exception:
        pass
    return 0.0


def get_vram_status(device: str | torch.device | None = None) -> str:
    kind = _backend(device)
    if kind == "cpu":
        return "CPU 模式"
    label = "CUDA" if kind == "cuda" else "XPU"
    return (
        f"{label} 当前 {_allocated_gb(kind):.2f} GB / "
        f"预留 {_reserved_gb(kind):.2f} GB / 峰值 {get_peak_vram_gb(kind):.2f} GB"
    )


def reset_peak_memory(device: str | torch.device | None = None) -> None:
    kind = _backend(device)
    try:
        if kind == "cuda":
            torch.cuda.reset_peak_memory_stats()
        elif kind == "xpu":
            torch.xpu.reset_peak_memory_stats()
    except Exception:
        pass


def empty_cache(device: str | torch.device | None = None) -> None:
    kind = _backend(device)
    try:
        if kind == "cuda":
            torch.cuda.empty_cache()
        elif kind == "xpu":
            torch.xpu.empty_cache()
    except Exception:
        pass


def synchronize(device: str | torch.device | None = None) -> None:
    kind = _backend(device)
    try:
        if kind == "cuda":
            torch.cuda.synchronize()
        elif kind == "xpu":
            torch.xpu.synchronize()
    except Exception:
        pass


def bf16_supported(device: str | torch.device | None = None) -> bool:
    kind = _backend(device)
    if kind == "cuda":
        try:
            return bool(torch.cuda.is_bf16_supported())
        except Exception:
            return False
    if kind == "xpu":
        return True
    return True


def get_compute_dtype(device: str | torch.device | None = None) -> torch.dtype:
    if bf16_supported(device):
        return torch.bfloat16
    return torch.float16


def device_summary(pref: str = "auto") -> dict[str, Any]:
    selected = select_device(pref)
    return {
        "device": selected,
        "name": get_device_name(selected),
        "total_vram_gb": round(get_total_vram_gb(selected), 2),
        "compute_dtype": str(get_compute_dtype(selected)).replace("torch.", ""),
        "available": available_devices(),
    }


__all__ = [
    "normalize_preference", "available_devices", "select_device", "get_device_name",
    "get_total_vram_gb", "get_peak_vram_gb", "get_vram_status", "reset_peak_memory",
    "empty_cache", "synchronize", "bf16_supported", "get_compute_dtype", "device_summary",
]
