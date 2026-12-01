# -*- coding: utf-8 -*-
"""INT8 KV cache (optimum-quanto qint8 per-token quantization)."""
from __future__ import annotations

import torch
from transformers import Cache


class Int8KVCache(Cache):
    def __init__(self, num_layers: int, device: str):
        super().__init__()
        self.num_layers = num_layers
        self.device = device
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
            raise RuntimeError("optimum-quanto unavailable")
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

    def update(self, key_states, value_states, layer_idx: int, cache_kwargs=None):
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
        return sum(1 for x in self._qkeys if x is not None)
