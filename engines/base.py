# -*- coding: utf-8 -*-
"""Unified engine interface: yields StreamEvent dicts until completion."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GenConfig:
    max_tokens: int = 16384
    temperature: float = 0.0
    top_p: float = 0.95
    ngram_repeat: int = 35          # no_repeat_ngram_size (pytorch) / DRY handles llama.cpp
    dry_multiplier: float = 0.8
    dry_base: float = 1.75
    dry_allowed_length: int = 24
    dry_penalty_last_n: int = 2048
    speculative: bool = False       # llama.cpp ngram-map-k4v switch
    seed: int | None = None


@dataclass
class StreamEvent:
    kind: str = "token"             # token | status | done | error
    text: str = ""
    meta: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"kind": self.kind, "text": self.text, "meta": self.meta}


class BaseSVGEngine:
    name = "base"

    def load(self) -> None:  # idempotent
        raise NotImplementedError

    def generate(self, image_path: str, cfg: GenConfig):
        """Generator yielding StreamEvent; final event kind == done carries svg text."""
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def unload(self) -> None:
        pass
