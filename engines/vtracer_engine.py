# -*- coding: utf-8 -*-
"""VTracer pixel-fidelity engine: pure CPU, instant, no model required."""
from __future__ import annotations

import os

from PIL import Image

from .base import BaseSVGEngine, GenConfig, StreamEvent

PRESETS = {
    "photo": dict(mode="polygon", layering=1, filter_speckle=8, color_precision=6, path_precision=4, corner=60, length=8.0, splice=45),
    "art": dict(mode="spline", layering=1, filter_speckle=4, color_precision=6, path_precision=5, corner=45, length=4.0, splice=30),
    "flat": dict(mode="spline", layering=0, filter_speckle=16, color_precision=4, path_precision=3, corner=90, length=16.0, splice=90),
    "detail": dict(mode="spline", layering=1, filter_speckle=2, color_precision=8, path_precision=8, corner=30, length=2.0, splice=10),
}


class VTracerEngine(BaseSVGEngine):
    name = "vtracer"

    def load(self) -> None:
        import vtracer  # noqa: F401

    def generate(self, image_path: str, cfg: GenConfig):
        yield StreamEvent("status", "VTracer CPU 转换中…")
        import vtracer
        preset = dict(PRESETS.get(os.environ.get("USVG_VTRACER_PRESET", "art"), PRESETS["art"]))
        if cfg.temperature > 0:  # reuse temperature slot as fidelity knob 0..1 -> detail
            preset = dict(PRESETS["detail"])
        with Image.open(image_path) as im:
            w, h = im.size
        kwargs = dict(
            colormode="color",
            hierarchical=preset.get("layering", 1) and "stacked" or "cutout",
            mode=preset["mode"],
            filter_speckle=preset["filter_speckle"],
            color_precision=preset["color_precision"],
            layer_difference=16,
            corner_threshold=preset["corner"],
            length_threshold=preset["length"],
            max_iterations=10,
            splice_threshold=preset["splice"],
            path_precision=preset["path_precision"],
        )
        svg = vtracer.convert_image_to_svg_py(image_path, **kwargs)
        svg = self._ensure_viewbox(svg, w, h)
        yield StreamEvent("done", svg, {"engine": self.name, "paths": svg.count("<path")})

    @staticmethod
    def _ensure_viewbox(svg: str, w: int, h: int) -> str:
        if "viewBox=" in svg.split(">", 1)[0]:
            return svg
        head, rest = svg.split(">", 1)
        if "width=" not in head:
            head += f' width="{w}" height="{h}"'
        head += f' viewBox="0 0 {w} {h}"'
        return head + ">" + rest

    def stop(self) -> None:  # vtracer runs in one fast pass
        pass
