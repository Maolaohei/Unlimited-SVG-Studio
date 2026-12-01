# -*- coding: utf-8 -*-
"""Official-style preprocessing: alpha->white flatten, LANCZOS downscale, 127 gray pad."""
from __future__ import annotations

from PIL import Image

GRAY = (127, 127, 127)


def flatten_alpha(img: Image.Image) -> Image.Image:
    if img.mode == "RGB":
        return img
    img = img.convert("RGBA")
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    return Image.alpha_composite(bg, img).convert("RGB")


def lanczos_resize(img: Image.Image, long_side: int) -> Image.Image:
    scale = float(long_side) / max(img.size)
    if scale >= 1.0:
        return img
    w = max(1, round(img.width * scale))
    h = max(1, round(img.height * scale))
    return img.resize((w, h), Image.LANCZOS)


def pad_square(img: Image.Image, size: int, color=GRAY) -> Image.Image:
    canvas = Image.new("RGB", (size, size), color)
    canvas.paste(img, ((size - img.width) // 2, (size - img.height) // 2))
    return canvas


def sharpen_mild(img: Image.Image, enable: bool = False) -> Image.Image:
    if not enable:
        return img
    from PIL import ImageEnhance, ImageFilter
    img = img.filter(ImageFilter.UnsharpMask(radius=2, percent=35, threshold=3))
    return ImageEnhance.Contrast(img).enhance(1.08)


def trim_whitespace(img: Image.Image, tolerance: int = 8, return_box: bool = False):
    """Trim near-white margins. Returns (image) or (image, (x, y, w, h))."""
    gray = img.convert("L")
    w, h = gray.size
    px = gray.load()
    tol = 255 - tolerance
    left, right, top, bottom = w, -1, h, -1
    for y in range(h):
        for x in range(w):
            if px[x, y] < tol:
                if x < left:
                    left = x
                if x > right:
                    right = x
                if y < top:
                    top = y
                if y > bottom:
                    bottom = y
    if right < left or bottom < top:
        box = (0, 0, w, h)
    else:
        box = (left, top, max(1, right - left + 1), max(1, bottom - top + 1))
    cropped = img.crop((box[0], box[1], box[0] + box[2], box[1] + box[3]))
    return (cropped, box) if return_box else cropped


def pad_with_box(img: Image.Image, size: int, return_box: bool = False):
    """Gray-pad to size x size. Returns (canvas) or (canvas, (pad_x, pad_y, w, h))."""
    scale = min(size / img.width, size / img.height)
    w = max(1, round(img.width * scale))
    h = max(1, round(img.height * scale))
    resized = img.resize((w, h), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), GRAY)
    pad_x = (size - w) // 2
    pad_y = (size - h) // 2
    canvas.paste(resized, (pad_x, pad_y))
    return (canvas, (pad_x, pad_y, w, h)) if return_box else canvas


def image_to_data_uri(img: Image.Image) -> str:
    import io
    import base64
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def looks_like_complex(pil_img) -> bool:
    """Heuristic: high color variety / gradient density => illustration or photo."""
    try:
        small = pil_img.convert("RGB").resize((64, 64))
        px = list(small.getdata())
        uniq = len(set(px))
        edges = 0
        for y in range(64):
            for x in range(1, 64):
                a, b = px[y * 64 + x - 1], px[y * 64 + x]
                if sum(abs(a[i] - b[i]) for i in range(3)) > 90:
                    edges += 1
        return uniq > 2200 or edges > 1400
    except Exception:
        return False


def looks_like_complex_image(pil_img) -> bool:
    return looks_like_complex(pil_img)


def prepare(img: Image.Image, size: int = 2048, resample_lanczos: bool = True, sharpen: bool = False) -> Image.Image:
    img = flatten_alpha(img)
    if resample_lanczos:
        img = lanczos_resize(img, size)
    img = pad_square(img, size)
    return sharpen_mild(img, sharpen)
