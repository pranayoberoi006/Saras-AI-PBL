"""Image editing operations + a plain-English command parser.

Every operation is a pure function  (PIL image, params) -> PIL image.
`apply_operations` validates parameters and chains them; the service layer
stores the result as a new version.
"""
import re

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from .errors import ValidationError


def _num(params, key, default, lo, hi):
    raw = params.get(key, default)
    try:
        val = float(raw)
    except (TypeError, ValueError):
        raise ValidationError(f"Parameter '{key}' must be a number.", details={"got": raw})
    if not lo <= val <= hi:
        raise ValidationError(f"Parameter '{key}' must be between {lo} and {hi}.", details={"got": val})
    return val


def _enhance(cls, key="factor", lo=0.0, hi=3.0):
    return lambda img, p: cls(img).enhance(_num(p, key, 1.0, lo, hi))


def _sepia(img, p):
    g = ImageOps.grayscale(img)
    return ImageOps.colorize(g, black="#1b0f05", white="#fbe9c8", mid="#9a6b3b").convert("RGB")


def _tint(img, amount, warm=True):
    arr = np.asarray(img, dtype=np.float32)
    shift = amount * 40
    arr[..., 0] += shift if warm else -shift
    arr[..., 2] += -shift if warm else shift
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _vignette(img, p):
    strength = _num(p, "strength", 0.5, 0.0, 1.0)
    w, h = img.size
    y, x = np.ogrid[:h, :w]
    d = np.sqrt(((x - w / 2) / (w / 2)) ** 2 + ((y - h / 2) / (h / 2)) ** 2) / np.sqrt(2)
    mask = 1 - strength * np.clip(d, 0, 1) ** 2
    arr = np.asarray(img, dtype=np.float32) * mask[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _rotate(img, p):
    return img.rotate(-_num(p, "degrees", 90, -360, 360), expand=True, resample=Image.BICUBIC,
                      fillcolor=(255, 255, 255))


def _crop(img, p):
    l, t = _num(p, "left", 0, 0, 1), _num(p, "top", 0, 0, 1)
    r, b = _num(p, "right", 1, 0, 1), _num(p, "bottom", 1, 0, 1)
    if r - l < 0.02 or b - t < 0.02:
        raise ValidationError("Crop area is too small.")
    w, h = img.size
    return img.crop((round(l * w), round(t * h), round(r * w), round(b * h)))


def _crop_ratio(img, p):
    m = re.fullmatch(r"(\d+):(\d+)", str(p.get("ratio", "1:1")))
    if not m or int(m[1]) == 0 or int(m[2]) == 0:
        raise ValidationError("ratio must look like '16:9'.")
    target = int(m[1]) / int(m[2])
    w, h = img.size
    if w / h > target:
        nw = round(h * target)
        box = ((w - nw) // 2, 0, (w - nw) // 2 + nw, h)
    else:
        nh = round(w / target)
        box = (0, (h - nh) // 2, w, (h - nh) // 2 + nh)
    return img.crop(box)


def _resize(img, p):
    scale = _num(p, "scale", 1.0, 0.05, 4.0)
    size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    if max(size) > 8192:
        raise ValidationError("Resulting image would be larger than 8192px.")
    return img.resize(size, Image.LANCZOS)


OPERATIONS = {
    "brightness": _enhance(ImageEnhance.Brightness),
    "contrast": _enhance(ImageEnhance.Contrast),
    "saturation": _enhance(ImageEnhance.Color),
    "sharpness": _enhance(ImageEnhance.Sharpness, hi=4.0),
    "grayscale": lambda img, p: ImageOps.grayscale(img).convert("RGB"),
    "sepia": _sepia,
    "invert": lambda img, p: ImageOps.invert(img),
    "auto_contrast": lambda img, p: ImageOps.autocontrast(img, cutoff=1),
    "blur": lambda img, p: img.filter(ImageFilter.GaussianBlur(_num(p, "radius", 2, 0, 25))),
    "sharpen": lambda img, p: img.filter(ImageFilter.UnsharpMask(radius=2, percent=int(_num(p, "percent", 150, 0, 500)))),
    "warm": lambda img, p: _tint(img, _num(p, "amount", 0.5, 0, 1), True),
    "cool": lambda img, p: _tint(img, _num(p, "amount", 0.5, 0, 1), False),
    "vignette": _vignette,
    "rotate": _rotate,
    "flip_h": lambda img, p: ImageOps.mirror(img),
    "flip_v": lambda img, p: ImageOps.flip(img),
    "crop": _crop,
    "crop_ratio": _crop_ratio,
    "resize": _resize,
}


def apply_operations(img, operations):
    if not isinstance(operations, list) or not operations:
        raise ValidationError("'operations' must be a non-empty list of {op, params}.")
    if len(operations) > 20:
        raise ValidationError("At most 20 operations per request.")
    out = img.convert("RGB")
    for i, step in enumerate(operations):
        if not isinstance(step, dict) or "op" not in step:
            raise ValidationError(f"Operation #{i + 1} must be an object with an 'op' key.")
        fn = OPERATIONS.get(step["op"])
        if fn is None:
            raise ValidationError(f"Unknown operation '{step['op']}'.", details={"available": sorted(OPERATIONS)})
        params = step.get("params") or {}
        if not isinstance(params, dict):
            raise ValidationError(f"'params' of operation #{i + 1} must be an object.")
        out = fn(out, params).convert("RGB")
    return out


def describe(operations):
    parts = []
    for s in operations:
        p = s.get("params") or {}
        parts.append(s["op"] + (" " + ",".join(f"{k}={v}" for k, v in p.items()) if p else ""))
    return "; ".join(parts)


# ---------------------------------------------------------------------------
# Natural-language edit commands  ("make it warmer and a bit sharper")
# ---------------------------------------------------------------------------
_RULES = [
    (r"\b(much|a lot|way) (brighter|lighter)\b", [{"op": "brightness", "params": {"factor": 1.5}}]),
    (r"\b(brighter|brighten|lighten|lighter)\b", [{"op": "brightness", "params": {"factor": 1.25}}]),
    (r"\b(much|a lot|way) (darker)\b", [{"op": "brightness", "params": {"factor": 0.6}}]),
    (r"\b(darker|darken|dim)\b", [{"op": "brightness", "params": {"factor": 0.8}}]),
    (r"\b(more contrast|higher contrast|punchy|punchier)\b", [{"op": "contrast", "params": {"factor": 1.3}}]),
    (r"\b(less contrast|lower contrast|flatter|flat)\b", [{"op": "contrast", "params": {"factor": 0.75}}]),
    (r"\b(black and white|black & white|b&w|grayscale|greyscale|monochrome)\b", [{"op": "grayscale"}]),
    (r"\b(sepia|vintage|retro|old photo)\b", [{"op": "sepia"}, {"op": "vignette", "params": {"strength": 0.4}}]),
    (r"\b(warmer|warm|golden)\b", [{"op": "warm", "params": {"amount": 0.6}}]),
    (r"\b(cooler|cool|cold|icy)\b", [{"op": "cool", "params": {"amount": 0.6}}]),
    (r"\b(vivid|saturate|saturated|colou?rful|pop)\b", [{"op": "saturation", "params": {"factor": 1.4}}]),
    (r"\b(desaturate|muted|faded|dull)\b", [{"op": "saturation", "params": {"factor": 0.6}}]),
    (r"\b(blur|blurry|soften|soft focus)\b", [{"op": "blur", "params": {"radius": 3}}]),
    (r"\b(sharpen|sharper|crisp|crisper)\b", [{"op": "sharpen", "params": {"percent": 180}}]),
    (r"\b(vignette|dramatic|moody)\b", [{"op": "vignette", "params": {"strength": 0.6}}, {"op": "contrast", "params": {"factor": 1.15}}]),
    (r"\b(invert|negative)\b", [{"op": "invert"}]),
    (r"\b(flip|mirror)\b.*\b(vertical|upside)\b|\bupside down\b", [{"op": "flip_v"}]),
    (r"\b(flip|mirror)\b", [{"op": "flip_h"}]),
    (r"\brotate\b.*\b(left|counter)", [{"op": "rotate", "params": {"degrees": -90}}]),
    (r"\brotate\b.*\b(180|half)", [{"op": "rotate", "params": {"degrees": 180}}]),
    (r"\brotate\b", [{"op": "rotate", "params": {"degrees": 90}}]),
    (r"\b(square crop|crop.*square|square)\b", [{"op": "crop_ratio", "params": {"ratio": "1:1"}}]),
    (r"\b(16:9|widescreen|cinematic)\b", [{"op": "crop_ratio", "params": {"ratio": "16:9"}}]),
    (r"\b(auto|enhance|fix|improve|clean up)\b", [{"op": "auto_contrast"}, {"op": "saturation", "params": {"factor": 1.1}}, {"op": "sharpen", "params": {"percent": 120}}]),
]


def parse_instruction(text):
    text = (text or "").lower().strip()
    if not text:
        raise ValidationError("Type an instruction such as 'make it warmer and sharper'.")
    if len(text) > 300:
        raise ValidationError("Instruction is too long (max 300 characters).")
    ops, used = [], []
    remaining = text
    for pattern, steps in _RULES:
        m = re.search(pattern, remaining)
        if m:
            ops.extend(dict(s) for s in steps)
            used.append(m.group(0))
            remaining = remaining[:m.start()] + " " + remaining[m.end():]  # a phrase matches once
    if not ops:
        raise ValidationError(
            "I couldn't turn that into edits.",
            details={"try": ["make it brighter", "black and white", "warmer and sharper",
                             "vintage look", "dramatic", "rotate left", "square crop"]})
    return ops, used
