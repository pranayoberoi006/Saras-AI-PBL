"""Turn an image into a short text caption that can be embedded and searched.

HeuristicCaptioner  - default, zero downloads. Reads colour layout (sky/ground
                      split, warm vs cool tones, skyline roughness, brightness).
                      Coarse but fast and fully offline.
BlipCaptioner       - optional neural captions (AIE_CAPTIONER=blip) using
                      Salesforce/blip-image-captioning-base from Hugging Face.

Users can always add their own caption, which is embedded together with the
automatic one, so search quality is never capped by the captioner.
"""
import logging

import numpy as np
from PIL import Image

log = logging.getLogger("aie.caption")

WARM = {"red", "orange", "yellow", "pink"}
COOL = {"blue", "cyan", "purple"}


def _hue_names(hsv):
    """Classify each pixel of an HSV array (0-255 each) into a colour word."""
    h = hsv[..., 0].astype(float) * 360 / 255
    s = hsv[..., 1] / 255.0
    v = hsv[..., 2] / 255.0
    names = np.full(h.shape, "gray", dtype=object)
    chroma = (s >= 0.22) & (v >= 0.2)
    bins = [("red", 0, 15), ("orange", 15, 45), ("yellow", 45, 70), ("green", 70, 165),
            ("cyan", 165, 200), ("blue", 200, 262), ("purple", 262, 300),
            ("pink", 300, 346), ("red", 346, 361)]
    for name, lo, hi in bins:
        names[chroma & (h >= lo) & (h < hi)] = name
    names[~chroma & (v < 0.22)] = "black"
    names[~chroma & (v >= 0.22) & (s < 0.22) & (v > 0.82)] = "white"
    return names


def _frac(names, color_set):
    return float(np.isin(names, list(color_set)).mean())


class HeuristicCaptioner:
    name = "heuristic"

    def caption(self, img: Image.Image) -> str:
        small = img.convert("RGB")
        small.thumbnail((96, 96))
        rgb = np.asarray(small, dtype=float) / 255.0
        hsv = np.asarray(small.convert("HSV"))
        names = _hue_names(hsv)
        h, w = names.shape
        third = max(1, h // 3)
        top, bottom = names[:third], names[-third:]
        sat = hsv[..., 1].mean() / 255.0
        val = hsv[..., 2].mean() / 255.0

        counts = {}
        for n in names.ravel():
            counts[n] = counts.get(n, 0) + 1
        total = names.size
        main = [n for n, c in sorted(counts.items(), key=lambda x: -x[1]) if c / total > 0.14][:3]

        tags = []
        ratio = img.width / img.height
        orient = "landscape" if ratio > 1.15 else "portrait" if ratio < 0.87 else "square"

        # ---- scene cues -------------------------------------------------
        warm_top = _frac(top, WARM)
        blue_top = _frac(top, {"blue", "cyan"})
        green_bottom = _frac(bottom, {"green"})
        blue_bottom = _frac(bottom, {"blue", "cyan"})
        sand_bottom = _frac(bottom, {"yellow", "orange"}) if blue_top > 0.3 else 0
        white_all = _frac(names, {"white"})
        dark_bottom = _frac(bottom, {"black"})

        rough = self._skyline_roughness(rgb)

        if warm_top > 0.4 and sat > 0.3:
            tags += ["sunset", "warm orange sky", "golden evening light"]
            if dark_bottom > 0.3:
                tags.append("dark silhouetted horizon at dusk")
        if blue_top > 0.4:
            tags.append("blue sky")
        if val < 0.28:
            tags += ["night", "dark scene"]
            if _frac(names, {"white", "yellow"}) > 0.002:
                tags.append("stars in the night sky")
        if green_bottom > 0.3:
            tags += ["green landscape", "trees", "forest", "nature"]
        if blue_bottom > 0.35 and blue_top > 0.15:
            tags += ["ocean", "sea", "water"]
            if sand_bottom > 0.05 or _frac(names, {"yellow"}) > 0.05:
                tags.append("beach")
        if rough is not None and rough > 1.1 and green_bottom < 0.5 and warm_top < 0.4:
            tags += ["mountains", "mountain peaks", "rocky ridge"]
            if white_all > 0.05:
                tags.append("snow capped")
        if white_all > 0.4:
            tags += ["snow", "white winter scene"]
        if sand_bottom > 0.25 and blue_bottom < 0.2:
            tags += ["desert", "sand dunes"]
        if sat < 0.08:
            tags += ["black and white", "grayscale", "monochrome"]

        tone = "bright" if val > 0.65 else "dim" if val < 0.35 else "balanced"
        vivid = "vivid colours" if sat > 0.5 else "muted colours" if sat < 0.25 else "natural colours"
        colors = " and ".join(main) if main else "neutral"
        scene = ", ".join(dict.fromkeys(tags)) or "general scene"
        return f"A {orient} image, mostly {colors}, {tone} with {vivid}. Looks like: {scene}."

    @staticmethod
    def _skyline_roughness(rgb):
        """Average per-column jump of the sky/ground boundary (pixels). High = jagged."""
        h, w, _ = rgb.shape
        ref = np.median(rgb[:3], axis=0)                   # sky colour per column
        diff = np.abs(rgb - ref[None, :, :]).sum(axis=2)    # distance from sky colour
        hit = diff > 0.55
        has = hit[3:].any(axis=0)
        if has.mean() < 0.7:
            return None
        edge = np.where(has, hit[3:].argmax(axis=0), np.nan)
        edge = edge[~np.isnan(edge)]
        if len(edge) < 10 or edge.mean() > h * 0.8:
            return None
        return float(np.abs(np.diff(edge)).mean())


class BlipCaptioner:
    name = "blip"

    def __init__(self):
        try:
            from transformers import BlipForConditionalGeneration, BlipProcessor
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("AIE_CAPTIONER=blip needs: pip install transformers torch") from exc
        model_id = "Salesforce/blip-image-captioning-base"
        self._proc = BlipProcessor.from_pretrained(model_id)
        self._model = BlipForConditionalGeneration.from_pretrained(model_id)
        self._fallback = HeuristicCaptioner()

    def caption(self, img):  # pragma: no cover - needs model download
        inputs = self._proc(img.convert("RGB"), return_tensors="pt")
        out = self._model.generate(**inputs, max_new_tokens=40)
        text = self._proc.decode(out[0], skip_special_tokens=True)
        return f"{text}. {self._fallback.caption(img)}"


def make_captioner(name):
    if name == "blip":
        try:
            return BlipCaptioner()
        except Exception as exc:  # pragma: no cover
            log.warning("BLIP unavailable (%s); using heuristic captioner.", exc)
    return HeuristicCaptioner()
