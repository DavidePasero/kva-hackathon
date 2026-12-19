"""Barcode label images: Code128 with a numeric SKU (compact Code128-C), rendered with python-barcode.

Pixel scale is fixed (3 px per barcode module) so every label texture has the same resolution.
"""
import barcode
import numpy as np
from barcode.writer import ImageWriter
from PIL import Image, ImageDraw, ImageFont

SYMBOLOGY = "code128"
SKU_DIGITS = 8
LABEL_PX = (384, 192)            # texture width, height; physical label keeps this 2:1 aspect
_BARCODE_OPTS = dict(module_width=0.3, module_height=9.0, quiet_zone=2.5, dpi=254,   # 3 px/module
                     write_text=False, background="white", foreground="black")


def make_sku(rng: np.random.Generator) -> str:
    while True:
        sku = "".join(str(d) for d in rng.integers(0, 10, SKU_DIGITS))
        if not sku.startswith("99"):      # see render_label: python-barcode bug
            return sku


def render_label(sku: str) -> np.ndarray:
    """Label image (H x W x 3 uint8, row 0 = top): border, barcode, human-readable SKU."""
    if sku.startswith("99"):
        # python-barcode 0.16.1 Code128 drops a leading "99" pair (encodes 99885933 as 885933).
        raise ValueError(f"SKU {sku!r} starts with 99, which python-barcode mis-encodes")
    w, h = LABEL_PX
    bars = barcode.get(SYMBOLOGY, sku, writer=ImageWriter()).render(_BARCODE_OPTS).convert("RGB")
    canvas = Image.new("RGB", (w, h), "white")
    canvas.paste(bars, ((w - bars.width) // 2, 14))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=26)
    text = f"SKU {sku}"
    tw = draw.textlength(text, font=font)
    draw.text(((w - tw) / 2, 14 + bars.height + 8), text, fill="black", font=font)
    draw.rectangle([0, 0, w - 1, h - 1], outline=(60, 60, 60), width=3)
    return np.asarray(canvas, dtype=np.uint8)
