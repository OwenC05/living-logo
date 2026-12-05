"""Build the RGBA training target from text or from an image file.

The target is premultiplied RGBA in [0, 1], shaped (4, size + 2*pad, size + 2*pad).
The padding gives the pattern room to grow and to be damaged at its edges.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\seguibl.ttf",  # Segoe UI Black
    r"C:\Windows\Fonts\arialbd.ttf",  # Arial Bold
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def parse_hex(color: str) -> tuple[int, int, int]:
    c = color.strip().lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    if len(c) != 6:
        raise ValueError(f"expected a colour like #2563eb, got {color!r}")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def find_font(font: str | None) -> str | None:
    if font:
        if not os.path.exists(font):
            raise FileNotFoundError(f"font not found: {font}")
        return font
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            return path
    return None


def _font(path: str | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if path:
        return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def render_text_large(
    text: str,
    size: int,
    color: str = "#2563eb",
    font: str | None = None,
    fill: float = 0.92,
    supersample: int = 8,
) -> Image.Image:
    """Draw `text` as large as fits in a square `supersample` times bigger than size; RGBA."""
    big = size * supersample
    path = find_font(font)
    limit = fill * big
    lo, hi = 4, big * 2
    while lo < hi:  # largest font size whose ink box fits
        mid = (lo + hi + 1) // 2
        left, top, right, bottom = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox(
            (0, 0), text, font=_font(path, mid)
        )
        if right - left <= limit and bottom - top <= limit:
            lo = mid
        else:
            hi = mid - 1
    f = _font(path, lo)
    img = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=f)
    x = (big - (right - left)) / 2 - left
    y = (big - (bottom - top)) / 2 - top
    draw.text((x, y), text, font=f, fill=(*parse_hex(color), 255))
    return img


def render_text(
    text: str,
    size: int,
    color: str = "#2563eb",
    font: str | None = None,
    fill: float = 0.92,
    supersample: int = 8,
) -> Image.Image:
    """Draw `text` as large as fits in a size x size square; returns a premultiplied RGBa image."""
    big = render_text_large(text, size, color, font, fill, supersample)
    return big.convert("RGBa").resize((size, size), Image.Resampling.BOX)


def load_image(path: str | Path, size: int) -> Image.Image:
    """Fit an image (ideally a PNG with transparency) into size x size; returns RGBa."""
    img = Image.open(path).convert("RGBA").convert("RGBa")
    scale = size / max(img.size)
    w = max(1, round(img.width * scale))
    h = max(1, round(img.height * scale))
    small = img.resize((w, h), Image.Resampling.BOX)
    canvas = Image.new("RGBa", (size, size), (0, 0, 0, 0))
    canvas.paste(small, ((size - w) // 2, (size - h) // 2))
    return canvas


def make_target(
    text: str | None = None,
    image: str | Path | None = None,
    size: int = 40,
    pad: int = 16,
    color: str = "#2563eb",
    font: str | None = None,
) -> np.ndarray:
    """Premultiplied RGBA target, (4, size + 2*pad, size + 2*pad), float32 in [0, 1]."""
    if text is not None and image is None:
        img = render_text(text, size, color, font)
    elif image is not None and text is None:
        img = load_image(image, size)
    else:
        raise ValueError("give exactly one of text or image")
    arr = np.asarray(img, dtype=np.float32) / 255.0  # (size, size, 4), premultiplied
    arr = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)))
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def main() -> None:
    p = argparse.ArgumentParser(
        description="Save text as a PNG target. Training with --image on that PNG gives exactly "
        "the target --text gives, so a machine without the font trains the same lettering."
    )
    p.add_argument("--text", required=True)
    p.add_argument("--out", required=True, help="PNG to write")
    p.add_argument("--color", default="#2563eb")
    p.add_argument("--font", help="path to a .ttf (default: the first of FONT_CANDIDATES found)")
    p.add_argument("--size", type=int, default=40, help="the --size you will train with")
    args = p.parse_args()
    img = render_text_large(args.text, args.size, args.color, args.font)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    img.save(args.out)
    font = find_font(args.font) or "Pillow's default font"
    print(f"wrote {args.out} ({img.width} px square, {font})")


if __name__ == "__main__":
    main()
