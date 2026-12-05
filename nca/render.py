"""Turn NCA states into images: previews, contact sheets and the fallback PNG."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageDraw


def _rgba(state: torch.Tensor | np.ndarray) -> np.ndarray:
    """Premultiplied RGBA (4, H, W) from one state (C, H, W), clipped to a valid range."""
    s = state.detach().cpu().numpy() if isinstance(state, torch.Tensor) else np.asarray(state)
    a = np.clip(s[3], 0.0, 1.0)
    rgb = np.minimum(np.clip(s[:3], 0.0, 1.0), a)
    return np.concatenate([rgb, a[None]], axis=0)


def to_image(
    state: torch.Tensor | np.ndarray,
    background: tuple[int, int, int] = (255, 255, 255),
    scale: int = 1,
) -> Image.Image:
    """Composite the premultiplied colour over a solid background (RGB image)."""
    rgba = _rgba(state)
    bg = np.array(background, dtype=np.float32).reshape(3, 1, 1) / 255.0
    rgb = rgba[:3] + (1.0 - rgba[3:4]) * bg
    img = Image.fromarray((rgb.transpose(1, 2, 0) * 255.0 + 0.5).astype(np.uint8), "RGB")
    if scale != 1:
        img = img.resize((img.width * scale, img.height * scale), Image.Resampling.NEAREST)
    return img


def to_transparent_png(state: torch.Tensor | np.ndarray, scale: int = 8) -> Image.Image:
    """Straight-alpha RGBA image for the web fallback, upscaled smoothly."""
    rgba = _rgba(state)
    premul = (rgba.transpose(1, 2, 0) * 255.0 + 0.5).astype(np.uint8)
    img = Image.fromarray(premul, "RGBa")
    if scale != 1:
        img = img.resize((img.width * scale, img.height * scale), Image.Resampling.BILINEAR)
    return img.convert("RGBA")


def contact_sheet(
    images: list[Image.Image],
    labels: list[str],
    columns: int,
    background: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """Lay out equally sized images in a grid with a small label under each."""
    w, h = images[0].size
    label_h = 18
    rows = (len(images) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * w, rows * (h + label_h)), background)
    draw = ImageDraw.Draw(sheet)
    for i, (img, label) in enumerate(zip(images, labels)):
        x, y = (i % columns) * w, (i // columns) * (h + label_h)
        sheet.paste(img, (x, y))
        draw.text((x + 4, y + h + 3), label, fill=(60, 60, 60))
    return sheet
