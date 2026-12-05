"""Export a trained NCA for the browser runtime.

    python -m nca.export --checkpoint runs/oc/checkpoint.pt --out web/public/models/oc.json

Writes the weights as JSON (base64 little-endian float32) and, next to it, a PNG of
the grown logo, which the web component shows when WebGL2 is missing or the visitor
prefers reduced motion.

Browser layout (see web/src/lib/weights.ts):
    w1  hidden x 3*channels, row-major; column = filter*channels + channel,
        filters in the order identity, Sobel x / 8, Sobel y / 8
    b1  hidden
    w2  channels x hidden, row-major
PyTorch orders the perception channels as 3*channel + filter instead, so w1's
columns are permuted on the way out and back in.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
from pathlib import Path

import numpy as np
import torch

from .hashmask import fire_mask
from .model import NCA, make_seed
from .render import to_transparent_png

FORMAT = "living-logo-nca"
VERSION = 1


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode("ascii")


def _unb64(s: str, shape: tuple[int, ...]) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype="<f4").reshape(shape).copy()


def w1_columns(channels: int) -> list[int]:
    """PyTorch column for each browser column: browser f*C + c comes from PyTorch 3*c + f."""
    return [3 * c + f for f in range(3) for c in range(channels)]


def weights_document(
    model: NCA,
    grid: tuple[int, int],
    seed_cell: tuple[int, int],
    meta: dict | None = None,
) -> dict:
    """The JSON document the browser loads. `grid` and `seed_cell` are (y, x) ordered."""
    channels = model.channels
    w1 = model.w1.weight.detach().cpu().numpy()[:, :, 0, 0][:, w1_columns(channels)]
    b1 = model.w1.bias.detach().cpu().numpy()
    w2 = model.w2.weight.detach().cpu().numpy()[:, :, 0, 0]
    height, width = grid
    seed_y, seed_x = seed_cell
    return {
        "format": FORMAT,
        "version": VERSION,
        "channels": channels,
        "hidden": model.hidden,
        "fireRate": model.fire_rate,
        "aliveThreshold": model.alive_threshold,
        "grid": {"width": width, "height": height},
        "seed": {"x": seed_x, "y": seed_y},
        "layout": {
            "w1": "hidden x 3*channels float32, row-major; column = filter*channels + channel; "
            "filters = identity, sobelX/8, sobelY/8",
            "b1": "hidden float32",
            "w2": "channels x hidden float32, row-major",
        },
        "w1": _b64(w1),
        "b1": _b64(b1),
        "w2": _b64(w2),
        "meta": meta or {},
    }


def model_from_document(doc: dict) -> NCA:
    """Rebuild a PyTorch model from an exported document."""
    if doc.get("format") != FORMAT:
        raise ValueError(f"not a {FORMAT} document")
    channels, hidden = doc["channels"], doc["hidden"]
    model = NCA(
        channels=channels,
        hidden=hidden,
        fire_rate=doc["fireRate"],
        alive_threshold=doc["aliveThreshold"],
    )
    w1 = np.empty((hidden, 3 * channels), dtype=np.float32)
    w1[:, w1_columns(channels)] = _unb64(doc["w1"], (hidden, 3 * channels))
    with torch.no_grad():
        model.w1.weight.copy_(torch.from_numpy(w1)[:, :, None, None])
        model.w1.bias.copy_(torch.from_numpy(_unb64(doc["b1"], (hidden,))))
        model.w2.weight.copy_(torch.from_numpy(_unb64(doc["w2"], (channels, hidden)))[:, :, None, None])
    return model


def load_document(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8", newline="\n"))


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[NCA, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    model = NCA(
        channels=cfg["channels"],
        hidden=cfg["hidden"],
        fire_rate=cfg["fire_rate"],
        alive_threshold=cfg["alive_threshold"],
    )
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt


@torch.no_grad()
def grow(
    model: NCA,
    grid: tuple[int, int],
    seed_cell: tuple[int, int],
    steps: int,
    hash_seed: int = 0,
) -> torch.Tensor:
    """Run `steps` steps from the seed with the hash mask; returns the (C, H, W) state."""
    height, width = grid
    device = next(model.parameters()).device
    x = make_seed(height, width, channels=model.channels, device=device, position=seed_cell)
    for t in range(steps):
        x = model(x, fire=fire_mask(height, width, t, hash_seed, model.fire_rate, device))
    return x[0]


def export(
    checkpoint: str | Path,
    out: str | Path,
    fallback: str | Path | None = None,
    fallback_steps: int = 400,
    scale: int = 8,
) -> tuple[Path, Path]:
    model, ckpt = load_checkpoint(checkpoint)
    cfg = ckpt["config"]
    grid = (cfg["grid_height"], cfg["grid_width"])
    seed_cell = (cfg["seed_y"], cfg["seed_x"])
    meta = {
        "source": cfg.get("text") or str(cfg.get("image")),
        "iterations": ckpt["iteration"],
        "loss": ckpt["loss"],
        "exported": dt.datetime.now().isoformat(timespec="seconds"),
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(weights_document(model, grid, seed_cell, meta), indent=2), encoding="utf-8", newline="\n")
    fallback = Path(fallback) if fallback else out.with_suffix(".png")
    to_transparent_png(grow(model, grid, seed_cell, fallback_steps), scale).save(fallback)
    return out, fallback


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="checkpoint.pt written by nca.train")
    p.add_argument("--out", required=True, help="weights JSON to write, e.g. web/public/models/oc.json")
    p.add_argument("--fallback", help="fallback PNG (default: next to --out)")
    p.add_argument("--fallback-steps", type=int, default=400, help="steps to grow before the PNG is taken")
    p.add_argument("--scale", type=int, default=8, help="upscale factor of the PNG")
    args = p.parse_args()
    weights, png = export(args.checkpoint, args.out, args.fallback, args.fallback_steps, args.scale)
    print(f"wrote {weights} and {png}")


if __name__ == "__main__":
    main()
