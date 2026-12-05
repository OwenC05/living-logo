"""Deterministic rollouts for the parity tests.

    python -m nca.reference --random --out web/public/fixtures/parity-random-32.json
    python -m nca.reference --weights web/public/models/oc.json --out web/public/fixtures/parity-oc-32.json

A fixture records the state after a few step counts, using the hash mask, so the
TypeScript reference (npm test) and the WebGL runtime (npm run parity) can be checked
against PyTorch. States are stored channel-major, (C, H, W) float32, base64.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np
import torch

from .export import load_document, model_from_document, weights_document
from .hashmask import fire_mask, lowbias32_int
from .model import NCA, make_seed

WEB_PUBLIC = Path(__file__).resolve().parent.parent / "web" / "public"
HASH_SAMPLES = [0, 1, 2, 3, 255, 65535, 65536, 12345678, 0x7FFFFFFF, 0x80000000, 0xDEADBEEF, 0xFFFFFFFF]


def random_model(seed: int = 0, w2_std: float = 0.05) -> NCA:
    """An untrained model whose update is not zero, so every part of the step is exercised."""
    torch.manual_seed(seed)
    model = NCA()
    torch.nn.init.normal_(model.w2.weight, std=w2_std)
    return model.eval()


@torch.no_grad()
def rollout(
    model: NCA,
    height: int,
    width: int,
    steps: list[int],
    hash_seed: int,
    seed_cell: tuple[int, int],
) -> dict[int, np.ndarray]:
    record = set(steps)
    states: dict[int, np.ndarray] = {}
    x = make_seed(height, width, channels=model.channels, position=seed_cell)
    for t in range(max(steps)):
        x = model(x, fire=fire_mask(height, width, t, hash_seed, model.fire_rate))
        if t + 1 in record:
            states[t + 1] = x[0].numpy().astype("<f4")
    return states


def url_for(path: Path) -> str:
    try:
        return "/" + path.resolve().relative_to(WEB_PUBLIC).as_posix()
    except ValueError:
        raise SystemExit(f"{path} is not inside web/public; pass --weights-url") from None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--weights", help="exported weights JSON")
    source.add_argument("--random", action="store_true", help="use a seeded random model instead")
    p.add_argument("--random-weights-out", default=str(WEB_PUBLIC / "fixtures" / "random-weights.json"))
    p.add_argument("--weights-url", help="URL the browser fetches the weights from")
    p.add_argument("--grid", type=int, default=32, help="square grid size for the fixture")
    p.add_argument("--steps", type=int, nargs="+", default=[1, 8, 32])
    p.add_argument("--hash-seed", type=int, default=7)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    n = args.grid
    seed_cell = (n // 2, n // 2)
    if args.random:
        model = random_model()
        weights_path = Path(args.random_weights_out)
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        doc = weights_document(model, (n, n), seed_cell, {"source": "random model, seed 0"})
        weights_path.write_text(json.dumps(doc, indent=2), encoding="utf-8", newline="\n")
    else:
        weights_path = Path(args.weights)
        model = model_from_document(load_document(weights_path)).eval()
    weights_url = args.weights_url or url_for(weights_path)

    states = rollout(model, n, n, args.steps, args.hash_seed, seed_cell)
    fixture = {
        "format": "living-logo-parity",
        "version": 1,
        "weightsUrl": weights_url,
        "grid": {"width": n, "height": n},
        "seed": {"x": seed_cell[1], "y": seed_cell[0]},
        "hashSeed": args.hash_seed,
        "channels": model.channels,
        "layout": "channel-major (C, H, W) float32, base64",
        "states": [
            {"step": s, "data": base64.b64encode(states[s].tobytes()).decode("ascii")}
            for s in sorted(states)
        ],
        "hashSamples": [[x, lowbias32_int(x)] for x in HASH_SAMPLES],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fixture, indent=2), encoding="utf-8", newline="\n")
    # The browser parity page runs every fixture listed here.
    index = sorted(p.name for p in out.parent.glob("parity-*.json"))
    (out.parent / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out} ({len(states)} states, weights at {weights_url})")


if __name__ == "__main__":
    main()
