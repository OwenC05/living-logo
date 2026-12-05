"""Check a trained model: does it hold its shape, and does it repair scratches?

    python -m nca.evaluate runs/oc/checkpoint.pt
    python -m nca.evaluate runs/oc/checkpoint.pt --json runs/oc/evaluation.json --sheet runs/oc/scratches.png

Inference only: a minute or two on a GPU. Run it from the repository root, so
that a relative --image path in the checkpoint's config still resolves.

1. Left alone: grow from the seed and keep stepping. 36,000 steps is 10 minutes
   in the browser at 60 steps a second. The loss and the number of alive cells
   should stay put.
2. Scratched: grow, erase a stroke the way the browser's eraser does, keep
   stepping. The usual failure is runaway growth, where a leftover fragment
   grows extra letters and the alive count keeps rising; each trial is checked
   for it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

import torch
from PIL import Image

from nca.export import load_checkpoint
from nca.model import NCA, make_seed
from nca.render import contact_sheet, to_image
from nca.target import make_target

#: Mouse-like scratches across the logo: start and end as fractions of the grid (x right, y down).
STROKES = {
    "diagonal": ((0.3, 0.25), (0.65, 0.75)),
    "horizontal": ((0.2, 0.5), (0.8, 0.5)),
}
#: Steps after the scratch at which to measure.
SCRATCH_MARKS = (0, 60, 120, 600, 2400, 4800)
#: A trial has run away if it ends with more than this multiple of the target's alive cells.
RUNAWAY = 1.25


def stroke_mask(
    height: int,
    width: int,
    a: tuple[float, float],
    b: tuple[float, float],
    radius: float,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """(H, W) mask, 0 within `radius` cells of the segment a-b (cell units, x right, y down)."""
    yy, xx = torch.meshgrid(
        torch.arange(height, device=device) + 0.5,
        torch.arange(width, device=device) + 0.5,
        indexing="ij",
    )
    (ax, ay), (bx, by) = a, b
    sx, sy = bx - ax, by - ay
    t = (((xx - ax) * sx + (yy - ay) * sy) / max(sx * sx + sy * sy, 1e-6)).clamp(0, 1)
    d = ((xx - ax - t * sx) ** 2 + (yy - ay - t * sy) ** 2).sqrt()
    return (d >= radius).float()


@torch.no_grad()
def evaluate(
    model: NCA,
    target: torch.Tensor,
    stability_steps: int = 36_000,
    trials: int = 4,
    grow_steps: int = 1000,
    scratch_marks: tuple[int, ...] = SCRATCH_MARKS,
    brush: float = 0.07,
    seed: int = 0,
    frames: list[tuple[str, Image.Image]] | None = None,
) -> dict:
    """Run both checks. `target` is (4, H, W) premultiplied RGBA on the model's device.

    `brush` is the eraser radius as a fraction of the grid, as in the browser.
    Pass a list as `frames` to collect pictures of the first trial of each stroke.
    """
    device = target.device
    _, h, w = target.shape
    threshold = model.alive_threshold
    target_alive = int((target[3] > threshold).sum())

    def loss(x: torch.Tensor) -> list[float]:
        return ((x[:, :4] - target) ** 2).mean(dim=(1, 2, 3)).tolist()

    def alive(x: torch.Tensor) -> list[int]:
        return (x[:, 3] > threshold).sum(dim=(1, 2)).tolist()

    torch.manual_seed(seed)

    # 1. Left alone; report the worst trial at each mark.
    marks = [m for m in (100, 1000, 10_000) if m < stability_steps] + [stability_steps]
    x = make_seed(h, w, model.channels, trials, device)
    left_alone = {}
    for t in range(1, stability_steps + 1):
        x = model(x)
        if t in marks:
            left_alone[t] = {"loss": max(loss(x)), "alive": max(alive(x))}

    # 2. Scratched: all trials of all strokes run side by side in one batch.
    names = list(STROKES)
    x = make_seed(h, w, model.channels, trials * len(names), device)
    for _ in range(grow_steps):
        x = model(x)
    radius = max(2.0, brush * min(h, w))
    masks = torch.stack(
        [
            stroke_mask(h, w, (ax * w, ay * h), (bx * w, by * h), radius, device)
            for (ax, ay), (bx, by) in STROKES.values()
        ]
    )
    x = x * masks.repeat_interleave(trials, dim=0)[:, None]
    history, pictures, done = [], {name: [] for name in names}, 0
    for mark in scratch_marks:
        for _ in range(mark - done):
            x = model(x)
        done = mark
        history.append((mark, loss(x), alive(x)))
        if frames is not None:
            for k, name in enumerate(names):
                pictures[name].append((f"{name} +{mark}", to_image(x[k * trials], scale=3)))
    if frames is not None:
        for name in names:
            frames.extend(pictures[name])

    scratches = {}
    for k, name in enumerate(names):
        own = slice(k * trials, (k + 1) * trials)
        after = {mark: {"loss": ls[own], "alive": al[own]} for mark, ls, al in history}
        first, last = after[scratch_marks[0]], after[scratch_marks[-1]]
        scratches[name] = {
            "after": after,
            "runaway": sum(n > RUNAWAY * target_alive for n in last["alive"]),
            "worse_than_scratch": sum(b > a for a, b in zip(first["loss"], last["loss"])),
        }
    return {
        "target_alive": target_alive,
        "trials": trials,
        "left_alone": left_alone,
        "scratches": scratches,
    }


def report(result: dict) -> str:
    n = result["trials"]
    lines = [f"target: {result['target_alive']} alive cells; {n} trials of each test", "left alone (worst trial):"]
    for step, r in result["left_alone"].items():
        lines.append(f"  step {step:>6}  loss {r['loss']:.5f}  alive {r['alive']}")
    for name, s in result["scratches"].items():
        lines.append(f"{name} scratch, steps after it (median loss / most alive cells):")
        lines.append(
            "  " + "  ".join(f"+{m} {median(r['loss']):.5f}/{max(r['alive'])}" for m, r in s["after"].items())
        )
        lines.append(
            f"  ran away in {s['runaway']} of {n}; ended worse than straight after the scratch "
            f"in {s['worse_than_scratch']} of {n}"
        )
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Check that a trained model holds its shape and repairs scratches.")
    p.add_argument("checkpoint", help="checkpoint.pt written by nca.train")
    p.add_argument("--steps", type=int, default=36_000, help="steps left alone (default 36000)")
    p.add_argument("--trials", type=int, default=4, help="trials of each test (default 4)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", help="default: cuda when available")
    p.add_argument("--json", help="write the results here")
    p.add_argument("--sheet", help="write pictures of the first trial of each scratch here")
    args = p.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(args.checkpoint, device=device)
    cfg = ckpt["config"]
    target = torch.from_numpy(
        make_target(cfg.get("text"), cfg.get("image"), cfg["size"], cfg["pad"], cfg["color"], cfg.get("font"))
    ).to(device)
    frames: list[tuple[str, Image.Image]] | None = [] if args.sheet else None
    result = evaluate(model, target, args.steps, args.trials, seed=args.seed, frames=frames)
    result["checkpoint"] = {"path": args.checkpoint, "iteration": ckpt.get("iteration")}
    print(report(result))
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2), encoding="utf-8", newline="\n")
        print(f"wrote {args.json}")
    if args.sheet and frames:
        labels, images = zip(*frames)
        contact_sheet(list(images), list(labels), columns=len(SCRATCH_MARKS)).save(args.sheet)
        print(f"wrote {args.sheet}")


if __name__ == "__main__":
    main()
