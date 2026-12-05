"""Train an NCA to grow, hold and repair a target.

    python -m nca.train --text OC --out runs/oc
    python -m nca.train --image path/to/logo.png --out runs/logo

Settings follow the Distill article's regeneration experiment: a pool of 1024
states, batches of 8, 64-96 steps per rollout, the worst sample reset to the seed
and the three best damaged, Adam at 2e-3 dropping to 2e-4 after 2000 iterations,
and per-tensor gradient normalisation. Gradient checkpointing (on by default on a
GPU) keeps backprop through ~96 steps inside a 4 GB card.

Outputs in --out: log.jsonl, config.json, target.png, rollout-*.png previews,
checkpoint.pt and, at the end, metrics.json.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.checkpoint import checkpoint

from .model import NCA, make_seed
from .render import contact_sheet, to_image
from .target import make_target, parse_hex


def run_steps(model: NCA, x: torch.Tensor, n: int) -> torch.Tensor:
    for _ in range(n):
        x = model(x)
    return x


def damage_mask(
    n: int, height: int, width: int, device: torch.device, shape: str = "circle"
) -> torch.Tensor:
    """(n, 1, H, W) mask that is 0 inside one random wound per sample.

    "circle" is the paper's damage. "stroke" cuts a line with round ends, like
    the eraser in the browser; "mixed" picks one of the two per sample.
    """
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, height, device=device),
        torch.linspace(-1, 1, width, device=device),
        indexing="ij",
    )
    centre = torch.rand(n, 2, 1, 1, device=device) - 0.5
    radius = 0.1 + 0.3 * torch.rand(n, 1, 1, 1, device=device)
    circle = (xx - centre[:, :1]) ** 2 + (yy - centre[:, 1:]) ** 2 < radius**2
    if shape == "circle":
        return (~circle).to(torch.float32)

    a = torch.rand(n, 2, 1, 1, device=device) * 1.2 - 0.6
    b = torch.rand(n, 2, 1, 1, device=device) * 1.2 - 0.6
    half_width = 0.08 + 0.1 * torch.rand(n, 1, 1, 1, device=device)
    sx, sy = b[:, :1] - a[:, :1], b[:, 1:] - a[:, 1:]
    t = (((xx - a[:, :1]) * sx + (yy - a[:, 1:]) * sy) / (sx**2 + sy**2 + 1e-6)).clamp(0, 1)
    stroke = (xx - a[:, :1] - t * sx) ** 2 + (yy - a[:, 1:] - t * sy) ** 2 < half_width**2
    if shape == "stroke":
        return (~stroke).to(torch.float32)
    use_stroke = torch.rand(n, 1, 1, 1, device=device) < 0.5
    return (~torch.where(use_stroke, stroke, circle)).to(torch.float32)


def fixed_cut(height: int, width: int, device: torch.device) -> torch.Tensor:
    """The same cut for every preview and metric: a circle through the right half."""
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, height, device=device),
        torch.linspace(-1, 1, width, device=device),
        indexing="ij",
    )
    return (~((xx - 0.25) ** 2 + yy**2 < 0.3**2)).to(torch.float32).view(1, 1, height, width)


@torch.no_grad()
def preview(model: NCA, seed: torch.Tensor, background: tuple[int, int, int]) -> Image.Image:
    """Growth from the seed, then a cut at step 1000 and the regrowth."""
    show = [0, 20, 40, 60, 100, 200, 500, 1000]
    regrow = [20, 50, 100, 300]
    x = seed.clone()
    frames, labels = [], []
    for t in range(show[-1] + 1):
        if t in show:
            frames.append(to_image(x[0], background, scale=3))
            labels.append(f"step {t}")
        if t < show[-1]:
            x = model(x)
    x = x * fixed_cut(*x.shape[-2:], x.device)
    frames.append(to_image(x[0], background, scale=3))
    labels.append("cut")
    done = 0
    for r in regrow:
        for _ in range(r - done):
            x = model(x)
        done = r
        frames.append(to_image(x[0], background, scale=3))
        labels.append(f"+{r} after cut")
    return contact_sheet(frames, labels, columns=7, background=background)


@torch.no_grad()
def evaluate(model: NCA, seed: torch.Tensor, target: torch.Tensor) -> dict:
    """Loss against the target over a long rollout, and recovery after the fixed cut."""
    def loss(x: torch.Tensor) -> float:
        return float(((x[:, :4] - target) ** 2).mean())

    growth = {}
    x = seed.clone()
    for t in range(1, 2001):
        x = model(x)
        if t in (50, 100, 200, 500, 1000, 2000):
            growth[t] = loss(x)
    x = x * fixed_cut(*x.shape[-2:], x.device)
    regrowth = {0: loss(x)}
    for t in range(1, 301):
        x = model(x)
        if t in (25, 50, 100, 200, 300):
            regrowth[t] = loss(x)
    return {"loss_after_steps": growth, "loss_after_cut_at_2000": regrowth}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="text to grow, e.g. your initials")
    source.add_argument("--image", help="PNG with transparency to grow instead of text")
    p.add_argument("--out", required=True, help="run folder, e.g. runs/oc")
    p.add_argument("--color", default="#2563eb", help="text colour (default: Tailwind blue-600)")
    p.add_argument("--font", help="TTF/OTF file (default: Segoe UI Black, then Arial Bold)")
    p.add_argument("--size", type=int, default=40, help="target size in cells before padding")
    p.add_argument("--pad", type=int, default=16, help="empty cells around the target")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--fire-rate", type=float, default=0.5)
    p.add_argument("--iters", type=int, default=8000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--pool", type=int, default=1024)
    p.add_argument("--damage", type=int, default=3, help="best samples damaged per batch (0 disables)")
    p.add_argument(
        "--damage-shape",
        choices=["circle", "stroke", "mixed"],
        default="circle",
        help="wound shape: the paper's circles, eraser-like strokes, or both",
    )
    p.add_argument("--min-steps", type=int, default=64)
    p.add_argument("--max-steps", type=int, default=96)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--lr-drop", type=int, default=2000, help="iteration where the learning rate drops 10x")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", help="cuda or cpu (default: cuda when available)")
    p.add_argument("--no-checkpointing", action="store_true", help="disable gradient checkpointing")
    p.add_argument("--checkpoint-every", type=int, default=8, help="steps per checkpointed segment")
    p.add_argument("--cudnn-benchmark", action="store_true", help="let cuDNN time its kernels first")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--preview-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--background", default="#ffffff", help="preview background colour")
    p.add_argument("--export", help="when done, export weights here, e.g. web/public/models/oc.json")
    args = p.parse_args()
    if not 0 <= args.damage < args.batch:
        p.error("--damage must be smaller than --batch")
    return args


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_checkpointing = device.type == "cuda" and not args.no_checkpointing
    torch.backends.cudnn.benchmark = args.cudnn_benchmark

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    target_np = make_target(args.text, args.image, args.size, args.pad, args.color, args.font)
    target = torch.from_numpy(target_np)[None].to(device)
    height, width = target_np.shape[1:]
    background = parse_hex(args.background)
    to_image(target_np, background, scale=4).save(out / "target.png")

    model = NCA(hidden=args.hidden, fire_rate=args.fire_rate).to(device)
    config = {
        "channels": model.channels,
        "hidden": model.hidden,
        "fire_rate": model.fire_rate,
        "alive_threshold": model.alive_threshold,
        "grid_height": height,
        "grid_width": width,
        "seed_y": height // 2,
        "seed_x": width // 2,
        **{k: v for k, v in vars(args).items() if k not in ("hidden", "fire_rate")},
    }
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[args.lr_drop], gamma=0.1)
    seed = make_seed(height, width, device=device)
    pool = seed.repeat(args.pool, 1, 1, 1)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def save(iteration: int, loss_value: float) -> None:
        torch.save(
            {"model": model.state_dict(), "config": config, "iteration": iteration, "loss": loss_value},
            out / "checkpoint.pt",
        )

    print(f"training on {device} ({height}x{width} grid, checkpointing {'on' if use_checkpointing else 'off'})")
    log = (out / "log.jsonl").open("a", encoding="utf-8")
    start = time.time()
    it, loss_value = 0, float("nan")
    try:
        for it in range(1, args.iters + 1):
            idx = torch.randint(args.pool, (args.batch,), device=device)
            x = pool[idx]
            with torch.no_grad():
                order = ((x[:, :4] - target) ** 2).mean(dim=(1, 2, 3)).argsort(descending=True)
            idx, x = idx[order], x[order].clone()
            x[:1] = seed  # the worst sample restarts from the seed
            if args.damage:
                x[-args.damage :] *= damage_mask(args.damage, height, width, device, args.damage_shape)

            steps, done = random.randint(args.min_steps, args.max_steps), 0
            while done < steps:
                k = min(args.checkpoint_every, steps - done)
                if use_checkpointing:  # keeps only every k-th state; the RNG is replayed exactly
                    x = checkpoint(run_steps, model, x, k, use_reentrant=False)
                else:
                    x = run_steps(model, x, k)
                done += k
            loss = ((x[:, :4] - target) ** 2).mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            with torch.no_grad():
                for p in model.parameters():
                    p.grad /= p.grad.norm() + 1e-8
            opt.step()
            sched.step()
            pool[idx] = x.detach()
            loss_value = loss.item()

            if it == 1 or it % args.log_every == 0:
                elapsed = time.time() - start
                rate = it / elapsed
                record = {
                    "iter": it,
                    "loss": loss_value,
                    "lr": sched.get_last_lr()[0],
                    "elapsed_s": round(elapsed, 1),
                    "iter_per_s": round(rate, 3),
                    "max_mem_mb": round(torch.cuda.max_memory_allocated(device) / 2**20)
                    if device.type == "cuda"
                    else None,
                }
                log.write(json.dumps(record) + "\n")
                log.flush()
                eta = (args.iters - it) / rate / 60
                print(f"iter {it:5d}  loss {loss_value:.5f}  {rate:.2f} it/s  eta {eta:.1f} min", flush=True)
            if it % args.preview_every == 0:
                preview(model, seed, background).save(out / f"rollout-{it:05d}.png")
            if it % args.save_every == 0:
                save(it, loss_value)
    except KeyboardInterrupt:
        print("interrupted: saving the checkpoint")
    finally:
        save(it, loss_value)
        log.close()

    preview(model, seed, background).save(out / "rollout-final.png")
    metrics = evaluate(model, seed, target)
    metrics.update({"iterations": it, "final_batch_loss": loss_value, "minutes": round((time.time() - start) / 60, 1)})
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))

    if args.export:
        from .export import export

        weights, png = export(out / "checkpoint.pt", args.export)
        print(f"exported {weights} and {png}")


if __name__ == "__main__":
    main()
