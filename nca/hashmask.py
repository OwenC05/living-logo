"""A stateless integer hash that decides which cells update at each step.

Training uses ordinary random masks. The browser runtime (GLSL), the TypeScript
reference and the parity fixtures all use this hash instead, so the three
implementations pick exactly the same cells at every step. That makes the parity
tests exact comparisons rather than statistical ones.

The hash is Chris Wellons' lowbias32. A cell (x, y) fires at step t when

    h = lowbias32(x ^ lowbias32(y ^ lowbias32(t ^ seed)))
    (h >> 8) < round(fire_rate * 2**24)
"""

from __future__ import annotations

import torch

MASK32 = 0xFFFFFFFF


def lowbias32_int(x: int) -> int:
    """lowbias32 on a plain Python int: the readable reference implementation."""
    x &= MASK32
    x ^= x >> 16
    x = (x * 0x7FEB352D) & MASK32
    x ^= x >> 15
    x = (x * 0x846CA68B) & MASK32
    x ^= x >> 16
    return x


def _mul32(a: torch.Tensor, c: int) -> torch.Tensor:
    """(a * c) mod 2**32 for int64 tensors holding uint32 values.

    Multiplying two 32-bit numbers directly can overflow int64, so the product is
    built from the 16-bit halves of `a`; every intermediate stays below 2**49.
    """
    lo = a & 0xFFFF
    hi = a >> 16
    return (lo * c + (((hi * c) & 0xFFFF) << 16)) & MASK32


def lowbias32(x: torch.Tensor) -> torch.Tensor:
    """lowbias32 on an int64 tensor of uint32 values."""
    x = x & MASK32
    x = x ^ (x >> 16)
    x = _mul32(x, 0x7FEB352D)
    x = x ^ (x >> 15)
    x = _mul32(x, 0x846CA68B)
    x = x ^ (x >> 16)
    return x


def fire_threshold(fire_rate: float) -> int:
    """Threshold on the top 24 bits of the hash."""
    return int(round(fire_rate * (1 << 24)))


def fire_mask(
    height: int,
    width: int,
    step: int,
    seed: int,
    fire_rate: float,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """A (1, 1, height, width) float mask of the cells that update at `step`."""
    s = lowbias32_int((step ^ seed) & MASK32)
    ys = torch.arange(height, device=device, dtype=torch.int64).view(height, 1)
    xs = torch.arange(width, device=device, dtype=torch.int64).view(1, width)
    hy = lowbias32(ys ^ s)
    hx = lowbias32(xs ^ hy)
    fires = (hx >> 8) < fire_threshold(fire_rate)
    return fires.to(torch.float32).view(1, 1, height, width)
