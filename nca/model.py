"""The neural cellular automaton.

Follows "Growing Neural Cellular Automata" (Mordvintsev, Randazzo, Niklasson and
Levin, Distill 2020): https://distill.pub/2020/growing-ca/

Each cell holds 16 numbers: premultiplied RGBA plus 12 hidden channels. Every step,
each cell perceives its 3x3 neighbourhood through three fixed filters per channel
(identity, Sobel x, Sobel y), a tiny network turns those 48 numbers into an update,
a random half of the cells apply their update, and cells with no living neighbour
(alpha above the threshold) are cleared.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CHANNELS = 16


class NCA(nn.Module):
    def __init__(
        self,
        channels: int = CHANNELS,
        hidden: int = 128,
        fire_rate: float = 0.5,
        alive_threshold: float = 0.1,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.hidden = hidden
        self.fire_rate = fire_rate
        self.alive_threshold = alive_threshold

        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        identity = torch.zeros(3, 3)
        identity[1, 1] = 1.0
        filters = torch.stack([identity, sobel_x, sobel_x.T])  # (3, 3, 3)
        # Depthwise layout: output channel 3*c + f applies filter f to state channel c.
        self.register_buffer(
            "filters", filters.repeat(channels, 1, 1).unsqueeze(1), persistent=False
        )

        self.w1 = nn.Conv2d(channels * 3, hidden, kernel_size=1)
        self.w2 = nn.Conv2d(hidden, channels, kernel_size=1, bias=False)
        nn.init.zeros_(self.w2.weight)  # start by doing nothing

    def perceive(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.filters, padding=1, groups=self.channels)

    def alive(self, x: torch.Tensor) -> torch.Tensor:
        return F.max_pool2d(x[:, 3:4], kernel_size=3, stride=1, padding=1) > self.alive_threshold

    def forward(self, x: torch.Tensor, fire: torch.Tensor | None = None) -> torch.Tensor:
        pre = self.alive(x)
        dx = self.w2(F.relu(self.w1(self.perceive(x))))
        if fire is None:
            fire = (torch.rand_like(x[:, :1]) < self.fire_rate).to(x.dtype)
        x = x + dx * fire
        return x * (pre & self.alive(x)).to(x.dtype)


def make_seed(
    height: int,
    width: int,
    channels: int = CHANNELS,
    batch: int = 1,
    device: torch.device | str | None = None,
    position: tuple[int, int] | None = None,
) -> torch.Tensor:
    """A state with one live cell: alpha and hidden channels set to 1, colour 0.

    `position` is (y, x); the default is the centre of the grid.
    """
    x = torch.zeros(batch, channels, height, width, device=device)
    cy, cx = position if position is not None else (height // 2, width // 2)
    x[:, 3:, cy, cx] = 1.0
    return x
