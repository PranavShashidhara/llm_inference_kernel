"""The MLP block behind a small interface, so an MoE block can replace it without touching
attention, the KV cache or the engine: anything callable as mlp(h: [S, H]) -> [S, H]."""
from __future__ import annotations

from typing import Callable

import torch


class DenseMLP:
    def __init__(self, gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor,
                 linear: Callable, swiglu: Callable):
        self.gate, self.up, self.down = gate, up, down
        self.linear, self.swiglu = linear, swiglu

    def __call__(self, h: torch.Tensor) -> torch.Tensor:
        return self.linear(self.swiglu(self.linear(h, self.gate), self.linear(h, self.up)), self.down)
