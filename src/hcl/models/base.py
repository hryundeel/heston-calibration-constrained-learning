"""The Calibrator interface and the bounded output mapping shared by every family."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from hcl.pricing.params import PARAM_NAMES, HestonParams
from hcl.surfaces.batch import SurfaceBatch


@dataclass(frozen=True)
class Bounds:
    """Lower and upper bound of each parameter, in PARAM_NAMES order."""

    lower: tuple[float, float, float, float, float]
    upper: tuple[float, float, float, float, float]

    def __post_init__(self) -> None:
        if len(self.lower) != len(PARAM_NAMES) or len(self.upper) != len(PARAM_NAMES):
            raise ValueError("bounds need one value per parameter")
        if any(lo >= hi for lo, hi in zip(self.lower, self.upper, strict=True)):
            raise ValueError("every lower bound must be below its upper bound")


# Placeholder bounds until task 6.2 fixes the parameter prior: v0, kappa, theta, sigma, rho.
DEFAULT_BOUNDS = Bounds(
    lower=(1e-3, 0.1, 1e-3, 0.05, -0.99),
    upper=(0.5, 10.0, 0.5, 2.0, 0.0),
)


class BoundedHead(nn.Module):
    """Maps five raw outputs into the bounds: theta_j = l_j + (h_j - l_j) * sigmoid(z_j)."""

    def __init__(self, bounds: Bounds = DEFAULT_BOUNDS) -> None:
        super().__init__()
        self.bounds = bounds
        self.register_buffer("lower", torch.tensor(bounds.lower))
        self.register_buffer("span", torch.tensor(bounds.upper) - torch.tensor(bounds.lower))

    def forward(self, raw: Tensor) -> HestonParams:
        return HestonParams.from_tensor(self.lower + self.span * torch.sigmoid(raw))


class Calibrator(nn.Module, ABC):
    """A network that maps a batch of surfaces to Heston parameters inside the bounds.

    Subclasses implement raw_outputs, reading whichever representation of the batch they
    need. The bounded head is shared, so every family ends in the same layer.
    """

    def __init__(self, bounds: Bounds = DEFAULT_BOUNDS) -> None:
        super().__init__()
        self.head = BoundedHead(bounds)

    @abstractmethod
    def raw_outputs(self, batch: SurfaceBatch) -> Tensor:
        """Five unbounded outputs per surface, shape (B, 5)."""

    def forward(self, batch: SurfaceBatch) -> HestonParams:
        return self.head(self.raw_outputs(batch))

    def n_parameters(self) -> int:
        """Trainable parameters; the bounds are buffers and do not count."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
