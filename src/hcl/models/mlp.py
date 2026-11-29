"""Multilayer perceptron on the flattened grid of implied volatilities and missing flags."""

from __future__ import annotations

from torch import Tensor, nn

from hcl.models.base import DEFAULT_BOUNDS, Bounds, Calibrator
from hcl.surfaces.batch import SurfaceBatch
from hcl.surfaces.grid import N_MATURITY, N_MONEYNESS

N_INPUTS = 2 * N_MONEYNESS * N_MATURITY  # implied volatility and missing flag per cell


class MLP(Calibrator):
    """Three hidden layers of equal width; assumes nothing about the surface's structure."""

    def __init__(self, width: int, bounds: Bounds = DEFAULT_BOUNDS) -> None:
        super().__init__(bounds)
        self.net = nn.Sequential(
            nn.Linear(N_INPUTS, width),
            nn.ELU(),
            nn.Linear(width, width),
            nn.ELU(),
            nn.Linear(width, width),
            nn.ELU(),
            nn.Linear(width, 5),
        )

    def raw_outputs(self, batch: SurfaceBatch) -> Tensor:
        return self.net(batch.grid[:, :2].flatten(start_dim=1))
