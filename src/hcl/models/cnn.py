"""Convolutional network on the grid as a four-channel image (vol, missing flag, k, T)."""

from __future__ import annotations

from torch import Tensor, nn

from hcl.models.base import DEFAULT_BOUNDS, Bounds, Calibrator
from hcl.surfaces.batch import SurfaceBatch
from hcl.surfaces.grid import GRID_CHANNELS


class CNN(Calibrator):
    """Three 3x3 convolutions, an average over cells and a small dense head.

    The coordinate channels k and T keep the position information that averaging over
    cells would otherwise discard.
    """

    def __init__(
        self, channels: tuple[int, int, int], head: int, bounds: Bounds = DEFAULT_BOUNDS
    ) -> None:
        super().__init__(bounds)
        c1, c2, c3 = channels
        self.features = nn.Sequential(
            nn.Conv2d(len(GRID_CHANNELS), c1, kernel_size=3, padding=1),
            nn.ELU(),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.ELU(),
            nn.Conv2d(c2, c3, kernel_size=3, padding=1),
            nn.ELU(),
        )
        self.dense = nn.Sequential(nn.Linear(c3, head), nn.ELU(), nn.Linear(head, 5))

    def raw_outputs(self, batch: SurfaceBatch) -> Tensor:
        return self.dense(self.features(batch.grid).mean(dim=(2, 3)))
