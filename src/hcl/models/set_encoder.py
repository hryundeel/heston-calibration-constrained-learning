"""Set encoder (Deep Sets) on the raw quotes: f(S) = rho(mean phi(q), max phi(q))."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from hcl.models.base import DEFAULT_BOUNDS, Bounds, Calibrator
from hcl.surfaces.batch import SurfaceBatch


class SetEncoder(Calibrator):
    """Applies phi to every quote, pools by masked mean and max, and maps with rho.

    The output does not depend on the order or the number of quotes, and padded entries
    (quote_mask False) never influence it.
    """

    def __init__(self, width: int, bounds: Bounds = DEFAULT_BOUNDS) -> None:
        super().__init__(bounds)
        self.phi = nn.Sequential(
            nn.Linear(3, width),
            nn.ELU(),
            nn.Linear(width, width),
            nn.ELU(),
            nn.Linear(width, width),
            nn.ELU(),
        )
        self.rho = nn.Sequential(nn.Linear(2 * width, width), nn.ELU(), nn.Linear(width, 5))

    def raw_outputs(self, batch: SurfaceBatch) -> Tensor:
        h = self.phi(batch.quotes)  # (B, Q, width)
        mask = batch.quote_mask.unsqueeze(-1)  # (B, Q, 1)
        count = mask.sum(dim=1).clamp(min=1)
        mean = (h * mask).sum(dim=1) / count
        maximum = h.masked_fill(~mask, float("-inf")).amax(dim=1)
        maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
        return self.rho(torch.cat([mean, maximum], dim=-1))
