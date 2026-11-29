"""The fixed grid read by the MLP and the CNN, and a placeholder quote-to-grid mapping.

The grid has N_MONEYNESS log-moneyness values by N_MATURITY maturities and four channels.
The grid values and the mapping below are placeholders for the skeleton (task 3.4); the
final interpolation and missing-value rule belong to the data pipeline (task 6.3).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from hcl.surfaces.quotes import QuoteSet

N_MONEYNESS = 11
N_MATURITY = 8

# Channel order of a grid tensor of shape (B, 4, N_MONEYNESS, N_MATURITY).
GRID_CHANNELS = ("iv", "missing", "k", "T")

GRID_K = torch.linspace(-0.4, 0.2, N_MONEYNESS, dtype=torch.float64)
GRID_T = torch.tensor([7, 14, 30, 60, 91, 182, 273, 365], dtype=torch.float64) / 365

_K_SCALE = float(GRID_K[-1] - GRID_K[0])
_LOG_T_SCALE = math.log(float(GRID_T[-1] / GRID_T[0]))


def to_grid(quotes: QuoteSet, max_distance: float = 0.15) -> Tensor:
    """Grid of shape (4, N_MONEYNESS, N_MATURITY) from the quotes of one surface.

    Each cell takes the inverse-distance-weighted mean of the implied volatilities of
    quotes within max_distance, measured in log-moneyness and log-maturity scaled to the
    grid's range. Cells with no quote in reach are flagged missing and set to zero.
    """
    dk = (quotes.k[:, None, None] - GRID_K[None, :, None]) / _K_SCALE
    dt = (torch.log(quotes.T)[:, None, None] - torch.log(GRID_T)[None, None, :]) / _LOG_T_SCALE
    distance = torch.sqrt(dk**2 + dt**2)  # (Q, N_MONEYNESS, N_MATURITY)
    weight = torch.where(distance < max_distance, 1.0 / (distance + 1e-6), 0.0)
    total = weight.sum(dim=0)
    missing = total == 0
    iv = torch.where(missing, 0.0, (weight * quotes.iv[:, None, None]).sum(dim=0) / total)
    k, t = torch.meshgrid(GRID_K, GRID_T, indexing="ij")
    return torch.stack([iv, missing.to(iv.dtype), k, t])
