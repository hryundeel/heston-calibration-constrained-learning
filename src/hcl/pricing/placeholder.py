"""Placeholder pricer for the skeleton (task 3.4); replaced by the COS pricer in task 6.1.

It has the final signature of the Heston pricer but prices with Black's formula at the
volatility given by the Heston model's expected average variance over the option's life,
sqrt(theta + (v0 - theta) * (1 - exp(-kappa T)) / (kappa T)). It ignores sigma and rho,
so it cannot produce a skew; it only exercises the pipeline.
"""

from __future__ import annotations

import torch
from torch import Tensor

from hcl.pricing.black import black_price
from hcl.pricing.params import HestonParams


def average_vol(params: HestonParams, T: Tensor) -> Tensor:
    """Root of the expected average variance; params fields (B,), T (B, Q)."""
    v0, kappa, theta = (x.unsqueeze(-1) for x in (params.v0, params.kappa, params.theta))
    decay = (1 - torch.exp(-kappa * T)) / (kappa * T)
    return torch.sqrt(theta + (v0 - theta) * decay)


def price(
    params: HestonParams, k: Tensor, T: Tensor, F: Tensor, D: Tensor, is_call: Tensor
) -> Tensor:
    """Prices of shape (B, Q) for parameter fields of shape (B,) and quotes of shape (B, Q)."""
    return black_price(k, T, F, D, average_vol(params, T), is_call)
