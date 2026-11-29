"""The parameter loss (Eq. 2.5) and the vega-normalised market-data term (Eq. 2.7)."""

from __future__ import annotations

import torch
from torch import Tensor

from hcl.models.base import Bounds
from hcl.pricing import HestonParams, Pricer
from hcl.surfaces.quotes import QuoteSet


def parameter_loss(pred: HestonParams, true: HestonParams, bounds: Bounds) -> Tensor:
    """Mean squared error after scaling each parameter by the width of its bounds."""
    span = torch.tensor(bounds.upper, dtype=torch.float64) - torch.tensor(
        bounds.lower, dtype=torch.float64
    )
    diff = (pred.as_tensor().double() - true.as_tensor().double()) / span
    return (diff**2).mean()


def market_loss(pred: HestonParams, quotes: QuoteSet, pricer: Pricer, vega_floor: float) -> Tensor:
    """Mean squared price error divided by each quote's market vega (decision record 0005).

    pred has fields of shape (B,) and quotes tensors of shape (B, Q). The vega comes from
    market data, so it is a constant here and no gradient flows through it.
    """
    params = HestonParams.from_tensor(pred.as_tensor().double())
    model = pricer(params, quotes.k, quotes.T, quotes.F, quotes.D, quotes.is_call)
    error = (model - quotes.price) / quotes.vega.clamp(min=vega_floor)
    return (error**2).mean()
