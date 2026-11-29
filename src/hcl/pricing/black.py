"""Black's formula on the forward, its vega, and the exact implied-volatility inversion."""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.special import ndtr


def _d1(k: Tensor, T: Tensor, sigma: Tensor) -> Tensor:
    """d1 of Black's formula with log-moneyness k = ln(K/F)."""
    return (-k + 0.5 * sigma**2 * T) / (sigma * torch.sqrt(T))


def black_price(
    k: Tensor, T: Tensor, F: Tensor, D: Tensor, sigma: Tensor, is_call: Tensor
) -> Tensor:
    """Price of a European call (is_call True) or put under Black's formula (Eq. 1.1)."""
    K = F * torch.exp(k)
    d1 = _d1(k, T, sigma)
    d2 = d1 - sigma * torch.sqrt(T)
    call = D * (F * ndtr(d1) - K * ndtr(d2))
    put = D * (K * ndtr(-d2) - F * ndtr(-d1))
    return torch.where(is_call, call, put)


def black_vega(k: Tensor, T: Tensor, F: Tensor, D: Tensor, sigma: Tensor) -> Tensor:
    """Derivative of the Black price with respect to sigma; the same for calls and puts."""
    d1 = _d1(k, T, sigma)
    density = torch.exp(-0.5 * d1**2) / math.sqrt(2 * math.pi)
    return D * F * density * torch.sqrt(T)


@torch.no_grad()
def implied_vol(
    price: Tensor,
    k: Tensor,
    T: Tensor,
    F: Tensor,
    D: Tensor,
    is_call: Tensor,
    low: float = 1e-4,
    high: float = 5.0,
    iterations: int = 100,
) -> Tensor:
    """Exact inversion of Black's formula by bisection, for evaluation only (no gradient).

    The price increases strictly with sigma, so bisection on [low, high] converges to the
    unique implied volatility; 100 halvings resolve it far below 1e-10.
    """
    lo = torch.full_like(price, low)
    hi = torch.full_like(price, high)
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        too_high = black_price(k, T, F, D, mid, is_call) > price
        hi = torch.where(too_high, mid, hi)
        lo = torch.where(too_high, lo, mid)
    return 0.5 * (lo + hi)
