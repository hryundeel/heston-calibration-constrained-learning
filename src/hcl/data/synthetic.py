"""Synthetic surfaces: parameters from the prior, priced at a quote layout (task 6.2).

Until real market data exist, layouts come from placeholder_layout; in task 6.2 they are
replaced by the quote positions of randomly chosen real trading days.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from hcl.config import PriorConfig
from hcl.pricing import HestonParams, Pricer, black_vega, implied_vol
from hcl.surfaces.quotes import QuoteSet


@dataclass(frozen=True)
class Layout:
    """Where the quotes of a surface sit: tensors of shape (Q,)."""

    k: Tensor
    T: Tensor
    F: Tensor
    D: Tensor
    is_call: Tensor


def sample_prior(n: int, prior: PriorConfig, generator: torch.Generator) -> HestonParams:
    """n parameter sets drawn uniformly within the prior's bounds."""
    if prior.distribution != "uniform":
        raise ValueError(f"unsupported prior distribution {prior.distribution!r}")
    lower = torch.tensor(prior.lower, dtype=torch.float64)
    upper = torch.tensor(prior.upper, dtype=torch.float64)
    u = torch.rand(n, len(lower), generator=generator, dtype=torch.float64)
    return HestonParams.from_tensor(lower + (upper - lower) * u)


def placeholder_layout(generator: torch.Generator, forward: float = 4000.0) -> Layout:
    """A plausible SPX-like layout: a few expiries, wider strike ranges at longer ones."""
    days = torch.tensor([10, 21, 45, 91, 182, 273, 365], dtype=torch.float64)
    keep = torch.rand(len(days), generator=generator) < 0.8
    keep[0] = keep[-1] = True
    ks, ts = [], []
    for t in days[keep] / 365:
        width = float(torch.sqrt(t))
        ks.append(torch.linspace(-0.5 * width - 0.05, 0.25 * width + 0.03, 15, dtype=torch.float64))
        ts.append(torch.full((15,), float(t), dtype=torch.float64))
    k, T = torch.cat(ks), torch.cat(ts)
    return Layout(
        k=k,
        T=T,
        F=torch.full_like(k, forward),
        D=torch.exp(-0.02 * T),
        is_call=k >= 0,
    )


def price_surface(params: HestonParams, layout: Layout, pricer: Pricer) -> QuoteSet:
    """Price one parameter set (fields of shape (1,)) at a layout; keeps the true parameters."""
    fields = [x.unsqueeze(0) for x in (layout.k, layout.T, layout.F, layout.D, layout.is_call)]
    prices = pricer(params, *fields).squeeze(0).detach()
    iv = implied_vol(prices, layout.k, layout.T, layout.F, layout.D, layout.is_call)
    vega = black_vega(layout.k, layout.T, layout.F, layout.D, iv)
    single = HestonParams.from_tensor(params.as_tensor()[0])
    return QuoteSet(
        k=layout.k, T=layout.T, iv=iv, price=prices, vega=vega,
        F=layout.F, D=layout.D, is_call=layout.is_call, params=single,
    )  # fmt: skip


def synthetic_surfaces(
    n: int, prior: PriorConfig, pricer: Pricer, generator: torch.Generator
) -> list[QuoteSet]:
    """n synthetic surfaces, each with its own parameters and layout."""
    params = sample_prior(n, prior, generator).as_tensor()
    return [
        price_surface(
            HestonParams.from_tensor(params[i : i + 1]), placeholder_layout(generator), pricer
        )
        for i in range(n)
    ]
