"""Placeholder market days for the skeleton (task 3.4); replaced by real data in task 6.3.

Each "market" surface is a synthetic surface with a skew added to its implied
volatilities, so that it is not exactly reproducible by the pricer, as real surfaces are
not reproducible by the Heston model. Dates are spread over the configured periods.
"""

from __future__ import annotations

from datetime import date

import torch

from hcl.config import Periods, PriorConfig
from hcl.data.synthetic import placeholder_layout, price_surface, sample_prior
from hcl.pricing import HestonParams, Pricer, black_price, black_vega
from hcl.surfaces.quotes import QuoteSet


def _dates(start: str, end: str, n: int) -> list[date]:
    a, b = date.fromisoformat(start).toordinal(), date.fromisoformat(end).toordinal()
    return [date.fromordinal(round(a + (b - a) * i / max(n - 1, 1))) for i in range(n)]


def placeholder_market(
    periods: Periods,
    days_per_period: int,
    prior: PriorConfig,
    pricer: Pricer,
    generator: torch.Generator,
    skew: float = 0.08,
) -> dict[str, list[QuoteSet]]:
    """Placeholder market surfaces for the train, val and test periods, without parameters."""
    out: dict[str, list[QuoteSet]] = {}
    for name in ("train", "val", "test"):
        start, end = getattr(periods, name)
        params = sample_prior(days_per_period, prior, generator).as_tensor()
        days = []
        for i, day in enumerate(_dates(start, end, days_per_period)):
            layout = placeholder_layout(generator)
            base = price_surface(HestonParams.from_tensor(params[i : i + 1]), layout, pricer)
            noise = torch.randn(len(base), generator=generator, dtype=torch.float64)
            iv = base.iv - skew * base.k + 0.002 * noise
            iv = iv.clamp(min=0.02)
            prices = black_price(layout.k, layout.T, layout.F, layout.D, iv, layout.is_call)
            days.append(
                QuoteSet(
                    k=layout.k,
                    T=layout.T,
                    iv=iv,
                    price=prices,
                    vega=black_vega(layout.k, layout.T, layout.F, layout.D, iv),
                    F=layout.F,
                    D=layout.D,
                    is_call=layout.is_call,
                    date=day,
                )  # fmt: skip
            )
        out[name] = days
    return out
