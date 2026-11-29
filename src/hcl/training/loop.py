"""One training procedure for both objectives; lam is the only switch (system design)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from hcl.config import RunConfig
from hcl.models.base import Bounds, Calibrator
from hcl.models.sizes import build
from hcl.pricing import Pricer
from hcl.surfaces.batch import make_batch
from hcl.surfaces.quotes import QuoteSet
from hcl.training.losses import market_loss, parameter_loss

SyntheticSource = Callable[[int, torch.Generator], list[QuoteSet]]


@dataclass
class TrainResult:
    model: Calibrator
    final_parameter_loss: float
    final_market_loss: float | None


def train(
    config: RunConfig,
    synthetic: SyntheticSource,
    market: Sequence[QuoteSet],
    pricer: Pricer,
) -> TrainResult:
    """Train config.family at config.size for config.steps steps.

    Every step uses a synthetic batch. Only if config.lam > 0 is a batch of market
    surfaces drawn from `market` (training period only) and the market-data term added;
    with lam == 0 the market data are never touched.
    """
    torch.manual_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    bounds = Bounds(lower=tuple(config.prior.lower), upper=tuple(config.prior.upper))
    model = build(config.family, config.size, bounds=bounds)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)

    p_loss = m_loss = None
    for _ in range(config.steps):
        batch = make_batch(
            synthetic(config.batch_size, generator), config.quotes_per_surface, generator
        )
        p_loss = parameter_loss(model(batch), batch.params, bounds)
        loss = p_loss
        if config.lam > 0:
            picks = torch.randint(len(market), (config.batch_size,), generator=generator)
            market_batch = make_batch(
                [market[i] for i in picks], config.quotes_per_surface, generator
            )
            m_loss = market_loss(
                model(market_batch), market_batch.loss_quotes, pricer, config.vega_floor
            )
            loss = loss + config.lam * m_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return TrainResult(
        model=model,
        final_parameter_loss=float(p_loss.detach()),
        final_market_loss=None if m_loss is None else float(m_loss.detach()),
    )
