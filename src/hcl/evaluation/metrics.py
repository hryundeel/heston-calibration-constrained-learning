"""Accuracy and speed on held-out surfaces (Section 2.5 of the thesis).

`evaluate` takes any function from a surface to parameters, so trained networks and the
classical baseline go through exactly the same metric code.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

import torch

from hcl.models.base import Calibrator
from hcl.pricing import HestonParams, Pricer, implied_vol
from hcl.surfaces.batch import make_batch
from hcl.surfaces.quotes import QuoteSet

Predictor = Callable[[QuoteSet], HestonParams]


def network_predictor(model: Calibrator) -> Predictor:
    """Wrap a trained network as a function from one surface to parameters of shape (1,)."""
    generator = torch.Generator().manual_seed(0)

    @torch.no_grad()
    def predict(surface: QuoteSet) -> HestonParams:
        model.eval()
        return model(make_batch([surface], 1, generator))

    return predict


@torch.no_grad()
def evaluate(predict: Predictor, surfaces: Sequence[QuoteSet], pricer: Pricer) -> dict[str, float]:
    """IV RMSE over all quotes (exact inversion), parameter error if known, time per surface."""
    squared, count, param_errors, seconds = 0.0, 0, [], 0.0
    for surface in surfaces:
        start = time.perf_counter()
        params = predict(surface)
        seconds += time.perf_counter() - start
        p = HestonParams.from_tensor(params.as_tensor().double())
        fields = [
            x.unsqueeze(0) for x in (surface.k, surface.T, surface.F, surface.D, surface.is_call)
        ]
        model_price = pricer(p, *fields).squeeze(0)
        model_iv = implied_vol(
            model_price, surface.k, surface.T, surface.F, surface.D, surface.is_call
        )
        squared += float(((model_iv - surface.iv) ** 2).sum())
        count += len(surface)
        if surface.params is not None:
            param_errors.append((p.as_tensor()[0] - surface.params.as_tensor()).abs())
    metrics = {
        "iv_rmse": (squared / count) ** 0.5,
        "seconds_per_surface": seconds / len(surfaces),
    }
    if param_errors:
        mae = torch.stack(param_errors).mean(dim=0)
        metrics |= {
            f"mae_{name}": float(v)
            for name, v in zip(HestonParams.__annotations__, mae, strict=True)
        }
    return metrics
