"""One day's option quotes, the representation the set encoder and the losses read."""

from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import date

from torch import Tensor

from hcl.pricing.params import HestonParams


@dataclass(frozen=True)
class QuoteSet:
    """Quotes of one surface (tensors of shape (Q,)) or of a batch (shape (B, Q)).

    k is log-moneyness ln(K/F), T the maturity in years, iv the implied volatility,
    price the out-of-the-money option price, vega the Black vega at the market implied
    volatility, F the forward and D the discount factor of the quote's expiry, and
    is_call marks calls (True) and puts (False).
    """

    k: Tensor
    T: Tensor
    iv: Tensor
    price: Tensor
    vega: Tensor
    F: Tensor
    D: Tensor
    is_call: Tensor
    date: date | None = None
    params: HestonParams | None = None

    def __post_init__(self) -> None:
        shapes = {
            getattr(self, f.name).shape for f in fields(self) if f.name not in ("date", "params")
        }
        if len(shapes) != 1:
            raise ValueError(f"all quote fields must share one shape, got {shapes}")

    def __len__(self) -> int:
        return self.k.shape[-1]
