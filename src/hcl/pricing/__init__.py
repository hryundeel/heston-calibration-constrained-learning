"""Heston pricing: parameters, characteristic function, COS pricer and Black formulas."""

from typing import Protocol

from torch import Tensor

from hcl.pricing.black import black_price, black_vega, implied_vol
from hcl.pricing.params import PARAM_NAMES, HestonParams


class Pricer(Protocol):
    """The pricing signature every pricer implements (system design, section 5)."""

    def __call__(
        self, params: HestonParams, k: Tensor, T: Tensor, F: Tensor, D: Tensor, is_call: Tensor
    ) -> Tensor: ...


__all__ = ["PARAM_NAMES", "HestonParams", "Pricer", "black_price", "black_vega", "implied_vol"]
