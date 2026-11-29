"""The five Heston parameters as a batch of tensors."""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch
from torch import Tensor

PARAM_NAMES = ("v0", "kappa", "theta", "sigma", "rho")


@dataclass(frozen=True)
class HestonParams:
    """A batch of Heston parameter sets; every field is a tensor of shape (B,).

    v0 is the initial variance, kappa the speed of mean reversion, theta the long-run
    variance, sigma the volatility of variance and rho the price-variance correlation.
    """

    v0: Tensor
    kappa: Tensor
    theta: Tensor
    sigma: Tensor
    rho: Tensor

    def __post_init__(self) -> None:
        shapes = {getattr(self, f.name).shape for f in fields(self)}
        if len(shapes) != 1:
            raise ValueError(f"all parameters must share one shape, got {shapes}")

    def as_tensor(self) -> Tensor:
        """Stack into shape (B, 5), columns in PARAM_NAMES order."""
        return torch.stack([getattr(self, name) for name in PARAM_NAMES], dim=-1)

    @classmethod
    def from_tensor(cls, values: Tensor) -> HestonParams:
        """Inverse of as_tensor: split the last dimension of size 5 into the parameters."""
        if values.shape[-1] != len(PARAM_NAMES):
            raise ValueError(f"last dimension must be 5, got {values.shape[-1]}")
        return cls(*values.unbind(dim=-1))

    def __len__(self) -> int:
        return self.v0.shape[0]
