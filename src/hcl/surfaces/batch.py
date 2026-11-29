"""A batch carrying both input representations, so models never need to be told which."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from hcl.pricing.params import HestonParams
from hcl.surfaces.grid import GRID_CHANNELS, N_MATURITY, N_MONEYNESS, to_grid
from hcl.surfaces.quotes import QuoteSet


@dataclass(frozen=True)
class SurfaceBatch:
    """Inputs for a batch of B surfaces.

    grid: (B, 4, N_MONEYNESS, N_MATURITY), channels as in GRID_CHANNELS (MLP, CNN).
    quotes: (B, Qmax, 3) with columns k, T, iv, zero-padded (set encoder).
    quote_mask: (B, Qmax), True where a quote is real.
    loss_quotes: the quotes, with shape (B, Qloss), at which the market-data term is
        evaluated; None for purely synthetic batches.
    params: true parameters for synthetic surfaces, None for market surfaces.
    """

    grid: Tensor
    quotes: Tensor
    quote_mask: Tensor
    loss_quotes: QuoteSet | None = None
    params: HestonParams | None = None

    def __post_init__(self) -> None:
        b = self.grid.shape[0]
        expected_grid = (b, len(GRID_CHANNELS), N_MONEYNESS, N_MATURITY)
        if tuple(self.grid.shape) != expected_grid:
            raise ValueError(f"grid must have shape {expected_grid}, got {tuple(self.grid.shape)}")
        if self.quotes.ndim != 3 or self.quotes.shape[0] != b or self.quotes.shape[2] != 3:
            raise ValueError(f"quotes must have shape (B, Qmax, 3), got {tuple(self.quotes.shape)}")
        if tuple(self.quote_mask.shape) != tuple(self.quotes.shape[:2]):
            raise ValueError("quote_mask must have shape (B, Qmax)")

    def __len__(self) -> int:
        return self.grid.shape[0]


def pad_quotes(sets: list[QuoteSet]) -> tuple[Tensor, Tensor]:
    """Stack single-surface quote sets into (B, Qmax, 3) inputs and a (B, Qmax) mask."""
    if not sets:
        raise ValueError("need at least one quote set")
    q_max = max(len(s) for s in sets)
    quotes = torch.zeros(len(sets), q_max, 3, dtype=sets[0].iv.dtype)
    mask = torch.zeros(len(sets), q_max, dtype=torch.bool)
    for i, s in enumerate(sets):
        n = len(s)
        quotes[i, :n] = torch.stack([s.k, s.T, s.iv], dim=-1)
        mask[i, :n] = True
    return quotes, mask


def _select(sets: list[QuoteSet], n: int, generator: torch.Generator) -> QuoteSet:
    """n quotes per surface, drawn with replacement, stacked into shape (B, n)."""
    picks = [torch.randint(len(s), (n,), generator=generator) for s in sets]
    fields = ("k", "T", "iv", "price", "vega", "F", "D", "is_call")
    return QuoteSet(
        **{
            f: torch.stack([getattr(s, f)[i] for s, i in zip(sets, picks, strict=True)])
            for f in fields
        }
    )


def make_batch(sets: list[QuoteSet], loss_quotes: int, generator: torch.Generator) -> SurfaceBatch:
    """Both input representations (float32, for the networks) and the loss quotes (float64).

    The market-data term is evaluated at loss_quotes quotes per surface drawn from the
    observed quotes, never at grid cells (decision record 0005).
    """
    grid = torch.stack([to_grid(s) for s in sets]).float()
    quotes, mask = pad_quotes(sets)
    params = None
    if all(s.params is not None for s in sets):
        params = HestonParams.from_tensor(torch.stack([s.params.as_tensor() for s in sets]))
    return SurfaceBatch(
        grid=grid,
        quotes=quotes.float(),
        quote_mask=mask,
        loss_quotes=_select(sets, loss_quotes, generator),
        params=params,
    )
