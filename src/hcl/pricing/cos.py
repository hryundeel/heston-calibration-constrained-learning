"""Heston prices by the COS method (task 6.1; decision records 0011 and 0014).

The characteristic function is written in the numerically stable form of Albrecher et al.
(2007). Prices follow Fang and Oosterlee (2008): the density of the log-return is expanded
in a cosine series on a truncation interval whose coefficients come straight from the
characteristic function. As they recommend for heavy-tailed models, the interval's
half-width is L * sqrt(c2 + sqrt(c4)), and puts are priced by the series while calls follow
from put-call parity, because the bounded put payoff does not amplify truncation error.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from hcl.pricing.params import HestonParams

N_TERMS = 1024  # smallest power of two meeting the 0.01-vol-point target (tests/test_pricer.py)
WIDTH = 10.0  # L: the interval's half-width is L * sqrt(c2 + sqrt(c4))


def characteristic_function(u: Tensor, T: Tensor, params: HestonParams) -> Tensor:
    """E[exp(i u x_T)] for the log-return of the forward x_T = ln(F_T / F_0).

    u may be complex; u, T and the parameter fields broadcast against each other.
    """
    u = torch.as_tensor(u).to(torch.complex128)
    T = torch.as_tensor(T, dtype=torch.float64)
    v0, kappa, theta, sigma, rho = (
        getattr(params, name).to(torch.float64) for name in ("v0", "kappa", "theta", "sigma", "rho")
    )
    iu = 1j * u
    b = kappa - rho * sigma * iu
    d = torch.sqrt(b * b + sigma**2 * (iu + u * u))
    g = (b - d) / (b + d)
    e = torch.exp(-d * T)
    C = kappa * theta / sigma**2 * ((b - d) * T - 2 * torch.log((1 - g * e) / (1 - g)))
    D = (b - d) / sigma**2 * (1 - e) / (1 - g * e)
    return torch.exp(C + D * v0)


@torch.no_grad()
def _cumulants(T: Tensor, params: HestonParams, h: float = 0.05) -> tuple[Tensor, Tensor]:
    """Mean c1 and spread c2 + sqrt(c4) of x_T, from the log characteristic function.

    With ln phi(u) = i c1 u - c2 u^2 / 2 + c4 u^4 / 24 + ..., the even part at h and 2h gives
    c2 and c4, and the odd part gives c1. Used only to place the truncation interval, so the
    O(h^2) error of the differences does not matter.
    """

    def log_phi(u: float) -> Tensor:
        return torch.log(characteristic_function(torch.tensor(u), T, params))

    f1, f2 = log_phi(h).real, log_phi(2 * h).real
    c1 = (log_phi(h) - log_phi(-h)).imag / (2 * h)
    c2 = (f2 - 16 * f1) / (6 * h**2)
    c4 = 2 * (f2 - 4 * f1) / h**4
    return c1, (c2.clamp(min=1e-12) + torch.sqrt(c4.clamp(min=0)))


def _chi(u: Tensor, a: Tensor, c: Tensor, d: Tensor) -> Tensor:
    """Integral of exp(y) cos(u (y - a)) over [c, d]."""
    ud, uc = u * (d - a), u * (c - a)
    return (
        torch.cos(ud) * torch.exp(d) - torch.cos(uc) * torch.exp(c)
        + u * (torch.sin(ud) * torch.exp(d) - torch.sin(uc) * torch.exp(c))
    ) / (1 + u * u)  # fmt: skip


def _psi(u: Tensor, a: Tensor, c: Tensor, d: Tensor) -> Tensor:
    """Integral of cos(u (y - a)) over [c, d]; equals d - c for u = 0."""
    safe = torch.where(u == 0, torch.ones_like(u), u)
    return torch.where(
        u == 0, d - c, (torch.sin(safe * (d - a)) - torch.sin(safe * (c - a))) / safe
    )


def price(
    params: HestonParams,
    k: Tensor,
    T: Tensor,
    F: Tensor,
    D: Tensor,
    is_call: Tensor,
    n_terms: int = N_TERMS,
    width: float = WIDTH,
) -> Tensor:
    """Prices of shape (B, Q) for parameter fields of shape (B,) and quotes of shape (B, Q).

    k is log-moneyness ln(K/F). With y = ln(F_T / K) = x_T - k, the truncation interval for
    each quote is [-k + c1 - L s, -k + c1 + L s] with s = sqrt(c2 + sqrt(c4)), so the
    expansion is centred on that quote's own distribution and the series coefficients are
    shared by every strike of a maturity. Puts come from the series and calls from put-call
    parity, C = P + D (F - K). Differentiable in the parameters; the interval is held fixed.
    """
    batch = HestonParams.from_tensor(params.as_tensor().to(torch.float64).unsqueeze(-2))  # (B, 1)
    k, T, F, D = (torch.as_tensor(x, dtype=torch.float64) for x in (k, T, F, D))
    c1, c2 = _cumulants(T, batch)  # (B, Q)
    half = width * torch.sqrt(c2)
    start = c1 - half  # lower end of the interval for x_T
    span = 2 * half
    j = torch.arange(n_terms, dtype=torch.float64)
    u = j * math.pi / span.unsqueeze(-1)  # (B, Q, N)
    column = HestonParams.from_tensor(batch.as_tensor().unsqueeze(-2))  # (B, 1, 1)
    phi = characteristic_function(u, T.unsqueeze(-1), column)
    A = 2 / span.unsqueeze(-1) * (phi * torch.exp(-1j * u * start.unsqueeze(-1))).real
    A = torch.cat([0.5 * A[..., :1], A[..., 1:]], dim=-1)  # first term halved

    a = (-k + start).unsqueeze(-1)  # interval for y, per quote
    b = a + span.unsqueeze(-1)
    put_hi = torch.maximum(torch.minimum(b, torch.zeros_like(a)), a)
    put_payoff = _psi(u, a, a, put_hi) - _chi(u, a, a, put_hi)
    strike = F * torch.exp(k)
    put = D * strike * (A * put_payoff).sum(dim=-1)
    # No-arbitrage floor: in extreme tails the series can dip a fraction of a tick below it.
    put = torch.maximum(put, D * torch.clamp(strike - F, min=0))
    return torch.where(is_call, put + D * (F - strike), put)
