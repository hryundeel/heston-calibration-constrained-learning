"""Task 5.2: the Heston COS pricer and its derivatives are correct (decision record 0011).

Written before the pricer exists. Until hcl.pricing.cos lands in task 6.1, every test here
is expected to fail. The reference is QuantLib's analytic Heston engine, an independent
implementation.
"""

import math

import pytest
import QuantLib as ql
import torch

from hcl.models import DEFAULT_BOUNDS
from hcl.pricing import HestonParams, black_price, implied_vol

try:
    from hcl.pricing import cos
except ImportError:
    cos = None

pytestmark = pytest.mark.xfail(cos is None, reason="hcl.pricing.cos lands in task 6.1", strict=True)

D64 = torch.float64
FORWARD = 4000.0
MATURITY_DAYS = (7, 30, 91, 182, 365)
TARGET_VOL_POINTS = 0.01  # record 0011
MIN_PRICE = 0.05  # one tick; cheaper quotes are removed by cleaning


def quantlib_price(F, D, days, K, is_call, v0, kappa, theta, sigma, rho):
    today = ql.Date(14, 7, 2021)
    ql.Settings.instance().evaluationDate = today
    T = days / 365
    curve = ql.YieldTermStructureHandle(
        ql.FlatForward(today, -math.log(D) / T, ql.Actual365Fixed())
    )
    process = ql.HestonProcess(
        curve, curve, ql.QuoteHandle(ql.SimpleQuote(F)), v0, kappa, theta, sigma, rho
    )
    engine = ql.AnalyticHestonEngine(ql.HestonModel(process), 1e-10, 1_000_000)
    kind = ql.Option.Call if is_call else ql.Option.Put
    option = ql.EuropeanOption(ql.PlainVanillaPayoff(kind, K), ql.EuropeanExercise(today + days))
    option.setPricingEngine(engine)
    return option.NPV()


def quote_grid():
    """Maturities from 7 to 365 days by log-moneyness from ln 0.8 to ln 1.2 (record 0011)."""
    k = torch.linspace(math.log(0.8), math.log(1.2), 9, dtype=D64)
    days = torch.tensor(MATURITY_DAYS, dtype=D64)
    kk, dd = torch.meshgrid(k, days, indexing="ij")
    k, days = kk.flatten(), dd.flatten()
    T = days / 365
    return k, days, T, torch.full_like(k, FORWARD), torch.exp(-0.02 * T), k >= 0


def sample_params(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    lower = torch.tensor(DEFAULT_BOUNDS.lower, dtype=D64)
    upper = torch.tensor(DEFAULT_BOUNDS.upper, dtype=D64)
    return lower + (upper - lower) * torch.rand(n, 5, generator=g, dtype=D64)


def single(values):
    return HestonParams.from_tensor(torch.tensor([values], dtype=D64))


def test_characteristic_function_is_a_martingale_characteristic_function():
    p = single([0.04, 1.5, 0.06, 0.8, -0.7])
    T = torch.tensor(0.75, dtype=D64)
    zero = cos.characteristic_function(torch.tensor(0.0 + 0j), T, p)
    assert torch.allclose(zero, torch.tensor(1.0 + 0j, dtype=torch.complex128))
    # E[F_T / F_0] = 1: the characteristic function at u = -i equals one.
    assert torch.allclose(
        cos.characteristic_function(torch.tensor(-1j), T, p).real, torch.ones(1, dtype=D64)
    )
    u = torch.linspace(0.1, 200.0, 400, dtype=D64).to(torch.complex128)
    assert torch.all(cos.characteristic_function(u, T, p).abs() <= 1 + 1e-12)


def test_agrees_with_quantlib_to_a_hundredth_of_a_volatility_point():
    k, days, T, F, D, is_call = quote_grid()
    values = sample_params(1000)
    params = HestonParams.from_tensor(values)
    model = cos.price(params, *(x.expand(len(values), -1) for x in (k, T, F, D, is_call)))
    errors, compared = [], 0
    for b in range(len(values)):
        v0, kappa, theta, sigma, rho = values[b].tolist()
        reference = torch.tensor(
            [
                quantlib_price(FORWARD, float(D[q]), int(days[q]), FORWARD * math.exp(float(k[q])),
                               bool(is_call[q]), v0, kappa, theta, sigma, rho)
                for q in range(len(k))
            ],
            dtype=D64,
        )  # fmt: skip
        keep = reference >= MIN_PRICE
        if not keep.any():
            continue
        iv_ref = implied_vol(reference[keep], k[keep], T[keep], F[keep], D[keep], is_call[keep])
        iv_cos = implied_vol(model[b][keep], k[keep], T[keep], F[keep], D[keep], is_call[keep])
        errors.append((iv_cos - iv_ref).abs().max())
        compared += int(keep.sum())
    assert compared > 20_000
    worst = 100 * float(torch.stack(errors).max())  # in volatility points
    assert worst < TARGET_VOL_POINTS, f"largest implied-volatility error {worst:.4f} vol points"


def test_put_call_parity_holds():
    k, _, T, F, D, _ = quote_grid()
    p = HestonParams.from_tensor(sample_params(8, seed=1))
    args = [x.expand(8, -1) for x in (k, T, F, D)]
    call = cos.price(p, *args, torch.ones_like(args[0], dtype=torch.bool))
    put = cos.price(p, *args, torch.zeros_like(args[0], dtype=torch.bool))
    assert torch.allclose(call - put, args[3] * (args[2] - args[2] * torch.exp(args[0])), atol=1e-6)


def test_reduces_to_black_without_volatility_of_variance():
    """With v0 = theta, no correlation and almost no vol of variance, variance stays at theta:
    Black's price. (With correlation, the departure from Black is first order in sigma.)"""
    k, _, T, F, D, is_call = quote_grid()
    p = single([0.04, 2.0, 0.04, 1e-3, 0.0])
    heston = cos.price(p, k[None], T[None], F[None], D[None], is_call[None])[0]
    black = black_price(k, T, F, D, torch.full_like(k, 0.2), is_call)
    assert torch.allclose(heston, black, rtol=1e-4, atol=1e-4)


def summed_price(values):
    k, _, T, F, D, is_call = quote_grid()
    params = HestonParams.from_tensor(values[None])
    return cos.price(params, k[None], T[None], F[None], D[None], is_call[None]).sum()


def test_gradients_match_finite_differences():
    base = torch.tensor([0.04, 1.5, 0.06, 0.8, -0.7], dtype=D64)
    values = base.clone().requires_grad_(True)
    summed_price(values).backward()
    for j in range(5):
        h = 1e-6 * max(1.0, abs(float(base[j])))
        up, down = base.clone(), base.clone()
        up[j] += h
        down[j] -= h
        numeric = (float(summed_price(up)) - float(summed_price(down))) / (2 * h)
        assert values.grad[j] == pytest.approx(numeric, rel=1e-4, abs=1e-6)


def test_no_nan_at_the_corners_of_the_bounds():
    k, _, T, F, D, is_call = quote_grid()
    lower, upper = DEFAULT_BOUNDS.lower, DEFAULT_BOUNDS.upper
    corners = torch.tensor(
        [[(upper if (i >> j) & 1 else lower)[j] for j in range(5)] for i in range(32)], dtype=D64
    )
    prices = cos.price(
        HestonParams.from_tensor(corners), *(x.expand(32, -1) for x in (k, T, F, D, is_call))
    )
    assert torch.isfinite(prices).all() and (prices >= -1e-8).all()


def test_prices_are_float64_with_one_price_per_quote():
    k, _, T, F, D, is_call = quote_grid()
    p = HestonParams.from_tensor(sample_params(3))
    prices = cos.price(p, *(x.expand(3, -1) for x in (k, T, F, D, is_call)))
    assert prices.dtype == D64 and prices.shape == (3, len(k))


def test_number_of_terms_is_a_power_of_two():
    assert cos.N_TERMS > 0 and cos.N_TERMS & (cos.N_TERMS - 1) == 0
