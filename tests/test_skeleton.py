"""Skeleton pipeline (task 3.4): Black formulas, losses, the lam switch, end to end."""

from dataclasses import replace

import pytest
import torch

from hcl.config import Periods, PriorConfig, RunConfig
from hcl.data.placeholder import placeholder_market
from hcl.data.synthetic import placeholder_layout, synthetic_surfaces
from hcl.evaluation import evaluate, network_predictor
from hcl.models import DEFAULT_BOUNDS
from hcl.pricing import HestonParams, black_price, black_vega, implied_vol, placeholder
from hcl.runs import RunStore
from hcl.surfaces import GRID_K, GRID_T, QuoteSet, make_batch, to_grid
from hcl.train import main
from hcl.training import market_loss, parameter_loss, train

D64 = torch.float64
PERIODS = Periods(
    train=("2010-01-04", "2015-12-31"),
    val=("2016-01-04", "2016-12-30"),
    test=("2017-01-03", "2018-12-31"),
)


def config(**changes) -> RunConfig:
    base = RunConfig(
        family="mlp", size="s", lam=0.0, seed=0, steps=3, batch_size=4, lr=1e-3,
        quotes_per_surface=20, vega_floor=1.0, periods=PERIODS,
    )  # fmt: skip
    return replace(base, **changes)


def quotes(n: int = 9) -> tuple:
    k = torch.linspace(-0.3, 0.2, n, dtype=D64)
    T = torch.linspace(0.1, 1.5, n, dtype=D64)
    F = torch.full_like(k, 4000.0)
    D = torch.exp(-0.03 * T)
    return k, T, F, D


def test_black_satisfies_put_call_parity():
    k, T, F, D = quotes()
    sigma = torch.full_like(k, 0.2)
    call = black_price(k, T, F, D, sigma, torch.ones_like(k, dtype=torch.bool))
    put = black_price(k, T, F, D, sigma, torch.zeros_like(k, dtype=torch.bool))
    assert torch.allclose(call - put, D * (F - F * torch.exp(k)), rtol=1e-10)


def test_black_vega_matches_autograd():
    k, T, F, D = quotes()
    sigma = torch.full_like(k, 0.25, requires_grad=True)
    black_price(k, T, F, D, sigma, k >= 0).sum().backward()
    assert torch.allclose(sigma.grad, black_vega(k, T, F, D, sigma.detach()), rtol=1e-8)


def test_implied_vol_inverts_black_exactly():
    k, T, F, D = quotes()
    # Volatilities high enough that no price underflows to zero: a zero price carries no
    # information about volatility, and the cleaning filters drop such quotes anyway.
    sigma = torch.linspace(0.2, 0.9, len(k), dtype=D64)
    is_call = k >= 0
    recovered = implied_vol(black_price(k, T, F, D, sigma, is_call), k, T, F, D, is_call)
    assert torch.allclose(recovered, sigma, atol=1e-9)


def test_placeholder_pricer_has_the_final_signature_and_is_differentiable():
    k, T, F, D = (x.repeat(2, 1) for x in quotes())
    params = HestonParams.from_tensor(
        torch.tensor([[0.04, 2.0, 0.05, 0.5, -0.7]] * 2, dtype=D64, requires_grad=True)
    )
    prices = placeholder.price(params, k, T, F, D, k >= 0)
    assert prices.shape == k.shape
    prices.sum().backward()


def test_to_grid_places_quotes_and_flags_far_cells():
    k, t = torch.meshgrid(GRID_K, GRID_T, indexing="ij")
    keep = k.flatten() > -0.25  # leave the low-strike cells without quotes
    iv = 0.1 + 0.2 * t.flatten()[keep]
    surface = QuoteSet(
        k=k.flatten()[keep], T=t.flatten()[keep], iv=iv, price=iv, vega=iv,
        F=iv, D=iv, is_call=iv > 0,
    )  # fmt: skip
    grid = to_grid(surface, max_distance=0.05)
    observed = grid[1] == 0
    assert torch.allclose(grid[0][observed], (0.1 + 0.2 * t)[observed], atol=1e-4)
    assert torch.all(grid[1][k < -0.3] == 1)


def test_parameter_loss_is_zero_only_at_the_truth():
    true = HestonParams.from_tensor(torch.tensor([[0.04, 2.0, 0.05, 0.5, -0.7]], dtype=D64))
    other = HestonParams.from_tensor(torch.tensor([[0.05, 2.0, 0.05, 0.5, -0.7]], dtype=D64))
    assert parameter_loss(true, true, DEFAULT_BOUNDS) == 0
    assert parameter_loss(other, true, DEFAULT_BOUNDS) > 0


def test_market_loss_is_zero_when_prices_match_and_uses_the_vega_floor():
    g = torch.Generator().manual_seed(1)
    [surface] = synthetic_surfaces(1, PriorConfig(), placeholder.price, g)
    batch = make_batch([surface], 30, g)
    truth = batch.params
    assert market_loss(truth, batch.loss_quotes, placeholder.price, 1.0) < 1e-12
    off = HestonParams.from_tensor(truth.as_tensor() * 1.1)
    low_floor = market_loss(off, batch.loss_quotes, placeholder.price, 1e-6)
    high_floor = market_loss(off, batch.loss_quotes, placeholder.price, 1e6)
    assert high_floor < low_floor


class Untouchable(list):
    def __getitem__(self, item):
        raise AssertionError("market data used with lam = 0")

    def __len__(self):
        raise AssertionError("market data used with lam = 0")


def synthetic(n, g):
    return synthetic_surfaces(n, PriorConfig(), placeholder.price, g)


def test_lam_zero_never_touches_market_data():
    result = train(config(lam=0.0), synthetic, Untouchable(), placeholder.price)
    assert result.final_market_loss is None


@pytest.mark.parametrize("family", ["mlp", "cnn", "set"])
def test_every_family_trains_and_evaluates_with_the_market_term(family):
    g = torch.Generator().manual_seed(0)
    market = placeholder_market(PERIODS, 4, PriorConfig(), placeholder.price, g)
    result = train(config(family=family, lam=0.5), synthetic, market["train"], placeholder.price)
    assert result.final_market_loss is not None
    metrics = evaluate(network_predictor(result.model), market["test"], placeholder.price)
    assert 0 < metrics["iv_rmse"] < 1


def test_same_seed_gives_the_same_model():
    a = train(config(), synthetic, [], placeholder.price).model
    b = train(config(), synthetic, [], placeholder.price).model
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(), strict=True))


def test_placeholder_market_dates_fall_in_their_periods():
    g = torch.Generator().manual_seed(0)
    market = placeholder_market(PERIODS, 3, PriorConfig(), placeholder.price, g)
    for name, days in market.items():
        start, end = getattr(PERIODS, name)
        assert all(start <= d.date.isoformat() <= end for d in days)
        assert all(d.params is None for d in days)


def test_layout_has_calls_above_and_puts_below_the_forward():
    layout = placeholder_layout(torch.Generator().manual_seed(0))
    assert torch.equal(layout.is_call, layout.k >= 0)


def test_command_line_writes_one_record_per_lam(tmp_path):
    cfg = tmp_path / "run.toml"
    cfg.write_text(
        'family = "set"\nsize = "s"\nlam = 0.0\nseed = 0\nsteps = 2\nbatch_size = 4\n'
        "lr = 1e-3\nquotes_per_surface = 20\nvega_floor = 1.0\n\n[periods]\n"
        'train = ["2010-01-04", "2015-12-31"]\nval = ["2016-01-04", "2016-12-30"]\n'
        'test = ["2017-01-03", "2018-12-31"]\n'
    )
    run_ids = main(["--config", str(cfg), "--lam", "0", "--lam", "0.5",
                    "--runs-dir", str(tmp_path / "runs"), "--days-per-period", "3"])  # fmt: skip
    store = RunStore(tmp_path / "runs")
    records = [store.load(r) for r in run_ids]
    assert [r.config["lam"] for r in records] == [0.0, 0.5]
    assert {k for k in records[0].config if records[0].config[k] != records[1].config[k]} == {"lam"}
    assert all("test_iv_rmse" in r.metrics for r in records)
    assert (
        "final_market_loss" in records[1].metrics and "final_market_loss" not in records[0].metrics
    )
