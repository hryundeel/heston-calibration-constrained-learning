import pytest
import torch

from hcl.pricing import PARAM_NAMES, HestonParams
from hcl.surfaces import QuoteSet, SurfaceBatch, pad_quotes


def test_params_round_trip_through_a_tensor():
    values = torch.rand(7, 5)
    params = HestonParams.from_tensor(values)
    assert len(params) == 7
    assert torch.equal(params.as_tensor(), values)
    assert torch.equal(params.rho, values[:, PARAM_NAMES.index("rho")])


def test_params_reject_mismatched_shapes():
    with pytest.raises(ValueError):
        HestonParams(*(torch.zeros(3),) * 4, torch.zeros(4))


def quote_set(n: int) -> QuoteSet:
    x = torch.arange(n, dtype=torch.float64)
    return QuoteSet(k=x, T=x + 1, iv=x / 10, price=x, vega=x, F=x, D=x, is_call=x > 1)


def test_pad_quotes_stacks_and_masks():
    quotes, mask = pad_quotes([quote_set(3), quote_set(5)])
    assert quotes.shape == (2, 5, 3)
    assert mask.tolist() == [[True] * 3 + [False] * 2, [True] * 5]
    assert torch.equal(quotes[0, 3:], torch.zeros(2, 3))
    assert torch.equal(quotes[1, :, 1], torch.arange(5, dtype=torch.float64) + 1)


def test_batch_rejects_a_wrong_grid_shape():
    with pytest.raises(ValueError):
        SurfaceBatch(
            grid=torch.zeros(2, 4, 10, 8),
            quotes=torch.zeros(2, 5, 3),
            quote_mask=torch.ones(2, 5, dtype=torch.bool),
        )
