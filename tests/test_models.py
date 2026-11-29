"""Shared interface of the three families (task 3.2) and their sizes (decision record 0004)."""

import dataclasses

import pytest
import torch
from conftest import random_batch

from hcl.models import DEFAULT_BOUNDS, FAMILIES, SIZES, build

# Exact trainable-parameter counts from decision record 0004.
RECORDED_COUNTS = {
    ("mlp", "s"): 6_725, ("mlp", "m"): 25_055, ("mlp", "l"): 102_495,
    ("cnn", "s"): 6_873, ("cnn", "m"): 26_221, ("cnn", "l"): 102_357,
    ("set", "s"): 6_557, ("set", "m"): 25_277, ("set", "l"): 100_485,
}  # fmt: skip


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("size", SIZES)
def test_parameter_count_matches_the_record(family, size):
    assert build(family, size).n_parameters() == RECORDED_COUNTS[(family, size)]


@pytest.mark.parametrize("size", SIZES)
def test_families_are_matched_within_three_percent(size):
    counts = [build(f, size).n_parameters() for f in FAMILIES]
    mean = sum(counts) / len(counts)
    assert all(abs(c - mean) / mean <= 0.03 for c in counts)


@pytest.mark.parametrize("family", FAMILIES)
def test_output_is_five_parameters_inside_the_bounds(family):
    torch.manual_seed(0)
    model = build(family, "s")
    params = model(random_batch(b=6))
    values = params.as_tensor()
    assert values.shape == (6, 5)
    lower = torch.tensor(DEFAULT_BOUNDS.lower)
    upper = torch.tensor(DEFAULT_BOUNDS.upper)
    assert torch.all(values >= lower) and torch.all(values <= upper)


@pytest.mark.parametrize("family", FAMILIES)
def test_bounds_hold_even_for_extreme_raw_outputs(family):
    model = build(family, "s")
    extreme = torch.tensor([[-1e4] * 5, [1e4] * 5])
    values = model.head(extreme).as_tensor()
    assert torch.allclose(values[0], torch.tensor(DEFAULT_BOUNDS.lower))
    assert torch.allclose(values[1], torch.tensor(DEFAULT_BOUNDS.upper))


@pytest.mark.parametrize("family", FAMILIES)
def test_gradients_reach_every_trainable_parameter(family):
    torch.manual_seed(0)
    model = build(family, "s")
    model(random_batch()).as_tensor().sum().backward()
    assert all(p.grad is not None and torch.any(p.grad != 0) for p in model.parameters())


@pytest.mark.parametrize(
    ("family", "field"),
    [("mlp", "quotes"), ("cnn", "quotes"), ("set", "grid")],
)
def test_each_family_reads_only_its_own_representation(family, field):
    torch.manual_seed(0)
    model = build(family, "s")
    batch = random_batch()
    other = dataclasses.replace(batch, **{field: torch.rand_like(getattr(batch, field))})
    assert torch.equal(model(batch).as_tensor(), model(other).as_tensor())


def test_set_encoder_ignores_quote_order():
    torch.manual_seed(0)
    model = build("set", "s")
    batch = random_batch(b=1, q_max=20)
    batch = dataclasses.replace(batch, quote_mask=torch.ones(1, 20, dtype=torch.bool))
    permuted = dataclasses.replace(batch, quotes=batch.quotes[:, torch.randperm(20)])
    assert torch.allclose(model(batch).as_tensor(), model(permuted).as_tensor(), atol=1e-6)


def test_set_encoder_ignores_padding():
    torch.manual_seed(0)
    model = build("set", "s")
    batch = random_batch(b=3, q_max=25)
    noisy_padding = torch.where(
        batch.quote_mask.unsqueeze(-1), batch.quotes, torch.full_like(batch.quotes, 99.0)
    )
    padded = dataclasses.replace(batch, quotes=noisy_padding)
    assert torch.allclose(model(batch).as_tensor(), model(padded).as_tensor(), atol=1e-6)


def test_unknown_family_is_rejected():
    with pytest.raises(ValueError):
        build("transformer", "s")
