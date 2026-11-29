import torch

from hcl.surfaces import N_MATURITY, N_MONEYNESS, SurfaceBatch


def random_batch(b: int = 4, q_max: int = 30, seed: int = 0) -> SurfaceBatch:
    """A batch with random inputs and a different number of real quotes per surface."""
    g = torch.Generator().manual_seed(seed)
    grid = torch.rand(b, 4, N_MONEYNESS, N_MATURITY, generator=g)
    quotes = torch.rand(b, q_max, 3, generator=g)
    lengths = torch.randint(1, q_max + 1, (b,), generator=g)
    mask = torch.arange(q_max).unsqueeze(0) < lengths.unsqueeze(1)
    quotes = quotes * mask.unsqueeze(-1)
    return SurfaceBatch(grid=grid, quotes=quotes, quote_mask=mask)
