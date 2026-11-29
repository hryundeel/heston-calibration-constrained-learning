"""Configurations of the three families at the three sizes of decision record 0004."""

from __future__ import annotations

from typing import Literal

from hcl.models.base import DEFAULT_BOUNDS, Bounds, Calibrator
from hcl.models.cnn import CNN
from hcl.models.mlp import MLP
from hcl.models.set_encoder import SetEncoder

Family = Literal["mlp", "cnn", "set"]
Size = Literal["s", "m", "l"]

FAMILIES: tuple[Family, ...] = ("mlp", "cnn", "set")
SIZES: tuple[Size, ...] = ("s", "m", "l")  # about 6.7k, 25k (main) and 100k parameters

_CONFIG: dict[tuple[Family, Size], dict] = {
    ("mlp", "s"): {"width": 28},
    ("mlp", "m"): {"width": 75},
    ("mlp", "l"): {"width": 185},
    ("cnn", "s"): {"channels": (12, 20, 20), "head": 24},
    ("cnn", "m"): {"channels": (24, 40, 40), "head": 48},
    ("cnn", "l"): {"channels": (48, 80, 80), "head": 96},
    ("set", "s"): {"width": 39},
    ("set", "m"): {"width": 78},
    ("set", "l"): {"width": 157},
}

_CLASSES = {"mlp": MLP, "cnn": CNN, "set": SetEncoder}


def build(family: Family, size: Size, bounds: Bounds = DEFAULT_BOUNDS) -> Calibrator:
    """The family's network at the given size, with the shared bounded output."""
    if (family, size) not in _CONFIG:
        raise ValueError(f"unknown family or size: {family!r}, {size!r}")
    return _CLASSES[family](**_CONFIG[(family, size)], bounds=bounds)
