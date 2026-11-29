"""Run configuration, loaded from TOML files in experiments/."""

from __future__ import annotations

import itertools
import json
import tomllib
from dataclasses import asdict, dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Any

from hcl.models.base import DEFAULT_BOUNDS
from hcl.models.sizes import FAMILIES, SIZES


@dataclass(frozen=True)
class Periods:
    """Inclusive date ranges of the temporal split, as ISO dates (decision for task 2.5)."""

    train: tuple[str, str]
    val: tuple[str, str]
    test: tuple[str, str]
    gap_trading_days: int = 21  # dropped from the end of train and of val

    def __post_init__(self) -> None:
        if self.gap_trading_days < 0:
            raise ValueError("gap_trading_days must be non-negative")
        ranges = [self.train, self.val, self.test]
        parsed = [(date.fromisoformat(a), date.fromisoformat(b)) for a, b in ranges]
        if any(a > b for a, b in parsed):
            raise ValueError("every period must start before it ends")
        if not (parsed[0][1] < parsed[1][0] and parsed[1][1] < parsed[2][0]):
            raise ValueError("periods must be ordered train < val < test without overlap")


@dataclass(frozen=True)
class PriorConfig:
    """Bounds of the synthetic parameter prior, in PARAM_NAMES order (task 6.2)."""

    lower: tuple[float, ...] = DEFAULT_BOUNDS.lower
    upper: tuple[float, ...] = DEFAULT_BOUNDS.upper
    distribution: str = "uniform"


@dataclass(frozen=True)
class RunConfig:
    """Everything that determines one training run."""

    family: str
    size: str
    lam: float
    seed: int
    steps: int
    batch_size: int
    lr: float
    quotes_per_surface: int
    vega_floor: float
    periods: Periods
    prior: PriorConfig = field(default_factory=PriorConfig)
    name: str = ""

    def __post_init__(self) -> None:
        if self.family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}, got {self.family!r}")
        if self.size not in SIZES:
            raise ValueError(f"size must be one of {SIZES}, got {self.size!r}")
        if self.lam < 0:
            raise ValueError("lam must be non-negative")
        for name in ("steps", "batch_size", "quotes_per_surface"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.lr <= 0 or self.vega_floor <= 0:
            raise ValueError("lr and vega_floor must be positive")

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON types (tuples become lists), as stored in run records."""
        return json.loads(json.dumps(asdict(self)))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunConfig:
        data = dict(data)
        periods = data.pop("periods")
        prior = data.pop("prior", {})
        return cls(
            **data,
            periods=Periods(
                **{k: tuple(v) if isinstance(v, list) else v for k, v in periods.items()}
            ),
            prior=PriorConfig(
                **{k: tuple(v) if isinstance(v, list) else v for k, v in prior.items()}
            ),
        )


def load_config(path: str | Path) -> RunConfig:
    """Read one run configuration from a TOML file."""
    with open(path, "rb") as f:
        return RunConfig.from_dict(tomllib.load(f))


def expand_grid(
    base: RunConfig,
    families: tuple[str, ...] = FAMILIES,
    sizes: tuple[str, ...] = SIZES,
    lams: tuple[float, ...] = (0.0,),
    seeds: tuple[int, ...] = (0,),
) -> list[RunConfig]:
    """Every combination of family, size, lam and seed, all else taken from base."""
    return [
        replace(base, family=f, size=s, lam=lam, seed=seed)
        for f, s, lam, seed in itertools.product(families, sizes, lams, seeds)
    ]
