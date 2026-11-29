"""Cleaned quotes on disk: one parquet file per trading day, plus build metadata.

data/cleaned/
  days/YYYY-MM-DD.parquet   cleaned quotes of one day
  stats.csv                 quotes left after each cleaning stage, per day
  build.json                source, raw-file checksums, cleaning config, commit
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import torch

from hcl.surfaces.quotes import QuoteSet

COLUMNS = (
    "expiry_time",
    "strike",
    "right",
    "bid",
    "ask",
    "price",
    "k",
    "T",
    "F",
    "D",
    "iv",
    "vega",
    "is_call",
)


class CleanedStore:
    def __init__(self, root: str | Path = "data/cleaned") -> None:
        self.root = Path(root)
        self.days = self.root / "days"

    def write_day(self, day: date, quotes: pd.DataFrame) -> Path:
        self.days.mkdir(parents=True, exist_ok=True)
        path = self.days / f"{day.isoformat()}.parquet"
        quotes.loc[:, list(COLUMNS)].sort_values(["T", "k"]).to_parquet(path, index=False)
        return path

    def dates(self) -> list[date]:
        return sorted(date.fromisoformat(p.stem) for p in self.days.glob("*.parquet"))

    def frame(self, day: date) -> pd.DataFrame:
        return pd.read_parquet(self.days / f"{day.isoformat()}.parquet")

    def load(self, day: date) -> QuoteSet:
        """One day's cleaned quotes as a QuoteSet of float64 tensors."""
        df = self.frame(day)

        def col(name: str) -> torch.Tensor:
            return torch.tensor(df[name].to_numpy(), dtype=torch.float64)

        return QuoteSet(
            k=col("k"), T=col("T"), iv=col("iv"), price=col("price"), vega=col("vega"),
            F=col("F"), D=col("D"), is_call=torch.tensor(df["is_call"].to_numpy()), date=day,
        )  # fmt: skip

    def metadata(self) -> dict:
        return json.loads((self.root / "build.json").read_text())
