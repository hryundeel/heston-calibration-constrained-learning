"""Source adapters: one per data provider, each producing the canonical quote table."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import pandas as pd

from hcl.data.sources.optionsdx import OptionsDX


class Source(Protocol):
    """A data provider's file format.

    files lists the raw files of a directory in processing order; read turns one file
    into a canonical table (hcl.data.canonical). Nothing else is source-specific.
    """

    name: str

    def files(self, root: Path) -> list[Path]: ...

    def read(self, path: Path) -> pd.DataFrame: ...


SOURCES: dict[str, Source] = {"optionsdx": OptionsDX()}


def get_source(name: str) -> Source:
    if name not in SOURCES:
        raise ValueError(f"unknown source {name!r}; known: {sorted(SOURCES)}")
    return SOURCES[name]


__all__ = ["SOURCES", "Source", "get_source"]
