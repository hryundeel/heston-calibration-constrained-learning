"""Temporal split into training, validation and test dates (decision record 0006)."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date

from hcl.config import Periods

ORDER = ("train", "val", "test")


def split_dates(dates: Iterable[date], periods: Periods) -> dict[str, list[date]]:
    """Assign each available date to its period, then drop the last gap_trading_days of the
    training and validation periods.

    The gap is counted in the dates given, i.e. in trading days that actually have data, so
    missing source days never shrink it. Dates outside every period are dropped.
    """
    available = sorted(set(dates))
    out = {}
    for name in ORDER:
        start, end = (date.fromisoformat(x) for x in getattr(periods, name))
        out[name] = [d for d in available if start <= d <= end]
    gap = periods.gap_trading_days
    if gap:
        for name in ("train", "val"):
            out[name] = out[name][:-gap]
    return out
