"""Task 5.4: the temporal split is clean (decision record 0006).

Written before the split exists. Until hcl.data.split lands in task 6.3, every test here
is expected to fail.
"""

from datetime import date, timedelta

import pytest

from hcl.config import Periods

try:
    from hcl.data.split import split_dates
except ImportError:
    split_dates = None

pytestmark = pytest.mark.xfail(
    split_dates is None, reason="hcl.data.split lands in task 6.3", raises=TypeError, strict=True
)

DECIDED = dict(
    train=("2010-01-04", "2018-12-31"),
    val=("2019-01-02", "2019-12-31"),
    test=("2020-01-02", "2023-12-29"),
)


def weekdays(start: str, end: str) -> list[date]:
    """A stand-in trading calendar: every weekday in [start, end]."""
    d, last, out = date.fromisoformat(start), date.fromisoformat(end), []
    while d <= last:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def split(gap: int = 21, dates=None):
    periods = Periods(**DECIDED, gap_trading_days=gap)
    return split_dates(dates or weekdays("2010-01-04", "2023-12-29"), periods)


def test_sets_are_disjoint_and_ordered():
    s = split()
    assert set(s) == {"train", "val", "test"}
    assert not (set(s["train"]) & set(s["val"]) or set(s["val"]) & set(s["test"]))
    assert not set(s["train"]) & set(s["test"])
    assert max(s["train"]) < min(s["val"]) and max(s["val"]) < min(s["test"])


def test_every_date_lies_in_its_period():
    s = split()
    for name, (start, end) in DECIDED.items():
        assert all(date.fromisoformat(start) <= d <= date.fromisoformat(end) for d in s[name])


def test_gap_of_trading_days_before_each_boundary():
    dates = weekdays("2010-01-04", "2023-12-29")
    s = split(gap=21, dates=dates)
    position = {d: i for i, d in enumerate(dates)}
    assert position[min(s["val"])] - position[max(s["train"])] > 21
    assert position[min(s["test"])] - position[max(s["val"])] > 21


def test_gap_is_counted_in_available_trading_days():
    """Missing source days must not shrink the gap: it is counted in the dates given."""
    dates = [d for d in weekdays("2010-01-04", "2023-12-29") if d.month != 12 or d.year != 2018]
    s = split(gap=21, dates=dates)
    between = [d for d in dates if max(s["train"]) < d < min(s["val"])]
    assert len(between) >= 21


def test_test_period_is_untouched_by_the_gap():
    s = split()
    test_days = [d for d in weekdays("2010-01-04", "2023-12-29") if d >= date(2020, 1, 2)]
    assert s["test"] == test_days


def test_dates_outside_all_periods_are_dropped():
    dates = weekdays("2009-06-01", "2024-03-29")
    s = split(dates=dates)
    kept = s["train"] + s["val"] + s["test"]
    assert min(kept) >= date(2010, 1, 4) and max(kept) <= date(2023, 12, 29)


def test_zero_gap_keeps_whole_periods():
    s = split(gap=0)
    assert max(s["train"]) == date(2018, 12, 31) and max(s["val"]) == date(2019, 12, 31)
