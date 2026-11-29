"""From the canonical quote table to cleaned out-of-the-money quotes (task 6.3).

Source-agnostic: every rule here reads only canonical columns. Each stage's thresholds live
in CleaningConfig, and the number of quotes surviving each stage is counted, so the build
can report how many quotes every filter removed.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import torch

from hcl.data.canonical import validate
from hcl.pricing import black_vega, implied_vol

SECONDS_PER_YEAR = 365.0 * 86400.0
KEYS = ["quote_date", "expiry_time"]


@dataclass(frozen=True)
class CleaningConfig:
    """Thresholds of every cleaning stage; stored with each build for reproducibility."""

    calendar: str = "XNYS"  # exchange calendar whose sessions are kept
    min_days: float = 7.0  # maturity range, in calendar days
    max_days: float = 365.0
    forward_strikes: int = 10  # strikes nearest the at-the-money point used in the parity fit
    min_forward_strikes: int = 5
    discount_range: tuple[float, float] = (0.80, 1.05)
    max_relative_spread: float = 0.5  # (ask - bid) / mid
    min_price: float = 0.05  # mid prices below one tick carry no volatility information
    k_range: tuple[float, float] = (math.log(0.8), math.log(1.2))  # log-moneyness ln(K/F)
    iv_range: tuple[float, float] = (0.01, 3.0)

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT_CLEANING = CleaningConfig()


def fit_forwards(quotes: pd.DataFrame, config: CleaningConfig) -> pd.DataFrame:
    """Forward F and discount factor D per (quote_date, expiry_time) from put-call parity.

    1. For each expiry, take the strikes quoted on both sides, find the strike where call
       and put mids are closest, and keep the forward_strikes strikes nearest to it.
    2. Fit C - P = D (F - K) on them by least squares; the slope gives a first estimate of
       D. On short expiries this estimate is noisy, because the strikes span little range.
    3. Per day, fit the implied rate r = -ln(D) / T across expiries as a line in T, weighted
       by T so that long expiries, where D is well determined, dominate.
    4. Set D = exp(-r(T) T) from that line and refit F per expiry as the median of
       K + (C - P) / D over the same strikes.
    """
    mids = quotes.assign(mid=0.5 * (quotes["bid"] + quotes["ask"]))
    calls = mids[mids["right"] == "C"][[*KEYS, "T", "strike", "mid"]]
    puts = mids[mids["right"] == "P"][[*KEYS, "strike", "mid"]]
    pairs = calls.merge(puts, on=[*KEYS, "strike"], suffixes=("_c", "_p"))
    pairs["y"] = pairs["mid_c"] - pairs["mid_p"]
    pairs["abs_y"] = pairs["y"].abs()
    atm = pairs.loc[pairs.groupby(KEYS)["abs_y"].idxmin(), [*KEYS, "strike"]]
    pairs = pairs.merge(atm.rename(columns={"strike": "k_star"}), on=KEYS)
    pairs["distance"] = (pairs["strike"] - pairs["k_star"]).abs()
    pairs["rank"] = pairs.groupby(KEYS)["distance"].rank(method="first")
    near = pairs[pairs["rank"] <= config.forward_strikes].assign(
        xx=lambda d: d["strike"] ** 2, xy=lambda d: d["strike"] * d["y"]
    )
    sums = near.groupby(KEYS).agg(
        T=("T", "first"), n=("strike", "size"), sx=("strike", "sum"), sy=("y", "sum"),
        sxx=("xx", "sum"), sxy=("xy", "sum"),
    )  # fmt: skip
    slope = (sums["n"] * sums["sxy"] - sums["sx"] * sums["sy"]) / (
        sums["n"] * sums["sxx"] - sums["sx"] ** 2
    )
    fits = pd.DataFrame({"T": sums["T"], "n_fit": sums["n"], "D_raw": -slope}).reset_index()
    lo, hi = config.discount_range
    fits = fits[(fits["n_fit"] >= config.min_forward_strikes) & fits["D_raw"].between(lo, hi)]
    fits = fits.assign(r=-np.log(fits["D_raw"]) / fits["T"], w=fits["T"])

    def rate_line(day: pd.DataFrame) -> pd.Series:
        w, t, r = day["w"], day["T"], day["r"]
        sw, swt, swtt = w.sum(), (w * t).sum(), (w * t * t).sum()
        swr, swtr = (w * r).sum(), (w * t * r).sum()
        det = sw * swtt - swt**2
        if len(day) < 3 or det <= 1e-12 * sw * swtt:
            return pd.Series({"a": swr / sw, "b": 0.0})
        b = (sw * swtr - swt * swr) / det
        return pd.Series({"a": (swr - b * swt) / sw, "b": b})

    lines = fits.groupby("quote_date")[["w", "T", "r"]].apply(rate_line).reset_index()
    fits = fits.merge(lines, on="quote_date")
    fits["D"] = np.exp(-(fits["a"] + fits["b"] * fits["T"]) * fits["T"])
    near = near.merge(fits[[*KEYS, "D"]], on=KEYS)
    near["F_k"] = near["strike"] + near["y"] / near["D"]
    forwards = near.groupby(KEYS)["F_k"].median().rename("F").reset_index()
    fits = fits.merge(forwards, on=KEYS)
    return fits[(fits["F"] > 0) & np.isfinite(fits["F"])][[*KEYS, "F", "D", "D_raw", "n_fit"]]


def clean(
    canonical: pd.DataFrame, config: CleaningConfig = DEFAULT_CLEANING
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cleaned out-of-the-money quotes with k, T, F, D, mid price, implied vol and vega.

    Returns the cleaned table and, per quote_date, the number of quotes left after each
    stage (one column per stage, in order).
    """
    df = validate(canonical)
    counts: dict[str, pd.Series] = {}

    def stage(name: str, frame: pd.DataFrame) -> pd.DataFrame:
        counts[name] = frame.groupby("quote_date").size()
        return frame

    df = stage("input", df)
    sessions = xcals.get_calendar(config.calendar).sessions
    df = stage(
        "trading_day",
        df[df["quote_date"].isin(sessions.tz_localize(None) if sessions.tz else sessions)],
    )
    T = (df["expiry_time"] - df["quote_time"]).dt.total_seconds() / SECONDS_PER_YEAR
    df = stage(
        "maturity", df.assign(T=T)[(T * 365 >= config.min_days) & (T * 365 <= config.max_days)]
    )
    df = stage("two_sided", df[(df["bid"] > 0) & (df["ask"] > df["bid"])])

    fits = fit_forwards(df, config)
    df = stage("forward_fit", df.merge(fits[KEYS + ["F", "D"]], on=KEYS))
    df = stage(
        "out_of_the_money",
        df[
            ((df["right"] == "P") & (df["strike"] < df["F"]))
            | ((df["right"] == "C") & (df["strike"] >= df["F"]))
        ],
    )
    mid = 0.5 * (df["bid"] + df["ask"])
    df = stage(
        "spread", df.assign(price=mid)[(df["ask"] - df["bid"]) / mid <= config.max_relative_spread]
    )
    df = stage("min_price", df[df["price"] >= config.min_price])
    df = df.assign(k=np.log(df["strike"] / df["F"]))
    df = stage("moneyness", df[df["k"].between(*config.k_range)])
    df = df.assign(is_call=df["right"] == "C")
    df = stage("implied_vol", _with_implied_vol(df, config))
    table = pd.DataFrame(counts).fillna(0).astype("int64")
    table.index.name = "quote_date"
    return df.reset_index(drop=True), table


def _with_implied_vol(df: pd.DataFrame, config: CleaningConfig) -> pd.DataFrame:
    """Black implied volatility and vega on the fitted forward; drops quotes that fail."""
    if df.empty:
        return df.assign(iv=pd.Series(dtype="float64"), vega=pd.Series(dtype="float64"))
    t = {
        c: torch.tensor(df[c].to_numpy(), dtype=torch.float64)
        for c in ("price", "k", "T", "F", "D")
    }
    is_call = torch.tensor(df["is_call"].to_numpy())
    low, high = config.iv_range
    iv = implied_vol(
        t["price"], t["k"], t["T"], t["F"], t["D"], is_call, low=low * 0.5, high=high * 2
    )
    vega = black_vega(t["k"], t["T"], t["F"], t["D"], iv)
    out = df.assign(iv=iv.numpy(), vega=vega.numpy())
    return out[out["iv"].between(low, high)]
