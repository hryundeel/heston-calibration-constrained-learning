"""Market-data pipeline (task 6.3): adapters, canonical table, cleaning, storage, build."""

import json
import math

import numpy as np
import pandas as pd
import pytest
import torch

from hcl.data import sources
from hcl.data.build import build
from hcl.data.canonical import COLUMNS, validate
from hcl.data.clean import CleaningConfig, clean
from hcl.data.sources.optionsdx import OptionsDX
from hcl.data.store import CleanedStore
from hcl.pricing import black_price

R, Q, S = 0.02, 0.015, 4000.0


def synthetic_canonical(day="2021-07-14", days=(30, 91, 182), spread=0.02) -> pd.DataFrame:
    """Quotes priced by Black's formula from a known forward, discount factor and smile."""
    quote_time = pd.Timestamp(f"{day} 20:00", tz="UTC")
    rows = []
    for d in days:
        T = d * 86400 / (365 * 86400)
        F, D = S * math.exp((R - Q) * T), math.exp(-R * T)
        strikes = np.arange(3000.0, 5001.0, 50.0)
        k = np.log(strikes / F)
        iv = 0.2 - 0.1 * k
        n = len(k)
        T_, F_, D_ = (torch.full((n,), x, dtype=torch.float64) for x in (T, F, D))
        for right in ("C", "P"):
            is_call = torch.full((n,), right == "C")
            price = black_price(torch.tensor(k), T_, F_, D_, torch.tensor(iv), is_call).numpy()
            half = np.maximum(0.05, spread * price) / 2
            rows.append(
                pd.DataFrame(
                    {
                        "quote_date": pd.Timestamp(day),
                        "quote_time": quote_time,
                        "expiry_time": quote_time + pd.Timedelta(days=d),
                        "strike": strikes,
                        "right": right,
                        "bid": price - half,
                        "ask": price + half,
                        "underlying": S,
                    }
                )  # fmt: skip
            )
    return pd.concat(rows, ignore_index=True)


def test_canonical_validation_rejects_bad_tables():
    good = synthetic_canonical()
    assert list(validate(good).columns) == list(COLUMNS)
    with pytest.raises(ValueError):
        validate(good.drop(columns="bid"))
    with pytest.raises(ValueError):
        validate(good.assign(right="X"))
    with pytest.raises(ValueError):
        validate(good.assign(quote_time=good["quote_time"].dt.tz_localize(None)))


def test_cleaning_recovers_forward_discount_and_smile():
    cleaned, counts = clean(synthetic_canonical())
    for _, g in cleaned.groupby("expiry_time"):
        T = g["T"].iloc[0]
        assert g["F"].iloc[0] == pytest.approx(S * math.exp((R - Q) * T), rel=1e-9)
        assert g["D"].iloc[0] == pytest.approx(math.exp(-R * T), rel=1e-9)
    assert np.allclose(cleaned["k"], np.log(cleaned["strike"] / cleaned["F"]))
    assert np.allclose(cleaned["iv"], 0.2 - 0.1 * cleaned["k"], atol=1e-6)
    assert (cleaned["is_call"] == (cleaned["strike"] >= cleaned["F"])).all()
    stages = counts.iloc[0].to_numpy()
    assert (np.diff(stages) <= 0).all() and stages[-1] == len(cleaned)


def test_closed_exchange_days_are_dropped():
    holiday = synthetic_canonical(day="2022-07-04")
    cleaned, counts = clean(pd.concat([synthetic_canonical(), holiday], ignore_index=True))
    assert set(cleaned["quote_date"].dt.date.astype(str)) == {"2021-07-14"}
    assert counts.loc[pd.Timestamp("2022-07-04"), "trading_day"] == 0


def test_short_maturities_and_bad_quotes_are_filtered():
    df = synthetic_canonical(days=(3, 91))
    df.loc[df.index[:5], "bid"] = 0.0
    cleaned, _ = clean(df)
    assert cleaned["T"].min() * 365 >= 7
    wide, _ = clean(synthetic_canonical(spread=1.5))
    assert wide.empty


def test_moneyness_range_comes_from_the_config():
    narrow = CleaningConfig(k_range=(-0.05, 0.05))
    cleaned, _ = clean(synthetic_canonical(), narrow)
    assert cleaned["k"].between(-0.05, 0.05).all()


OPTIONSDX_SAMPLE = (
    "[QUOTE_UNIXTIME], [QUOTE_READTIME], [QUOTE_DATE], [QUOTE_TIME_HOURS], [UNDERLYING_LAST], "
    "[EXPIRE_DATE], [EXPIRE_UNIX], [DTE], [C_DELTA], [C_GAMMA], [C_VEGA], [C_THETA], [C_RHO], "
    "[C_IV], [C_VOLUME], [C_LAST], [C_SIZE], [C_BID], [C_ASK], [STRIKE], [P_BID], [P_ASK], "
    "[P_SIZE], [P_LAST], [P_DELTA], [P_GAMMA], [P_VEGA], [P_THETA], [P_RHO], [P_IV], "
    "[P_VOLUME], [STRIKE_DISTANCE], [STRIKE_DISTANCE_PCT]\n"
    "1262638800, 2010-01-04 16:00, 2010-01-04, 16.000000, 1132.990000, 2010-01-07, 1262898000, "
    "3.000000, 1.000000, 0.000000, 0.000000, 0.000000, 0.000000, , , 0.000000, 101 x 101, "
    "205.990000, 208.990000, 925.000000, 0.000000, 0.060000, 0 x 420, 0.050000, -0.000770, "
    "0.000040, 0.004390, -0.021160, -0.000490, 0.640130, 550.000000, 208.000000, 0.184000\n"
    "1262638800, 2010-01-04 16:00, 2010-01-04, 16.000000, 1132.990000, 2010-01-07, 1262898000, "
    "3.000000, 1.000000, 0.000000, 0.000000, 0.000000, 0.000000, , , 0.000000, 101 x 101, "
    ", 184.000000, 950.000000, 0.000000, 0.100000, 0 x 455, 0.050000, -0.002030, 0.000060, "
    "0.009110, -0.040560, 0.000000, 0.598590, , 183.000000, 0.162000\n"
)


def test_optionsdx_adapter_produces_the_canonical_table(tmp_path):
    path = tmp_path / "spx_eod_201001.txt"
    path.write_text(OPTIONSDX_SAMPLE)
    df = OptionsDX().read(path)
    assert list(df.columns) == list(COLUMNS) and len(df) == 4
    assert sorted(df["right"]) == ["C", "C", "P", "P"]
    assert (df["quote_time"] == pd.Timestamp("2010-01-04 21:00", tz="UTC")).all()
    assert (df["expiry_time"] == pd.Timestamp("2010-01-07 21:00", tz="UTC")).all()
    call_950 = df[(df["right"] == "C") & (df["strike"] == 950.0)].iloc[0]
    assert math.isnan(call_950["bid"]) and call_950["ask"] == 184.0
    assert OptionsDX().files(tmp_path) == [path]


class CsvSource:
    """A minimal custom source: a CSV already close to canonical, needing only renames."""

    name = "csv-example"

    def files(self, root):
        return sorted(root.glob("*.csv"))

    def read(self, path):
        raw = pd.read_csv(path, parse_dates=["date", "observed", "expires"])
        return validate(
            pd.DataFrame(
                {
                    "quote_date": raw["date"],
                    "quote_time": raw["observed"].dt.tz_localize("UTC"),
                    "expiry_time": raw["expires"].dt.tz_localize("UTC"),
                    "strike": raw["K"].astype(float),
                    "right": raw["type"],
                    "bid": raw["b"].astype(float),
                    "ask": raw["a"].astype(float),
                    "underlying": float("nan"),
                }
            )  # fmt: skip
        )


def test_a_new_source_needs_only_an_adapter(tmp_path, monkeypatch):
    df = synthetic_canonical()
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.DataFrame(
        {
            "date": df["quote_date"], "observed": df["quote_time"].dt.tz_localize(None),
            "expires": df["expiry_time"].dt.tz_localize(None), "K": df["strike"],
            "type": df["right"], "b": df["bid"], "a": df["ask"],
        }
    ).to_csv(raw / "quotes.csv", index=False)  # fmt: skip
    monkeypatch.setitem(sources.SOURCES, "csv-example", CsvSource())
    record = build("csv-example", raw, tmp_path / "cleaned")
    store = CleanedStore(tmp_path / "cleaned")
    [day] = store.dates()
    surface = store.load(day)
    assert record["days"] == 1 and record["source"] == "csv-example"
    assert len(record["raw_files"][0]["sha256"]) == 64
    assert len(surface) == record["quotes"] > 0
    assert torch.allclose(surface.iv, 0.2 - 0.1 * surface.k, atol=1e-6)
    stats = pd.read_csv(tmp_path / "cleaned" / "stats.csv")
    assert stats["implied_vol"].sum() == record["quotes"]
    meta = json.loads((tmp_path / "cleaned" / "build.json").read_text())
    assert meta["cleaning"]["min_days"] == 7.0
