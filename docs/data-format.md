# Market data: format, pipeline and reproducibility

This page describes how raw option quotes become the cleaned surfaces the experiment uses, and what someone with data from another provider needs to do to plug it in. The code lives in `src/hcl/data/`. The research choices behind it are in decision records [0005](decisions/0005-comparison-space.md) (comparison space) and [0006](decisions/0006-temporal-split.md) (split).

## Overview

```mermaid
flowchart LR
  raw[raw provider files] -->|source adapter| canonical[canonical quote table]
  canonical -->|clean.py| cleaned[cleaned quotes]
  cleaned -->|store.py| days[(one parquet file per day)]
  days -->|split.py| sets[train / val / test dates]
```

Only the first arrow depends on the data provider. Everything after the canonical table reads canonical columns only, so it is shared by every source.

## 1. Raw data in this thesis

End-of-day quotes of S&P 500 index options (SPX) from optionsDX, January 2010 to December 2023:

```
data/archives/spx/   22 .7z archives as downloaded (yearly to 2021 H1, then quarterly)
data/raw/spx/        168 monthly files spx_eod_YYYYMM.txt, 5.2 GB
```

Each row of a raw file holds one strike of one expiry on one day, with the call and the put side by side. All 168 files share the same 33 columns. `/data/` is ignored by git.

What the build found in these files:

- **3,499 quote dates**, of which 12 fall on days the exchange was closed (nine 2022 holidays, Hurricane Sandy on 2012-10-29 and 10-30, and 2018-12-05); the calendar stage drops them.
- **35 trading days are missing** from the source, including 2022-06-24 and 2022-12-16.
- **8 days, 2010-01-27 to 2010-02-05, have no bid or ask quotes** and lose every quote at the `two_sided` stage.
- The rest, **3,479 days and 8.07 million cleaned quotes**, go into `data/cleaned/`. The density grows over time: a median of about 300 cleaned quotes per day in 2010, about 1,700 in 2016, and about 4,800 in 2023.

## 2. The canonical quote table

Every source adapter returns a pandas DataFrame with exactly these columns, one row per option quote. `hcl.data.canonical.validate` checks it.

| Column | Type | Meaning |
|---|---|---|
| `quote_date` | datetime64, no time zone | Exchange-local trading date of the quote |
| `quote_time` | datetime64, UTC | When the quote was observed |
| `expiry_time` | datetime64, UTC | When the option expires |
| `strike` | float64 | Strike price |
| `right` | `"C"` or `"P"` | Call or put |
| `bid` | float64 | Best bid; NaN if absent |
| `ask` | float64 | Best ask; NaN if absent |
| `underlying` | float64 | Index level, for diagnostics only; NaN if absent |

Time to expiry is computed from `expiry_time − quote_time`, so the adapter does not need to supply it. The spot is never used for pricing: the forward and discount factor are recovered from the options themselves.

## 3. Adding a data source

Write a class with a `name`, a `files(root)` method that lists the raw files in order, and a `read(path)` method that returns the canonical table. Then register it in `hcl.data.sources.SOURCES`.

```python
class MyVendor:
    name = "myvendor"

    def files(self, root):
        return sorted(root.glob("*.csv"))

    def read(self, path):
        raw = pd.read_csv(path, parse_dates=["date", "time", "expiry"])
        return validate(
            pd.DataFrame(
                {
                    "quote_date": raw["date"],
                    "quote_time": raw["time"]
                    .dt.tz_localize("America/New_York")
                    .dt.tz_convert("UTC"),
                    "expiry_time": raw["expiry"]
                    .dt.tz_localize("America/New_York")
                    .dt.tz_convert("UTC"),
                    "strike": raw["strike"].astype(float),
                    "right": raw["cp"].map({"call": "C", "put": "P"}),
                    "bid": raw["bid"].astype(float),
                    "ask": raw["ask"].astype(float),
                    "underlying": raw["spot"].astype(float),
                }
            )
        )
```

`hcl.data.sources.optionsdx` is the reference implementation, and `tests/test_data_pipeline.py` builds cleaned data end to end from a custom CSV source.

## 4. Cleaning

`hcl.data.clean.clean` applies the stages below in order. Every threshold is a field of `CleaningConfig`, and the number of quotes left after each stage is recorded per day.

| Stage | Rule | Default |
|---|---|---|
| `trading_day` | keep sessions of the exchange calendar (drops rows dated on closed days) | `XNYS` |
| `maturity` | time to expiry within a range, in calendar days | 7 to 365 |
| `two_sided` | bid > 0 and ask > bid | |
| `forward_fit` | keep expiries whose forward and discount factor could be fitted (below) | at least 5 strikes |
| `out_of_the_money` | puts with K < F, calls with K ≥ F | |
| `spread` | (ask − bid) / mid at most | 0.5 |
| `min_price` | mid price at least one tick | 0.05 |
| `moneyness` | log-moneyness k = ln(K/F) within | ln 0.8 to ln 1.2 |
| `implied_vol` | Black implied volatility found, within | 0.01 to 3.0 |

**Forward and discount factor.** For every day and expiry:

1. Take the strikes quoted on both sides, find the one where call and put mids are closest, and keep the 10 strikes nearest to it.
2. Fit put–call parity, C − P = D(F − K), by least squares. The slope gives a first estimate of D.
3. On short expiries the strikes span little range, so that estimate is noisy. The implied rate r = −ln(D)/T is therefore fitted per day as a line in T across all expiries, weighted by T.
4. D is set from that line, and F is refitted per expiry as the median of K + (C − P)/D.

No dividend yield or external interest-rate data is needed. On the SPX data the implied rates come out close to zero in 2010 and 2021 and around 3.5–6% in late 2022, and the forwards fall or rise with maturity as dividends and rates imply. The remaining error in D is at most about 0.5% at one-year maturity.

**Implied volatility and vega** are computed from the mid price with Black's formula on the fitted forward, using an exact inversion, never the provider's own implied volatilities. The vega is the market vega used to normalise the training loss (record 0005).

**Known approximation.** Standard monthly SPX options settle on the opening price, weekly ones on the close. The pipeline uses the expiry time the source reports; the difference of a few hours is negligible at the 7-day minimum maturity.

## 5. Output

```
data/cleaned/
  days/YYYY-MM-DD.parquet   cleaned quotes of one trading day
  stats.csv                 quotes left after each stage, per day
  build.json                source, raw-file names, sizes and SHA-256, cleaning config,
                            commit, package versions, totals
```

Each day file has the columns `expiry_time, strike, right, bid, ask, price, k, T, F, D, iv, vega, is_call`. `hcl.data.store.CleanedStore(root).load(day)` returns it as a `QuoteSet`.

## 6. Reproducing the build

```bash
uv run python -m hcl.data.build --source optionsdx --raw data/raw/spx --out data/cleaned
```

`build.json` records the SHA-256 of every raw file and the exact cleaning configuration, so a rebuild can be checked against the original. Changing a threshold means changing `CleaningConfig`, and the new value is recorded with the next build.

## 7. Split

`hcl.data.split.split_dates(dates, periods)` assigns every available day to its period and drops the last 21 trading days of the training and validation periods (record 0006):

| Period | Dates |
|---|---|
| Train | 2010-01-04 to 2018-12-31, minus the last 21 trading days |
| Validation | 2019-01-02 to 2019-12-31, minus the last 21 trading days |
| Test | 2020-01-02 to 2023-12-29 |

The gap is counted in days that actually have data, so missing source days never shrink it. `tests/test_split.py` (task 5.4) checks these rules.

On the cleaned SPX data this gives 2,219 training days (2010-01-04 to 2018-11-28), 226 validation days (2019-01-02 to 2019-11-29) and 992 test days (2020-01-02 to 2023-12-29).
