"""The canonical quote table: the shared state every data source is converted into.

A source adapter (hcl.data.sources) turns a provider's files into this table; everything
after it (cleaning, implied volatilities, storage, the split) is source-agnostic. To use
other data, write an adapter that returns a DataFrame with exactly these columns.

One row per option quote:

| column       | dtype                 | meaning                                              |
|--------------|-----------------------|------------------------------------------------------|
| quote_date   | datetime64[ns]        | exchange-local trading date of the quote             |
| quote_time   | datetime64[ns, UTC]   | time the quote was observed                          |
| expiry_time  | datetime64[ns, UTC]   | time the option expires                              |
| strike       | float64               | strike price                                         |
| right        | str, "C" or "P"       | call or put                                          |
| bid          | float64               | best bid (NaN if absent)                             |
| ask          | float64               | best ask (NaN if absent)                             |
| underlying   | float64               | index level, for diagnostics only (NaN if absent)   |
"""

from __future__ import annotations

import pandas as pd

COLUMNS = ("quote_date", "quote_time", "expiry_time", "strike", "right", "bid", "ask", "underlying")
REQUIRED_NOT_NULL = ("quote_date", "quote_time", "expiry_time", "strike", "right")


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Check a canonical table and return it with columns in canonical order."""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"canonical table is missing columns {missing}")
    for column in ("quote_time", "expiry_time"):
        if not isinstance(df[column].dtype, pd.DatetimeTZDtype) or str(df[column].dt.tz) != "UTC":
            raise ValueError(f"{column} must be a UTC datetime column")
    if not pd.api.types.is_datetime64_dtype(df["quote_date"]):
        raise ValueError("quote_date must be a timezone-naive datetime column")
    for column in ("strike", "bid", "ask", "underlying"):
        if not pd.api.types.is_float_dtype(df[column]):
            raise ValueError(f"{column} must be a float column")
    if not df["right"].isin(["C", "P"]).all():
        raise ValueError("right must be 'C' or 'P'")
    nulls = [c for c in REQUIRED_NOT_NULL if df[c].isna().any()]
    if nulls:
        raise ValueError(f"columns {nulls} must not contain missing values")
    return df.loc[:, list(COLUMNS)]
