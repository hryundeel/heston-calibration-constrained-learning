"""Adapter for optionsDX end-of-day SPX files (spx_eod_YYYYMM.txt).

Each row of an optionsDX file holds one strike of one expiry on one day, with the call and
the put side by side; headers look like " [QUOTE_DATE]". Blank fields mean missing.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from hcl.data.canonical import validate

NUMERIC = (
    "QUOTE_UNIXTIME",
    "EXPIRE_UNIX",
    "STRIKE",
    "UNDERLYING_LAST",
    "C_BID",
    "C_ASK",
    "P_BID",
    "P_ASK",
)


class OptionsDX:
    name = "optionsdx"

    def files(self, root: Path) -> list[Path]:
        return sorted(Path(root).glob("spx_eod_[0-9][0-9][0-9][0-9][0-9][0-9].txt"))

    def read(self, path: Path) -> pd.DataFrame:
        raw = pd.read_csv(path, skipinitialspace=True, low_memory=False)
        raw.columns = [c.strip().strip("[]") for c in raw.columns]
        for column in NUMERIC:
            raw[column] = pd.to_numeric(raw[column], errors="coerce")
        raw = raw.dropna(subset=["QUOTE_UNIXTIME", "EXPIRE_UNIX", "STRIKE"])
        common = pd.DataFrame(
            {
                "quote_date": pd.to_datetime(raw["QUOTE_DATE"].astype(str).str.strip()),
                "quote_time": pd.to_datetime(
                    raw["QUOTE_UNIXTIME"].astype("int64"), unit="s", utc=True
                ),
                "expiry_time": pd.to_datetime(
                    raw["EXPIRE_UNIX"].astype("int64"), unit="s", utc=True
                ),
                "strike": raw["STRIKE"].astype("float64"),
                "underlying": raw["UNDERLYING_LAST"].astype("float64"),
            }
        )
        calls = common.assign(
            right="C", bid=raw["C_BID"].astype("float64"), ask=raw["C_ASK"].astype("float64")
        )
        puts = common.assign(
            right="P", bid=raw["P_BID"].astype("float64"), ask=raw["P_ASK"].astype("float64")
        )
        return validate(pd.concat([calls, puts], ignore_index=True))
