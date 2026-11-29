"""Build the cleaned market data from raw provider files.

    uv run python -m hcl.data.build --source optionsdx --raw data/raw/spx --out data/cleaned

Reads every raw file with the source's adapter, cleans it, writes one parquet file per
trading day, and records what was done in build.json (raw-file checksums, cleaning config,
commit) and stats.csv (quotes left after each stage, per day), so the build can be
reproduced and every filter's effect reported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import pandas as pd

from hcl.data.clean import DEFAULT_CLEANING, CleaningConfig, clean
from hcl.data.sources import get_source
from hcl.data.store import CleanedStore
from hcl.runs.record import git_state


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build(
    source_name: str, raw: Path, out: Path, config: CleaningConfig = DEFAULT_CLEANING
) -> dict:
    source = get_source(source_name)
    store = CleanedStore(out)
    files = source.files(raw)
    if not files:
        raise FileNotFoundError(f"no {source_name} files found in {raw}")
    stats_rows = []
    for path in files:
        cleaned, counts = clean(source.read(path), config)
        stats_rows.append(counts)
        for day, quotes in cleaned.groupby("quote_date"):
            store.write_day(day.date(), quotes)
        print(f"{path.name}: {cleaned['quote_date'].nunique()} days, {len(cleaned)} quotes")
    stats = pd.concat(stats_rows).fillna(0).astype("int64").sort_index()
    stats.index = stats.index.date
    stats.index.name = "date"
    store.root.mkdir(parents=True, exist_ok=True)
    stats.to_csv(store.root / "stats.csv")
    try:
        state = git_state()
        commit = {"commit": state.commit, "branch": state.branch, "clean_tree": state.clean}
    except Exception:  # not inside a git checkout
        commit = {"commit": None, "branch": None, "clean_tree": None}
    record = {
        "source": source_name,
        "raw_root": str(raw),
        "raw_files": [
            {"name": p.name, "bytes": p.stat().st_size, "sha256": sha256(p)} for p in files
        ],
        "cleaning": config.to_dict(),
        **commit,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "versions": {
            pkg: metadata.version(pkg) for pkg in ("pandas", "numpy", "torch", "exchange-calendars")
        },
        "days": len(store.dates()),
        "quotes": int(stats["implied_vol"].sum()),
    }
    (store.root / "build.json").write_text(json.dumps(record, indent=2))
    return record


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default="optionsdx")
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/cleaned"))
    args = parser.parse_args(argv)
    record = build(args.source, args.raw, args.out)
    print(f"built {record['days']} days, {record['quotes']} quotes into {args.out}")


if __name__ == "__main__":
    main()
