"""One JSON file per run plus a CSV index, under /runs/ (ignored by git)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from hcl.runs.record import RunRecord

INDEX_COLUMNS = (
    "run_id", "commit", "reportable", "family", "size", "lam", "seed", "finished", "metrics",
)  # fmt: skip


class RunStore:
    def __init__(self, root: str | Path = "runs") -> None:
        self.root = Path(root)

    def path(self, run_id: str) -> Path:
        return self.root / run_id / "record.json"

    def save(self, record: RunRecord) -> Path:
        """Write the record and add (or replace) its row in the index."""
        path = self.path(record.run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(record.to_json())
        rows = [r for r in self.index() if r["run_id"] != record.run_id]
        rows.append(
            {
                "run_id": record.run_id,
                "commit": record.commit,
                "reportable": str(record.reportable),
                "family": record.config["family"],
                "size": record.config["size"],
                "lam": str(record.config["lam"]),
                "seed": str(record.config["seed"]),
                "finished": record.finished or "",
                "metrics": json.dumps(record.metrics, sort_keys=True),
            }
        )
        with open(self.root / "index.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=INDEX_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def load(self, run_id: str) -> RunRecord:
        return RunRecord.from_json(self.path(run_id).read_text())

    def index(self) -> list[dict[str, str]]:
        path = self.root / "index.csv"
        if not path.exists():
            return []
        with open(path, newline="") as f:
            return list(csv.DictReader(f))
