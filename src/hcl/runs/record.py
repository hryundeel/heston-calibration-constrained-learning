"""Run records (task 3.3): what produced a number, so it can be traced and repeated."""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hcl.config import RunConfig

PREREGISTRATION_TAG = "phase-2"


@dataclass(frozen=True)
class GitState:
    commit: str
    branch: str
    clean: bool
    preregistered: bool = False

    @property
    def reportable(self) -> bool:
        """Only runs from a clean tree on main, after the protocol is frozen, may feed the
        thesis. The README forbids reportable runs before the phase-2 tag exists."""
        return self.clean and self.branch == "main" and self.preregistered


def git_state(repo: str | Path = ".") -> GitState:
    """Commit, branch and cleanliness of the working tree at repo."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip()

    return GitState(
        commit=git("rev-parse", "HEAD"),
        branch=git("rev-parse", "--abbrev-ref", "HEAD"),
        clean=git("status", "--porcelain") == "",
        preregistered=git("tag", "--list", PREREGISTRATION_TAG) == PREREGISTRATION_TAG,
    )


@dataclass
class RunRecord:
    """Everything needed to trace a reported number back to how it was produced."""

    run_id: str
    commit: str
    branch: str
    clean_tree: bool
    reportable: bool
    config: dict[str, Any]
    started: str
    finished: str | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    checkpoint: str | None = None

    def finish(self, metrics: dict[str, float], checkpoint: str | None = None) -> None:
        self.metrics = dict(metrics)
        self.checkpoint = checkpoint
        self.finished = datetime.now(UTC).isoformat(timespec="seconds")

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> RunRecord:
        return cls(**json.loads(text))


def _run_id(config: RunConfig, started: datetime) -> str:
    digest = hashlib.sha1(json.dumps(config.to_dict(), sort_keys=True).encode()).hexdigest()
    stamp = started.strftime("%Y%m%dT%H%M%S")
    return f"{stamp}-{config.family}-{config.size}-lam{config.lam:g}-seed{config.seed}-{digest[:6]}"


def new_record(config: RunConfig, state: GitState | None = None) -> RunRecord:
    """A record for a run about to start. Runs off main or from a dirty tree are exploratory."""
    state = state or git_state()
    started = datetime.now(UTC)
    return RunRecord(
        run_id=_run_id(config, started),
        commit=state.commit,
        branch=state.branch,
        clean_tree=state.clean,
        reportable=state.reportable,
        config=config.to_dict(),
        started=started.isoformat(timespec="seconds"),
    )
