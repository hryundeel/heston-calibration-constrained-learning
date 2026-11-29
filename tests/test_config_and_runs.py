"""Run configuration and traceability (task 3.3)."""

import subprocess
from dataclasses import replace

import pytest

from hcl.config import Periods, RunConfig, expand_grid, load_config
from hcl.runs import GitState, RunStore, git_state, new_record

TOML = """
family = "set"
size = "m"
lam = 0.5
seed = 3
steps = 100
batch_size = 32
lr = 1e-3
quotes_per_surface = 200
vega_floor = 0.01

[periods]
train = ["2010-01-04", "2018-12-31"]
val = ["2019-01-02", "2019-12-31"]
test = ["2020-01-02", "2023-12-29"]

[prior]
lower = [0.001, 0.1, 0.001, 0.05, -0.99]
upper = [0.5, 10.0, 0.5, 2.0, 0.0]
"""


def config() -> RunConfig:
    return RunConfig.from_dict(
        {
            "family": "mlp", "size": "s", "lam": 0.0, "seed": 0, "steps": 10,
            "batch_size": 4, "lr": 1e-3, "quotes_per_surface": 50, "vega_floor": 0.01,
            "periods": {
                "train": ["2010-01-04", "2010-12-31"],
                "val": ["2011-01-03", "2011-06-30"],
                "test": ["2011-07-01", "2011-12-30"],
            },
        }
    )  # fmt: skip


def test_config_loads_from_toml(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text(TOML)
    cfg = load_config(path)
    assert (cfg.family, cfg.size, cfg.lam, cfg.seed) == ("set", "m", 0.5, 3)
    assert cfg.periods.test == ("2020-01-02", "2023-12-29")
    assert cfg.prior.upper[-1] == 0.0


def test_config_survives_a_dict_round_trip():
    cfg = config()
    assert RunConfig.from_dict(cfg.to_dict()) == cfg


@pytest.mark.parametrize(
    "change", [{"family": "rnn"}, {"size": "xl"}, {"lam": -1.0}, {"steps": 0}, {"lr": 0.0}]
)
def test_invalid_configs_are_rejected(change):
    with pytest.raises(ValueError):
        replace(config(), **change)


def test_overlapping_periods_are_rejected():
    with pytest.raises(ValueError):
        Periods(
            train=("2010-01-01", "2012-01-01"),
            val=("2011-06-01", "2012-06-01"),
            test=("2013-01-01", "2013-06-01"),
        )


def test_grid_expands_every_combination():
    runs = expand_grid(config(), lams=(0.0, 1.0), seeds=(0, 1, 2))
    assert len(runs) == 3 * 3 * 2 * 3
    assert len({(r.family, r.size, r.lam, r.seed) for r in runs}) == len(runs)


def git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "config", "user.email", "test@example.com")
    git(tmp_path, "config", "user.name", "Test")
    (tmp_path / "f.txt").write_text("x")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def test_clean_main_before_preregistration_is_not_reportable(repo):
    state = git_state(repo)
    assert state.branch == "main" and state.clean and not state.preregistered
    assert not state.reportable
    assert len(state.commit) == 40


def test_clean_main_after_preregistration_is_reportable(repo):
    git(repo, "tag", "phase-2")
    assert git_state(repo).reportable


def test_dirty_tree_is_not_reportable(repo):
    git(repo, "tag", "phase-2")
    (repo / "f.txt").write_text("changed")
    assert not git_state(repo).reportable


def test_other_branch_is_not_reportable(repo):
    git(repo, "tag", "phase-2")
    git(repo, "switch", "-q", "-c", "feat/x")
    assert not git_state(repo).reportable


def test_record_round_trips_through_the_store(tmp_path):
    state = GitState(commit="a" * 40, branch="main", clean=True, preregistered=True)
    record = new_record(config(), state)
    assert record.reportable
    record.finish({"iv_rmse": 0.012}, checkpoint="model.pt")
    store = RunStore(tmp_path / "runs")
    store.save(record)
    loaded = store.load(record.run_id)
    assert loaded == record
    assert RunConfig.from_dict(loaded.config) == config()
    [row] = store.index()
    assert row["run_id"] == record.run_id and row["reportable"] == "True"


def test_exploratory_runs_are_marked(tmp_path):
    record = new_record(config(), GitState(commit="b" * 40, branch="feat/x", clean=True))
    assert not record.reportable
