from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest

from dedupbench.reproducibility import RunRecord, current_git_commit, set_seed


def test_set_seed_makes_random_draws_repeat() -> None:
    rng = set_seed(123)
    first = (random.random(), rng.random())
    rng = set_seed(123)
    second = (random.random(), rng.random())
    assert first == second


def test_set_seed_returns_numpy_generator() -> None:
    assert isinstance(set_seed(0), np.random.Generator)


def test_set_seed_rejects_negative_seed() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        set_seed(-1)


def test_run_record_round_trips_through_json(tmp_path: Path) -> None:
    record = RunRecord(
        name="smoke",
        seed=0,
        config={"threshold": 0.8, "num_perm": 128},
        metrics={"val_loss": 3.21},
    )
    path = record.save(tmp_path / "runs")
    assert path.name == "smoke.json"
    assert RunRecord.load(path) == record


def test_current_git_commit_is_none_outside_a_repo(tmp_path: Path) -> None:
    assert current_git_commit(tmp_path) is None
