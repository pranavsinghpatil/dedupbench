"""Tools that make every experiment repeatable and traceable.

Rule 4 of the project is "save every experiment". This module provides the two
pieces that rule depends on:

* ``set_seed`` makes random choices (data shuffles, weight init) repeat exactly.
* ``RunRecord`` writes down what was run, with which settings, on which commit,
  so a result can always be traced back to the code and config that produced it.
"""

from __future__ import annotations

import json
import random
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np


def set_seed(seed: int) -> np.random.Generator:
    """Seed the random number generators and return a NumPy ``Generator``.

    Call this once at the start of each experiment and pass the returned
    generator to any code that needs randomness. Passing it explicitly (instead
    of relying on NumPy's hidden global state) makes it obvious which code is
    random and keeps results repeatable. PyTorch is seeded too when it is
    installed (it arrives in Milestone 3).
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    random.seed(seed)
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        pass
    else:  # pragma: no cover
        torch.manual_seed(seed)
    return np.random.default_rng(seed)


def current_git_commit(repo_dir: Path | None = None) -> str | None:
    """Return the current git commit hash, or ``None`` outside a git checkout."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


@dataclass(frozen=True)
class RunRecord:
    """Everything needed to trace a result back to how it was produced."""

    name: str
    seed: int
    config: dict[str, Any]
    metrics: dict[str, float] = field(default_factory=dict)
    git_commit: str | None = field(default_factory=current_git_commit)
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def save(self, directory: Path) -> Path:
        """Write the record as ``<directory>/<name>.json`` and return the path."""
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.name}.json"
        path.write_text(json.dumps(asdict(self), indent=2, sort_keys=True) + "\n")
        return path

    @classmethod
    def load(cls, path: Path) -> RunRecord:
        """Read a record previously written by :meth:`save`."""
        return cls(**json.loads(path.read_text()))
