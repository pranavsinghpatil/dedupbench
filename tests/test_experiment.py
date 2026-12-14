from __future__ import annotations

from pathlib import Path

import pytest

from dedupbench.experiment import ExperimentConfig, prepare, run, summarise
from dedupbench.reproducibility import RunRecord
from tests.conftest import CONFIG_TEXT, fake_source


@pytest.fixture
def config(tmp_path: Path) -> ExperimentConfig:
    path = tmp_path / "exp.toml"
    path.write_text(CONFIG_TEXT.format(root=tmp_path))
    return ExperimentConfig.load(path)


def test_load_config(config: ExperimentConfig) -> None:
    assert config.seeds == (0, 1)
    assert config.data.pool_size == 60
    assert config.model.width == 8
    assert config.train.tokens == 640
    assert isinstance(config.as_dict()["data_dir"], str)


def test_prepare_run_summarise(config: ExperimentConfig) -> None:
    stats = prepare(config, source=fake_source)
    assert stats["raw"] == 50
    assert stats["exact"] == 49
    for name in ("validation", "raw", "exact", "minhash"):
        assert (config.data_dir / f"{name}.npy").exists()

    record = run(config, "exact", 0, device="cpu")
    assert RunRecord.load(config.runs_dir / "t-exact-seed0.json") == record
    assert record.config["variant"] == "exact"
    run(config, "exact", 1)
    run(config, "raw", 0)

    table = summarise(config.runs_dir)
    assert "| raw | 1 |" in table
    assert "| exact | 2 |" in table
    assert "minhash" not in table


def test_run_rejects_unknown_variant(config: ExperimentConfig) -> None:
    with pytest.raises(ValueError, match="unknown variant"):
        run(config, "bogus", 0)
