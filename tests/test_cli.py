from __future__ import annotations

from pathlib import Path

import pytest

from dedupbench import __version__, experiment
from dedupbench.cli import main
from tests.conftest import CONFIG_TEXT, fake_source


def test_version_flag_prints_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_no_arguments_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "usage: dedupbench" in capsys.readouterr().out


def test_full_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "exp.toml"
    config.write_text(CONFIG_TEXT.format(root=tmp_path))
    monkeypatch.setattr(experiment, "sample_fineweb", fake_source)
    args = ["--config", str(config)]

    assert main(["prepare", *args]) == 0
    assert '"exact": 49' in capsys.readouterr().out

    assert main(["train", *args, "--variant", "raw", "--seed", "0", "--device", "cpu"]) == 0
    assert "t-raw-seed0: val perplexity" in capsys.readouterr().out

    assert main(["train", *args, "--all"]) == 0
    out = capsys.readouterr().out
    assert "t-raw-seed0: already complete, skipping" in out
    assert "t-minhash-seed1: val perplexity" in out

    assert main(["summarise", *args]) == 0
    assert "| minhash | 2 |" in capsys.readouterr().out


def test_train_needs_variant_and_seed(tmp_path: Path) -> None:
    config = tmp_path / "exp.toml"
    config.write_text(CONFIG_TEXT.format(root=tmp_path))
    with pytest.raises(SystemExit):
        main(["train", "--config", str(config), "--variant", "raw"])
