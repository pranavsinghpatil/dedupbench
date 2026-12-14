"""Milestone 3 experiment: build the variants once, train each one with several seeds.

Three steps, each one CLI command, each one restartable on its own:

1. ``prepare``: download the FineWeb pool, build raw / exact / minhash, train the
   tokenizer, and save token files under ``data_dir``.
2. ``train``: train one model on one variant with one seed; save a RunRecord.
3. ``summarise``: average the RunRecords per variant into a results table.
"""

from __future__ import annotations

import logging
import statistics
import tomllib
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dedupbench.data import stream_fineweb
from dedupbench.model import ModelConfig
from dedupbench.reproducibility import RunRecord
from dedupbench.tokenizer import TokenArray, encode_documents, train_tokenizer
from dedupbench.train import TrainConfig, train
from dedupbench.variants import VARIANTS, build_variants, save_variants

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DataConfig:
    pool_size: int = 60_000
    validation_size: int = 2_000
    threshold: float = 0.5
    vocab_size: int = 8192


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    data_dir: Path
    runs_dir: Path
    seeds: tuple[int, ...] = (0, 1, 2)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def load(cls, path: Path) -> ExperimentConfig:
        """Read a TOML config. Relative paths are resolved from the current directory."""
        raw = tomllib.loads(path.read_text())
        return cls(
            name=raw["name"],
            data_dir=Path(raw["data_dir"]),
            runs_dir=Path(raw["runs_dir"]),
            seeds=tuple(raw.get("seeds", (0, 1, 2))),
            data=DataConfig(**raw.get("data", {})),
            model=ModelConfig(**raw.get("model", {})),
            train=TrainConfig(**raw.get("train", {})),
        )

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["data_dir"] = str(self.data_dir)
        result["runs_dir"] = str(self.runs_dir)
        result["seeds"] = list(self.seeds)
        return result


def prepare(
    config: ExperimentConfig, source: Callable[[int], Iterable[str]] | None = None
) -> dict[str, int]:
    """Build every variant and its token file. Returns the variant statistics.

    ``source(n)`` yields n documents; it defaults to the shuffled FineWeb stream.
    """
    total = config.data.pool_size
    logger.info("Streaming %s FineWeb documents", f"{total:,}")
    documents: list[str] = []
    for text in (source or stream_fineweb)(total):
        documents.append(text)
        if len(documents) % max(1, total // 10) == 0:
            logger.info("Streamed %s/%s documents", f"{len(documents):,}", f"{total:,}")
    logger.info("Building variants: decontamination, exact and near-duplicate removal")
    variants = build_variants(
        documents,
        validation_size=config.data.validation_size,
        threshold=config.data.threshold,
    )
    save_variants(variants, config.data_dir / "text")
    logger.info(
        "Documents kept: raw %d, exact %d, minhash %d",
        variants.stats.raw,
        variants.stats.exact,
        variants.stats.minhash,
    )

    logger.info("Training tokenizer and encoding variants")

    tokenizer = train_tokenizer(variants.train["raw"], config.data.vocab_size)
    tokenizer.save(str(config.data_dir / "tokenizer.json"))
    np.save(config.data_dir / "validation.npy", encode_documents(tokenizer, variants.validation))
    for name in VARIANTS:
        np.save(config.data_dir / f"{name}.npy", encode_documents(tokenizer, variants.train[name]))
    logger.info("Prepared data written to %s", config.data_dir)
    stats: dict[str, int] = asdict(variants.stats)
    return stats


def _load_tokens(path: Path) -> TokenArray:
    tokens: TokenArray = np.load(path)
    return tokens


def run(config: ExperimentConfig, variant: str, seed: int, device: str | None = None) -> RunRecord:
    """Train one model on one variant with one seed and save its RunRecord."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS}")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training %s-%s-seed%d on %s", config.name, variant, seed, device)
    metrics = train(
        _load_tokens(config.data_dir / f"{variant}.npy"),
        _load_tokens(config.data_dir / "validation.npy"),
        model_config=config.model,
        train_config=config.train,
        seed=seed,
        device=device,
    )
    record = RunRecord(
        name=f"{config.name}-{variant}-seed{seed}",
        seed=seed,
        config={**config.as_dict(), "variant": variant, "device": device},
        metrics=metrics,
    )
    record.save(config.runs_dir)
    return record


def _stdev(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def summarise(runs_dir: Path) -> str:
    """Return a Markdown table of validation perplexity, mean ± std over seeds."""
    by_variant: defaultdict[str, list[RunRecord]] = defaultdict(list)
    for path in sorted(runs_dir.glob("*.json")):
        record = RunRecord.load(path)
        by_variant[record.config["variant"]].append(record)
    lines = [
        "| Variant | Seeds | Unique train tokens | Epochs | Val loss | Val perplexity |",
        "|---|---|---|---|---|---|",
    ]
    for variant in [v for v in VARIANTS if v in by_variant]:
        records = by_variant[variant]
        losses = [r.metrics["val_loss"] for r in records]
        ppls = [r.metrics["val_perplexity"] for r in records]
        lines.append(
            f"| {variant} | {len(records)} "
            f"| {records[0].metrics['train_tokens_unique']:,.0f} "
            f"| {records[0].metrics['epochs']:.2f} "
            f"| {statistics.mean(losses):.4f} ± {_stdev(losses):.4f} "
            f"| {statistics.mean(ppls):.2f} ± {_stdev(ppls):.2f} |"
        )
    return "\n".join(lines)
