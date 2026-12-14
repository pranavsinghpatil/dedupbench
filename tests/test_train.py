from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from dedupbench.model import ModelConfig, TinyGPT
from dedupbench.train import TrainConfig, evaluate, learning_rate, sample_batch, train

MODEL = ModelConfig(vocab_size=16, context=8, layers=1, heads=2, width=16)
FAST = TrainConfig(
    tokens=8 * 8 * 60, batch_size=8, learning_rate=1e-2, warmup_steps=5, eval_tokens=64
)


def repeating_tokens(n: int) -> np.ndarray:
    return (np.arange(n) % 16).astype(np.uint16)


def test_learning_rate_warms_up_then_decays() -> None:
    config = TrainConfig(learning_rate=1.0, min_learning_rate=0.1, warmup_steps=10)
    assert learning_rate(0, 100, config) == pytest.approx(0.1)
    assert learning_rate(9, 100, config) == pytest.approx(1.0)
    assert learning_rate(10, 100, config) == pytest.approx(1.0)
    assert learning_rate(100, 100, config) == pytest.approx(0.1)


def test_sample_batch_targets_are_shifted_inputs() -> None:
    tokens = repeating_tokens(100)
    x, y = sample_batch(tokens, 8, 4, torch.Generator().manual_seed(0))
    assert x.shape == y.shape == (4, 8)
    assert torch.equal((x + 1) % 16, y)


def test_sample_batch_needs_enough_tokens() -> None:
    with pytest.raises(ValueError, match="need more"):
        sample_batch(repeating_tokens(8), 8, 1, torch.Generator())


def test_evaluate_needs_enough_tokens() -> None:
    with pytest.raises(ValueError, match="validation tokens"):
        evaluate(TinyGPT(MODEL), repeating_tokens(8), 100, "cpu")


def test_training_learns_a_simple_pattern_and_is_repeatable() -> None:
    tokens = repeating_tokens(2_000)
    first = train(tokens, tokens, model_config=MODEL, train_config=FAST, seed=0, device="cpu")
    again = train(tokens, tokens, model_config=MODEL, train_config=FAST, seed=0, device="cpu")
    assert first["val_loss"] < math.log(16) / 2  # far better than guessing
    assert first["val_perplexity"] == pytest.approx(math.exp(first["val_loss"]))
    assert first["val_loss"] == again["val_loss"]
    assert first["train_tokens_seen"] == 60 * 8 * 8
