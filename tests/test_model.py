from __future__ import annotations

import pytest
import torch

from dedupbench.model import ModelConfig, TinyGPT

CONFIG = ModelConfig(vocab_size=50, context=8, layers=2, heads=2, width=16)


def test_logits_shape_and_loss() -> None:
    torch.manual_seed(0)
    model = TinyGPT(CONFIG)
    tokens = torch.randint(50, (3, 8))
    assert model(tokens).shape == (3, 8, 50)
    loss = model(tokens, tokens)
    # An untrained model guesses roughly uniformly: loss near ln(vocab size).
    assert loss.item() == pytest.approx(torch.log(torch.tensor(50.0)).item(), abs=0.5)


def test_future_tokens_do_not_change_earlier_predictions() -> None:
    torch.manual_seed(0)
    model = TinyGPT(CONFIG).eval()
    a = torch.randint(50, (1, 8))
    b = a.clone()
    b[0, -1] = (a[0, -1] + 1) % 50
    assert torch.allclose(model(a)[0, :-1], model(b)[0, :-1], atol=1e-6)


def test_output_layer_shares_embedding_weights() -> None:
    model = TinyGPT(CONFIG)
    assert model.head.weight is model.token_embedding.weight
    assert model.num_parameters() == sum(p.numel() for p in model.parameters())


def test_rejects_too_long_input() -> None:
    with pytest.raises(ValueError, match="exceeds context"):
        TinyGPT(CONFIG)(torch.zeros(1, 9, dtype=torch.long))


def test_rejects_width_not_divisible_by_heads() -> None:
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(width=10, heads=3)
