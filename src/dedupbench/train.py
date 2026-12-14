"""Train a GPT on one data variant and evaluate it on the shared validation set.

Every run is trained on the same number of tokens (``TrainConfig.tokens``) regardless
of the size of its variant, so smaller variants are repeated more often. Model,
optimiser and schedule are identical across variants; only the training data differs.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from dedupbench.model import GPT, ModelConfig
from dedupbench.reproducibility import set_seed
from dedupbench.tokenizer import TokenArray

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainConfig:
    tokens: int = 30_000_000
    batch_size: int = 64
    learning_rate: float = 1e-3
    min_learning_rate: float = 1e-4
    warmup_steps: int = 100
    weight_decay: float = 0.1
    eval_tokens: int = 1_000_000

    def steps(self, context: int) -> int:
        return max(1, self.tokens // (self.batch_size * context))


def learning_rate(step: int, total: int, config: TrainConfig) -> float:
    """Warm up linearly, then decay along a cosine curve down to ``min_learning_rate``."""
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    progress = (step - config.warmup_steps) / max(1, total - config.warmup_steps)
    cosine = 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return config.min_learning_rate + cosine * (config.learning_rate - config.min_learning_rate)


def sample_batch(
    tokens: TokenArray, context: int, batch_size: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pick ``batch_size`` random windows; the target is each window shifted by one token."""
    if len(tokens) <= context:
        raise ValueError(f"need more than {context} tokens, got {len(tokens)}")
    starts = torch.randint(len(tokens) - context, (batch_size,), generator=generator).tolist()
    x = np.stack([tokens[s : s + context] for s in starts]).astype(np.int64)
    y = np.stack([tokens[s + 1 : s + 1 + context] for s in starts]).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


@torch.no_grad()
def evaluate(model: GPT, tokens: TokenArray, max_tokens: int, device: str) -> float:
    """Mean next-token loss over consecutive, non-overlapping validation windows.

    The windows are the same for every run, so losses are directly comparable.
    """
    context = model.config.context
    windows = min((len(tokens) - 1) // context, max(1, max_tokens // context))
    if windows < 1:
        raise ValueError(f"need more than {context} validation tokens, got {len(tokens)}")
    model.eval()
    total = 0.0
    for start in range(0, windows * context, 64 * context):
        stop = min(start + 64 * context, windows * context)
        x = torch.from_numpy(tokens[start:stop].astype(np.int64)).view(-1, context)
        y = torch.from_numpy(tokens[start + 1 : stop + 1].astype(np.int64)).view(-1, context)
        total += model(x.to(device), y.to(device)).item() * x.shape[0]
    model.train()
    return total / windows


def train(
    train_tokens: TokenArray,
    validation_tokens: TokenArray,
    *,
    model_config: ModelConfig,
    train_config: TrainConfig,
    seed: int,
    device: str,
) -> dict[str, float]:
    """Train from scratch and return validation loss, perplexity and run facts."""
    set_seed(seed)  # fixes weight initialisation and batch order
    generator = torch.Generator().manual_seed(seed)
    model = GPT(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_config.learning_rate, weight_decay=train_config.weight_decay
    )
    # Mixed precision on GPU: float16 compute with loss scaling to avoid gradient
    # underflow. Disabled on CPU.
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    steps = train_config.steps(model_config.context)
    started = time.perf_counter()
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, steps, train_config)
        x, y = sample_batch(train_tokens, model_config.context, train_config.batch_size, generator)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            loss = model(x.to(device), y.to(device))
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        if (step + 1) % max(1, steps // 10) == 0:
            logger.info("step %d/%d, train loss %.4f", step + 1, steps, loss.item())

    val_loss = evaluate(model, validation_tokens, train_config.eval_tokens, device)
    seen = steps * train_config.batch_size * model_config.context
    return {
        "val_loss": val_loss,
        "val_perplexity": math.exp(val_loss),
        "final_train_loss": float(loss.item()),
        "parameters": float(model.num_parameters()),
        "steps": float(steps),
        "train_tokens_seen": float(seen),
        "train_tokens_unique": float(len(train_tokens)),
        "epochs": seen / len(train_tokens),
        "seconds": time.perf_counter() - started,
    }
