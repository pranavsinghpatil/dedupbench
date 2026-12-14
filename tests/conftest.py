"""Shared test helpers."""

from __future__ import annotations

CONFIG_TEXT = """
name = "t"
data_dir = "{root}/data"
runs_dir = "{root}/runs"
seeds = [0, 1]

[data]
pool_size = 60
validation_size = 10
threshold = 0.5
vocab_size = 300

[model]
vocab_size = 300
context = 8
layers = 1
heads = 1
width = 8

[train]
tokens = 640
batch_size = 8
warmup_steps = 2
eval_tokens = 64
"""


def fake_source(n: int) -> list[str]:
    pages = [f"page number {i} is about subject {i % 7} and also thing {i * 3}" for i in range(n)]
    pages[-1] = pages[-2]  # one exact copy
    return pages
