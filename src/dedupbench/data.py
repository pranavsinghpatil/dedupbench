"""Load text documents from FineWeb."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import islice

from datasets import load_dataset

FINEWEB_REPO = "HuggingFaceFW/fineweb"
FINEWEB_SUBSET = "sample-10BT"
SHUFFLE_SEED = 42
SHUFFLE_BUFFER = 10_000


def stream_fineweb(n: int) -> Iterator[str]:
    """Yield the raw text of n FineWeb documents, one at a time.

    Documents are shuffled across the dataset's files with a fixed seed, so the
    sample spans many crawl dumps and is the same on every run.
    """
    dataset = load_dataset(FINEWEB_REPO, name=FINEWEB_SUBSET, split="train", streaming=True)
    dataset = dataset.shuffle(seed=SHUFFLE_SEED, buffer_size=SHUFFLE_BUFFER)
    for row in islice(dataset, n):
        yield row["text"]
