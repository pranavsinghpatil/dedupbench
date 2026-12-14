"""Sample text documents from FineWeb.

FineWeb is stored as Parquet files, and each file is divided into *row groups*:
blocks of consecutive documents that can be read on their own. The sampler picks
row groups at random from every file of the ``sample-10BT`` subset, reads only the
``text`` column of each, and keeps a random subset of its documents. Memory use is
bounded by one row group at a time, and the same seed always gives the same sample.
"""

from __future__ import annotations

import gc
import logging
import resource
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from fsspec import AbstractFileSystem
from huggingface_hub import HfFileSystem

FINEWEB_FILES = "datasets/HuggingFaceFW/fineweb/sample/10BT/*.parquet"
SAMPLE_SEED = 42
DOCS_PER_ROW_GROUP = 500

logger = logging.getLogger(__name__)


def peak_memory_gb() -> float:
    """Peak resident memory of this process so far, in GB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e9 if sys.platform == "darwin" else peak / 1e6  # bytes on macOS, KB on Linux


def sample_fineweb(
    n: int,
    *,
    seed: int = SAMPLE_SEED,
    docs_per_row_group: int = DOCS_PER_ROW_GROUP,
    filesystem: AbstractFileSystem | None = None,
    pattern: str = FINEWEB_FILES,
) -> list[str]:
    """Return the text of ``n`` FineWeb documents, sampled across all files, in random order.

    Drawing at most ``docs_per_row_group`` documents from each randomly chosen row group
    spreads the sample over many crawl dumps instead of a few consecutive blocks.
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    if docs_per_row_group < 1:
        raise ValueError(f"docs_per_row_group must be at least 1, got {docs_per_row_group}")
    fs = filesystem or HfFileSystem()
    paths = sorted(fs.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"no files match {pattern}")

    row_groups: list[tuple[str, int]] = []
    for path in paths:
        with fs.open(path, "rb") as f:
            count = pq.ParquetFile(f).metadata.num_row_groups
        row_groups.extend((path, i) for i in range(count))
    logger.info("Found %d files with %d row groups", len(paths), len(row_groups))

    rng = np.random.default_rng(seed)
    documents: list[str] = []
    report_every = max(1, n // 10)
    for index in rng.permutation(len(row_groups)):
        path, group = row_groups[index]
        with fs.open(path, "rb") as f:
            texts = pq.ParquetFile(f).read_row_group(group, columns=["text"])["text"].to_pylist()
        take = min(docs_per_row_group, len(texts), n - len(documents))
        documents.extend(texts[i] for i in sorted(rng.choice(len(texts), size=take, replace=False)))
        del texts
        gc.collect()
        pa.default_memory_pool().release_unused()
        if len(documents) // report_every > (len(documents) - take) // report_every:
            logger.info(
                "Sampled %s/%s documents (peak memory %.1f GB)",
                f"{len(documents):,}",
                f"{n:,}",
                peak_memory_gb(),
            )
        if len(documents) == n:
            break
    else:
        raise ValueError(f"only {len(documents)} documents available, {n} requested")

    order = rng.permutation(len(documents))
    return [documents[i] for i in order]
