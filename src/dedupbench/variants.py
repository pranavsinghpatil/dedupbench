"""Build the three training-data variants compared in Milestone 3.

All variants come from the *same* pool of documents, so the only thing that differs
between them is which documents deduplication removed:

* ``raw``: every training document.
* ``exact``: exact copies removed (first occurrence kept).
* ``minhash``: exact copies removed, then near-copies removed (one page kept per group).

A validation set is split off first. Any training page that is an exact or near duplicate
of a validation page is removed from every variant, which prevents train/validation leakage.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from dedupbench.exact import doc_hash
from dedupbench.lsh import find_near_duplicates

VARIANTS = ("raw", "exact", "minhash")


@dataclass(frozen=True)
class VariantStats:
    """How many documents each step kept or removed."""

    pool: int
    validation: int
    train_before_decontamination: int
    removed_for_leakage: int
    raw: int
    exact: int
    minhash: int
    near_duplicate_pairs: int


@dataclass(frozen=True)
class Variants:
    """A fixed validation set plus the three training variants."""

    validation: list[str]
    train: dict[str, list[str]]
    stats: VariantStats


def _group_leaders(size: int, pairs: Sequence[tuple[int, int]]) -> list[int]:
    """Return, for each index, the smallest index in its connected group.

    Grouping is transitive: if A~B and B~C, all three form one group even when A and C
    are not similar to each other. Keeping each group's leader keeps one page per group.
    """
    leader = list(range(size))

    def find(i: int) -> int:
        while leader[i] != i:
            leader[i] = leader[leader[i]]
            i = leader[i]
        return i

    for a, b in pairs:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            leader[max(root_a, root_b)] = min(root_a, root_b)
    return [find(i) for i in range(size)]


def build_variants(
    documents: Sequence[str],
    *,
    validation_size: int,
    threshold: float,
    k: int = 3,
    num_perm: int = 128,
    bands: int = 32,
    seed: int = 42,
) -> Variants:
    """Split off validation, remove leaked pages, and build raw / exact / minhash."""
    if not 0 < validation_size < len(documents):
        raise ValueError(
            f"validation_size must be between 1 and {len(documents) - 1}, got {validation_size}"
        )
    validation = list(documents[:validation_size])
    pool = list(documents[validation_size:])

    # One near-duplicate search over everything (validation + training) serves both
    # the leakage check and the minhash variant. Keys: ("val", i) or ("train", i).
    keyed = {("val", i): text for i, text in enumerate(validation)}
    keyed |= {("train", i): text for i, text in enumerate(pool)}
    pairs = find_near_duplicates(
        keyed, threshold=threshold, k=k, num_perm=num_perm, bands=bands, seed=seed
    )

    # Leakage: remove training pages that duplicate or near-duplicate a validation page.
    validation_hashes = {doc_hash(text) for text in validation}
    leaked = {i for i, text in enumerate(pool) if doc_hash(text) in validation_hashes}
    for left, right in pairs:
        if {left[0], right[0]} == {"val", "train"}:
            leaked.add(left[1] if left[0] == "train" else right[1])
    clean = [i for i in range(len(pool)) if i not in leaked]

    # Exact: keep the first page with each fingerprint.
    seen: set[str] = set()
    exact: list[int] = []
    for i in clean:
        fingerprint = doc_hash(pool[i])
        if fingerprint not in seen:
            seen.add(fingerprint)
            exact.append(i)

    # MinHash: among exact survivors, keep one page per group of near-copies.
    position = {doc: pos for pos, doc in enumerate(exact)}
    train_pairs = [
        (position[left[1]], position[right[1]])
        for left, right in pairs
        if left[0] == right[0] == "train" and left[1] in position and right[1] in position
    ]
    leaders = _group_leaders(len(exact), train_pairs)
    minhash = [doc for pos, doc in enumerate(exact) if leaders[pos] == pos]

    train = {
        "raw": [pool[i] for i in clean],
        "exact": [pool[i] for i in exact],
        "minhash": [pool[i] for i in minhash],
    }
    stats = VariantStats(
        pool=len(documents),
        validation=len(validation),
        train_before_decontamination=len(pool),
        removed_for_leakage=len(leaked),
        raw=len(train["raw"]),
        exact=len(train["exact"]),
        minhash=len(train["minhash"]),
        near_duplicate_pairs=len(train_pairs),
    )
    return Variants(validation=validation, train=train, stats=stats)


def _write_jsonl(path: Path, texts: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for text in texts:
            f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[str]:
    """Read the texts written by :func:`save_variants`."""
    with path.open(encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


def save_variants(variants: Variants, directory: Path) -> None:
    """Write ``validation.jsonl``, ``<variant>.jsonl`` and ``stats.json``."""
    directory.mkdir(parents=True, exist_ok=True)
    _write_jsonl(directory / "validation.jsonl", variants.validation)
    for name, texts in variants.train.items():
        _write_jsonl(directory / f"{name}.jsonl", texts)
    (directory / "stats.json").write_text(json.dumps(asdict(variants.stats), indent=2) + "\n")
