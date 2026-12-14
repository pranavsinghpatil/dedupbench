"""Locality-Sensitive Hashing: find which documents are worth comparing.

Each MinHash signature is cut into ``bands`` chunks of equal length. Documents
whose signatures are identical in at least one chunk land in the same bucket and
become a *candidate pair*. Similar documents are more likely to share a chunk;
the number of bands controls the trade-off between candidate count and misses.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Mapping
from itertools import combinations
from typing import TypeVar

from dedupbench.minhash import MinHasher, Signature
from dedupbench.similarity import jaccard, shingles

Key = TypeVar("Key", bound=Hashable)


def candidate_pairs(signatures: Mapping[Key, Signature], bands: int) -> set[tuple[Key, Key]]:
    """Return every pair of keys whose signatures match exactly in at least one band.

    More bands (shorter chunks) is more lenient: more candidates, fewer missed
    duplicates. Fewer bands (longer chunks) is stricter.
    """
    if bands < 1:
        raise ValueError(f"bands must be at least 1, got {bands}")
    lengths = {len(sig) for sig in signatures.values()}
    if len(lengths) > 1:
        raise ValueError("all signatures must have the same length")
    if not lengths:
        return set()
    length = lengths.pop()
    if length % bands:
        raise ValueError(f"signature length {length} is not divisible by {bands} bands")
    rows = length // bands

    # Bucket key = (band number, that band's exact values). Same key = same bucket.
    buckets: defaultdict[tuple[int, bytes], list[Key]] = defaultdict(list)
    for key, sig in signatures.items():
        for band in range(bands):
            chunk = sig[band * rows : (band + 1) * rows]
            buckets[(band, chunk.tobytes())].append(key)

    pairs: set[tuple[Key, Key]] = set()
    for keys in buckets.values():
        for a, b in combinations(keys, 2):
            pairs.add((a, b))
    return pairs


def find_near_duplicates(
    documents: Mapping[Key, str],
    *,
    threshold: float = 0.5,
    k: int = 3,
    num_perm: int = 128,
    bands: int = 32,
    seed: int = 42,
) -> dict[tuple[Key, Key], float]:
    """Return LSH candidate pairs whose exact shingle Jaccard meets the threshold.

    Empty shingle sets are excluded. Results include exact copies when found.
    LSH can miss pairs that meet the threshold, so the result is not exhaustive.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be between 0 and 1, got {threshold}")
    hasher = MinHasher(num_perm=num_perm, seed=seed)
    pieces: dict[Key, set[str]] = {}
    signatures: dict[Key, Signature] = {}
    for key, text in documents.items():
        document_pieces = shingles(text, k=k)
        if document_pieces:
            pieces[key] = document_pieces
            signatures[key] = hasher.signature(document_pieces)

    matches: dict[tuple[Key, Key], float] = {}
    for left, right in candidate_pairs(signatures, bands=bands):
        score = jaccard(pieces[left], pieces[right])
        if score >= threshold:
            matches[left, right] = score
    return matches
