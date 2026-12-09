"""Exact similarity between documents: shingles and Jaccard."""

from __future__ import annotations

from dedupbench.exact import normalise


def shingles(text: str, k: int = 5) -> set[str]:
    """Return the set of k-word pieces of the normalised text."""
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    words = normalise(text).split()
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    """Return shared pieces divided by all distinct pieces (len(a & b) / len(a | b))."""
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)
