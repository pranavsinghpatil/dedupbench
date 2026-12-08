"""Exact duplicate detection: normalise, fingerprint, count."""

from __future__ import annotations

import hashlib
import unicodedata
from collections.abc import Iterable


def normalise(text: str) -> str:
    """Apply Unicode NFKC, lowercase, and collapse whitespace for comparison."""
    normalised = unicodedata.normalize("NFKC", text).lower()
    return " ".join(normalised.split())


def doc_hash(text: str) -> str:
    """Return a fingerprint of the normalised text."""
    return hashlib.sha256(normalise(text).encode("utf-8")).hexdigest()


def count_duplicates(texts: Iterable[str]) -> tuple[int, int]:
    """Return (total documents, unique documents)."""
    seen: set[str] = set()
    total = 0
    for text in texts:
        total += 1
        seen.add(doc_hash(text))
    return total, len(seen)
