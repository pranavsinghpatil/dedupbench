"""MinHash: a short fingerprint per document whose matches estimate Jaccard similarity.

Each of ``num_perm`` hash functions acts as one random "lottery draw" over shingles.
A document's signature records, for every draw, the smallest hash value among its
shingles. The fraction of positions where two signatures agree estimates the
Jaccard similarity of the two shingle sets.
"""

from __future__ import annotations

import hashlib

import numpy as np
from numpy.typing import NDArray

# A prime just below 2**31. Keeping every value under it means a * x + b stays
# below 2**63, so the arithmetic never overflows 64-bit integers.
PRIME = (1 << 31) - 1

Signature = NDArray[np.uint64]


def shingle_id(piece: str) -> int:
    """Turn a shingle into a stable number in [0, PRIME)."""
    digest = hashlib.blake2b(piece.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little") % PRIME


class MinHasher:
    """Computes MinHash signatures with ``num_perm`` random hash functions.

    Hash function i is ``h_i(x) = (a[i] * x + b[i]) % PRIME``. Different random
    ``a`` and ``b`` give a different, effectively random ordering of shingles.
    The same ``seed`` always gives the same functions, so signatures are reproducible.
    """

    def __init__(self, num_perm: int = 128, seed: int = 42) -> None:
        if num_perm < 1:
            raise ValueError(f"num_perm must be at least 1, got {num_perm}")
        rng = np.random.default_rng(seed)
        self.num_perm = num_perm
        self.a = rng.integers(1, PRIME, size=num_perm, dtype=np.uint64)
        self.b = rng.integers(0, PRIME, size=num_perm, dtype=np.uint64)

    def signature(self, pieces: set[str]) -> Signature:
        """Return the ``num_perm`` smallest hash values, one per hash function."""
        if not pieces:
            return np.full(self.num_perm, PRIME, dtype=np.uint64)
        ids = np.array([shingle_id(p) for p in pieces], dtype=np.uint64)
        # Row i holds hash function i applied to every shingle: shape (num_perm, len(pieces)).
        hashed = (np.outer(self.a, ids) + self.b[:, None]) % PRIME
        result: Signature = hashed.min(axis=1)
        return result


def estimate_jaccard(sig_a: Signature, sig_b: Signature) -> float:
    """Fraction of positions where two signatures agree."""
    if sig_a.shape != sig_b.shape:
        raise ValueError("signatures must have the same length")
    return float(np.mean(sig_a == sig_b))
