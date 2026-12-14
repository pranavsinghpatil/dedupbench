from __future__ import annotations

import numpy as np
import pytest

from dedupbench.minhash import PRIME, MinHasher, estimate_jaccard, shingle_id
from dedupbench.similarity import jaccard, shingles


def test_shingle_id_is_stable_and_in_range() -> None:
    assert shingle_id("deep learning") == shingle_id("deep learning")
    assert 0 <= shingle_id("deep learning") < PRIME


def test_signature_has_one_value_per_hash_function() -> None:
    assert MinHasher(num_perm=64).signature({"a b", "b c"}).shape == (64,)


def test_same_seed_gives_same_signature() -> None:
    pieces = shingles("the quick brown fox jumps over the lazy dog", k=3)
    assert np.array_equal(MinHasher(seed=1).signature(pieces), MinHasher(seed=1).signature(pieces))


def test_identical_documents_estimate_one() -> None:
    hasher = MinHasher()
    pieces = shingles("the quick brown fox jumps over the lazy dog", k=3)
    assert estimate_jaccard(hasher.signature(pieces), hasher.signature(pieces)) == 1.0


def test_estimate_is_close_to_true_jaccard() -> None:
    # 100 shared pieces, 100 unique to each side: true Jaccard = 100 / 300.
    shared = {f"shared {i}" for i in range(100)}
    a = shared | {f"only a {i}" for i in range(100)}
    b = shared | {f"only b {i}" for i in range(100)}
    hasher = MinHasher(num_perm=512)
    estimate = estimate_jaccard(hasher.signature(a), hasher.signature(b))
    assert estimate == pytest.approx(jaccard(a, b), abs=0.07)


def test_empty_documents_match_each_other() -> None:
    hasher = MinHasher()
    assert estimate_jaccard(hasher.signature(set()), hasher.signature(set())) == 1.0


def test_rejects_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        MinHasher(num_perm=0)
    with pytest.raises(ValueError, match="same length"):
        estimate_jaccard(np.zeros(2, dtype=np.uint64), np.zeros(3, dtype=np.uint64))
