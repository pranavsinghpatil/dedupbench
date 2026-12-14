from __future__ import annotations

import numpy as np
import pytest

from dedupbench.lsh import candidate_pairs, find_near_duplicates
from dedupbench.minhash import MinHasher
from dedupbench.similarity import shingles


def sig(*values: int) -> np.ndarray:
    return np.array(values, dtype=np.uint64)


def test_pair_sharing_one_band_is_a_candidate() -> None:
    # The worked example from the notes: A and B share band 2 only.
    signatures = {"A": sig(0, 1, 7, 3), "B": sig(5, 1, 7, 3), "C": sig(8, 2, 6, 4)}
    assert candidate_pairs(signatures, bands=2) == {("A", "B")}


def test_pair_sharing_no_band_is_skipped() -> None:
    assert candidate_pairs({"A": sig(1, 2), "B": sig(1, 3)}, bands=1) == set()


def test_same_values_in_different_bands_do_not_match() -> None:
    # (1, 2) appears in band 0 for A but band 1 for B: not the same bucket.
    assert candidate_pairs({"A": sig(1, 2, 9, 9), "B": sig(8, 8, 1, 2)}, bands=2) == set()


def test_finds_near_duplicates_and_skips_unrelated_text() -> None:
    texts = {
        "a": "the quick brown fox jumps over the lazy dog near the river bank today",
        "b": "the quick brown fox jumps over the lazy dog near the river bank tonight",
        "c": "my grandmother bakes the best apple pie in the whole small town",
    }
    hasher = MinHasher(num_perm=128)
    signatures = {k: hasher.signature(shingles(t, k=3)) for k, t in texts.items()}
    assert candidate_pairs(signatures, bands=32) == {("a", "b")}


def test_empty_input_gives_no_pairs() -> None:
    assert candidate_pairs({}, bands=4) == set()


def test_find_near_duplicates_verifies_candidates_with_exact_jaccard() -> None:
    documents = {"a": "one two three", "b": "one two four", "blank": "  ", "empty": ""}
    assert find_near_duplicates(documents, k=1, threshold=0.5) == {("a", "b"): 0.5}
    assert find_near_duplicates(documents, k=1, threshold=0.6) == {}


@pytest.mark.parametrize(
    ("signatures", "bands", "message"),
    [
        ({"A": sig(1, 2)}, 0, "at least 1"),
        ({"A": sig(1, 2, 3)}, 2, "not divisible"),
        ({"A": sig(1, 2), "B": sig(1, 2, 3, 4)}, 2, "same length"),
    ],
)
def test_rejects_invalid_input(signatures: dict[str, np.ndarray], bands: int, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        candidate_pairs(signatures, bands)


@pytest.mark.parametrize("threshold", [-0.1, 1.1])
def test_find_near_duplicates_rejects_bad_threshold(threshold: float) -> None:
    with pytest.raises(ValueError, match="threshold"):
        find_near_duplicates({0: "a b c"}, threshold=threshold)
