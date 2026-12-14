from __future__ import annotations

import pytest

from dedupbench.similarity import jaccard, shingles


def test_shingles_slide_a_k_word_window() -> None:
    assert shingles("I love deep learning", k=2) == {"i love", "love deep", "deep learning"}


def test_shingles_ignore_case_and_spacing() -> None:
    assert shingles("The  CAT sat", k=2) == shingles("the cat sat", k=2)


def test_short_text_becomes_one_shingle() -> None:
    assert shingles("hello world", k=5) == {"hello world"}


def test_empty_text_has_no_shingles() -> None:
    assert shingles("", k=3) == set()


def test_shingles_reject_k_below_one() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        shingles("text", k=0)


def test_jaccard_matches_hand_calculation() -> None:
    a = shingles("I love deep learning", k=2)
    b = shingles("I love machine learning", k=2)
    assert jaccard(a, b) == pytest.approx(1 / 5)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ({"x", "y"}, {"x", "y"}, 1.0),
        ({"x"}, {"y"}, 0.0),
        (set(), set(), 1.0),
        ({"x"}, set(), 0.0),
    ],
)
def test_jaccard_edge_cases(a: set[str], b: set[str], expected: float) -> None:
    assert jaccard(a, b) == expected
