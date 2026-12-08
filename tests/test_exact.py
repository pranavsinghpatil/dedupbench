from __future__ import annotations

import pytest

from dedupbench.exact import count_duplicates, doc_hash, normalise


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("  Hello,\tWORLD!\n", "hello, world!"),
        ("\uff26\uff4f\uff4f  \uff22\uff21\uff32", "foo bar"),
        ("One\u00a0  Two", "one two"),
        ("\u210cello", "hello"),
        ("", ""),
    ],
)
def test_normalise(text: str, expected: str) -> None:
    assert normalise(text) == expected


def test_doc_hash_matches_for_texts_that_normalise_the_same() -> None:
    assert doc_hash("Hello  World") == doc_hash("hello world")


def test_doc_hash_differs_for_different_texts() -> None:
    assert doc_hash("hello world") != doc_hash("hello there")


def test_count_duplicates_returns_total_and_unique() -> None:
    assert count_duplicates(["Hello  World", "hello world", "other"]) == (3, 2)


def test_count_duplicates_on_empty_input() -> None:
    assert count_duplicates([]) == (0, 0)
