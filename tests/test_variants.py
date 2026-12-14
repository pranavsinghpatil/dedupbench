from __future__ import annotations

from pathlib import Path

import pytest

from dedupbench.variants import _group_leaders, build_variants, read_jsonl, save_variants

ARTICLE = "the quick brown fox jumps over the lazy dog near the quiet river bank today"


def unique(i: int) -> str:
    return f"page {i} talks about topic {i * 7} with words alpha{i} beta{i} gamma{i} delta{i}"


def test_group_leaders_joins_chains() -> None:
    # 0~1 and 1~2 make one group even though 0 and 2 were never paired.
    assert _group_leaders(4, [(1, 2), (0, 1)]) == [0, 0, 0, 3]


def test_group_leaders_handles_pairs_already_joined() -> None:
    assert _group_leaders(3, [(0, 1), (1, 2), (0, 2)]) == [0, 0, 0]


def test_build_variants_removes_exact_then_near_copies() -> None:
    near = ARTICLE + " extra"
    docs = [unique(100), ARTICLE, unique(1), ARTICLE, near, unique(2)]
    variants = build_variants(docs, validation_size=1, threshold=0.7)
    assert variants.validation == [unique(100)]
    assert variants.train["raw"] == docs[1:]
    assert variants.train["exact"] == [ARTICLE, unique(1), near, unique(2)]
    assert variants.train["minhash"] == [ARTICLE, unique(1), unique(2)]
    assert variants.stats.near_duplicate_pairs == 1
    assert variants.stats.removed_for_leakage == 0


def test_build_variants_drops_training_copies_of_validation_pages() -> None:
    docs = [ARTICLE, unique(1), ARTICLE.upper(), ARTICLE + " extra", unique(2)]
    variants = build_variants(docs, validation_size=1, threshold=0.7)
    assert variants.stats.removed_for_leakage == 2
    for name in ("raw", "exact", "minhash"):
        assert variants.train[name] == [unique(1), unique(2)]


def test_build_variants_keeps_empty_pages_in_exact_logic() -> None:
    variants = build_variants([unique(0), "", "", unique(1)], validation_size=1, threshold=0.7)
    assert variants.train["raw"] == ["", "", unique(1)]
    assert variants.train["exact"] == ["", unique(1)]
    assert variants.train["minhash"] == ["", unique(1)]


@pytest.mark.parametrize("size", [0, 3])
def test_build_variants_rejects_bad_validation_size(size: int) -> None:
    with pytest.raises(ValueError, match="validation_size"):
        build_variants(["a", "b", "c"], validation_size=size, threshold=0.5)


def test_save_and_read_variants(tmp_path: Path) -> None:
    variants = build_variants(
        [unique(0), ARTICLE, "héllo\nworld"], validation_size=1, threshold=0.7
    )
    save_variants(variants, tmp_path)
    assert read_jsonl(tmp_path / "validation.jsonl") == [unique(0)]
    assert read_jsonl(tmp_path / "minhash.jsonl") == [ARTICLE, "héllo\nworld"]
    assert (tmp_path / "stats.json").exists()
