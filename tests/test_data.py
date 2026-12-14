from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fsspec.implementations.local import LocalFileSystem

from dedupbench import data


def write_files(root: Path, files: int, rows: int, row_group_size: int) -> str:
    for f in range(files):
        texts = [f"file {f} doc {i}" for i in range(rows)]
        table = pa.table(
            {"text": texts, "url": [f"https://example.com/{f}/{i}" for i in range(rows)]}
        )
        pq.write_table(table, root / f"{f:03d}.parquet", row_group_size=row_group_size)
    return str(root / "*.parquet")


def sample(root: Path, n: int, **kwargs: int) -> list[str]:
    pattern = write_files(root, files=3, rows=40, row_group_size=10)
    return data.sample_fineweb(n, filesystem=LocalFileSystem(), pattern=pattern, **kwargs)


def test_returns_n_distinct_documents_from_several_files(tmp_path: Path) -> None:
    docs = sample(tmp_path, 30, docs_per_row_group=3)
    assert len(docs) == len(set(docs)) == 30
    assert len({doc.split()[1] for doc in docs}) == 3  # all three files contribute


def test_same_seed_same_sample_and_different_seed_differs(tmp_path: Path) -> None:
    first = sample(tmp_path, 25, seed=1)
    assert first == sample(tmp_path, 25, seed=1)
    assert first != sample(tmp_path, 25, seed=2)


def test_takes_at_most_the_limit_per_row_group(tmp_path: Path) -> None:
    docs = sample(tmp_path, 12, docs_per_row_group=1)
    groups = {(doc.split()[1], int(doc.split()[3]) // 10) for doc in docs}
    assert len(groups) == 12


def test_raises_when_not_enough_documents(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="only 120 documents"):
        sample(tmp_path, 121)


def test_raises_when_no_files_match(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        data.sample_fineweb(1, filesystem=LocalFileSystem(), pattern=str(tmp_path / "*.parquet"))


@pytest.mark.parametrize(("n", "per_group"), [(0, 1), (1, 0)])
def test_rejects_bad_arguments(n: int, per_group: int) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        data.sample_fineweb(n, docs_per_row_group=per_group)


def test_peak_memory_is_positive() -> None:
    assert data.peak_memory_gb() > 0
