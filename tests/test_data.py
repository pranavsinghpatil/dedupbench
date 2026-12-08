from __future__ import annotations

from collections.abc import Iterator

import pytest

from dedupbench import data


class FakeStream:
    """Stands in for the real FineWeb stream so tests never touch the internet."""

    def __init__(self, rows: list[dict[str, str]]) -> None:
        self.rows = rows
        self.shuffle_args: dict[str, int] = {}

    def shuffle(self, seed: int, buffer_size: int) -> FakeStream:
        self.shuffle_args = {"seed": seed, "buffer_size": buffer_size}
        return self

    def __iter__(self) -> Iterator[dict[str, str]]:
        return iter(self.rows)


def test_stream_fineweb_yields_raw_text_and_stops_at_n(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [{"text": "  HELLO,\tWorld\n\nSecond paragraph  "}, {"text": "\u210cello"}]
    fake = FakeStream(rows)
    monkeypatch.setattr(data, "load_dataset", lambda *args, **kwargs: fake)

    assert list(data.stream_fineweb(1)) == [rows[0]["text"]]


def test_stream_fineweb_shuffles_with_fixed_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeStream([{"text": "a"}])
    monkeypatch.setattr(data, "load_dataset", lambda *args, **kwargs: fake)

    list(data.stream_fineweb(1))

    assert fake.shuffle_args == {"seed": data.SHUFFLE_SEED, "buffer_size": data.SHUFFLE_BUFFER}
