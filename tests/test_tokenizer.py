from __future__ import annotations

import numpy as np
import pytest
from tokenizers import Tokenizer, models

from dedupbench.tokenizer import END_OF_TEXT, encode_documents, train_tokenizer

TEXTS = ["the cat sat on the mat", "the dog sat on the log", "a cat and a dog"] * 20


def test_round_trip_and_separator() -> None:
    tokenizer = train_tokenizer(TEXTS, vocab_size=300)
    tokens = encode_documents(tokenizer, ["the cat", "a dog"])
    assert tokens.dtype == np.uint16
    eot = tokenizer.token_to_id(END_OF_TEXT)
    assert tokens[-1] == eot
    assert tokenizer.decode(tokens.tolist(), skip_special_tokens=False) == (
        f"the cat{END_OF_TEXT}a dog{END_OF_TEXT}"
    )


def test_unseen_characters_still_encode() -> None:
    tokenizer = train_tokenizer(TEXTS, vocab_size=300)
    tokens = encode_documents(tokenizer, ["Ünïcode ✓"])
    assert tokenizer.decode(tokens[:-1].tolist()) == "Ünïcode ✓"


@pytest.mark.parametrize("size", [256, 70_000])
def test_rejects_bad_vocab_size(size: int) -> None:
    with pytest.raises(ValueError, match="vocab_size"):
        train_tokenizer(TEXTS, vocab_size=size)


def test_requires_end_of_text_token() -> None:
    with pytest.raises(ValueError, match="endoftext"):
        encode_documents(Tokenizer(models.BPE()), ["x"])
