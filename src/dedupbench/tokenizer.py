"""Turn text into the integer token ids a language model reads.

A byte-level BPE tokenizer starts from single bytes and repeatedly merges the most
frequent neighbouring pair into a new token, until it has ``vocab_size`` tokens.
It is trained once, on the ``raw`` training text, and then shared by every variant,
so all models read text in exactly the same way.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

END_OF_TEXT = "<|endoftext|>"
TokenArray = NDArray[np.uint16]


def train_tokenizer(texts: Iterable[str], vocab_size: int) -> Tokenizer:
    """Learn a byte-level BPE vocabulary of ``vocab_size`` tokens from ``texts``."""
    if not 256 < vocab_size <= 65_536:
        raise ValueError(f"vocab_size must be in (256, 65536], got {vocab_size}")
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[END_OF_TEXT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    return tokenizer


def encode_documents(tokenizer: Tokenizer, texts: Sequence[str]) -> TokenArray:
    """Encode documents into one long token stream, each followed by END_OF_TEXT.

    The separator tells the model where one page stops and the next begins.
    ``uint16`` halves memory compared with ``int32`` and fits any vocab up to 65,536.
    """
    eot = tokenizer.token_to_id(END_OF_TEXT)
    if eot is None:
        raise ValueError(f"tokenizer has no {END_OF_TEXT} token")
    ids: list[int] = []
    for encoding in tokenizer.encode_batch(list(texts)):
        ids.extend(encoding.ids)
        ids.append(eot)
    return np.array(ids, dtype=np.uint16)
