"""NumPy hashed tokenizer matching the Phase 1 tiny CPU encoder.

The training tokenizer lives in ``llm_router.training.tokenize`` and returns
PyTorch tensors. Serving must reproduce the same CRC32 buckets without importing
PyTorch, so this module is the inference-side twin of that contract.
"""

from __future__ import annotations

import re
import zlib
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

PAD_ID = 0
UNK_ID = 1
DEFAULT_VOCAB_SIZE = 4096
DEFAULT_MAX_LENGTH = 96

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize_text(text: str) -> list[str]:
    """Lowercase Unicode word tokens. Bulgarian and English share this path."""

    return _TOKEN_RE.findall(text.lower())


def hash_token(token: str, vocab_size: int) -> int:
    """Map a token onto ``[2, vocab_size)`` with a stable CRC32 hash."""

    if vocab_size <= 2:
        raise ValueError("vocab_size must be greater than 2")
    bucket = zlib.crc32(token.encode("utf-8")) % (vocab_size - 2)
    return int(bucket) + 2


def encode_texts(
    texts: Sequence[str],
    *,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    max_length: int = DEFAULT_MAX_LENGTH,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Return padded ``input_ids`` and ``attention_mask`` arrays."""

    if max_length < 1:
        raise ValueError("max_length must be positive")
    batch_ids: list[list[int]] = []
    batch_mask: list[list[int]] = []
    for text in texts:
        tokens = tokenize_text(text)[:max_length]
        ids = [hash_token(token, vocab_size) for token in tokens]
        if not ids:
            ids = [UNK_ID]
        mask = [1] * len(ids)
        pad = max_length - len(ids)
        if pad > 0:
            ids = ids + [PAD_ID] * pad
            mask = mask + [0] * pad
        batch_ids.append(ids)
        batch_mask.append(mask)
    input_ids = np.asarray(batch_ids, dtype=np.int64)
    attention_mask = np.asarray(batch_mask, dtype=np.int64)
    return input_ids, attention_mask
