"""Deterministic hashed tokenizer used by the tiny CPU router."""

from __future__ import annotations

import re
import zlib
from collections.abc import Sequence

import torch
from torch import Tensor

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
) -> tuple[Tensor, Tensor]:
    """Return padded ``input_ids`` and ``attention_mask`` tensors."""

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
    input_ids = torch.tensor(batch_ids, dtype=torch.long)
    attention_mask = torch.tensor(batch_mask, dtype=torch.long)
    return input_ids, attention_mask
