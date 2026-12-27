"""Router classifiers: a tiny CPU net for CI and HuggingFace backbones for GPU."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch
from torch import Tensor, nn

from llm_router.training.tokenize import (
    DEFAULT_MAX_LENGTH,
    DEFAULT_VOCAB_SIZE,
    encode_texts,
)

BackboneMode = Literal["tiny", "hf"]
HF_BACKBONES = (
    "microsoft/deberta-v3-small",
    "answerdotai/ModernBERT-base",
    "xlm-roberta-base",
)


class TinyRouterNet(nn.Module):
    """Hashed-token GRU encoder with masked mean pooling and a binary head.

    Designed to train on CPU in a few seconds and export to ONNX without
    packed-sequence ops. Padding index 0 is ignored by the embedding and by
    the attention mask during pooling.
    """

    def __init__(
        self,
        *,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        embed_dim: int = 64,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.encoder = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        embedded = self.embedding(input_ids)
        encoded, _hidden = self.encoder(embedded)
        mask = attention_mask.unsqueeze(-1).to(dtype=encoded.dtype)
        pooled = (encoded * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        logits = self.head(self.dropout(pooled)).squeeze(-1)
        if not isinstance(logits, Tensor):
            raise TypeError("tiny router head must return a tensor")
        return logits


class HFRouterNet(nn.Module):
    """Thin wrapper around ``AutoModelForSequenceClassification`` (num_labels=1)."""

    def __init__(self, model_name: str, *, max_length: int = 256) -> None:
        super().__init__()
        if model_name not in HF_BACKBONES:
            supported = ", ".join(HF_BACKBONES)
            raise ValueError(f"unsupported HF backbone {model_name!r}; expected one of {supported}")
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - optional extra
            raise ImportError(
                "HuggingFace training requires the hf extra: pip install -e '.[train,hf]'"
            ) from exc

        self.model_name = model_name
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=1,
            problem_type="regression",
        )

    def encode(self, texts: Sequence[str]) -> tuple[Tensor, Tensor]:
        encoded = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return encoded["input_ids"], encoded["attention_mask"]

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits.squeeze(-1)
        if not isinstance(logits, Tensor):
            raise TypeError("HF router must return a logit tensor")
        return logits


class RouterClassifier(nn.Module):
    """Binary router with ``tiny`` (CI / CPU) and ``hf`` (production GPU) modes."""

    def __init__(
        self,
        *,
        mode: BackboneMode = "tiny",
        backbone: str = "tiny",
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        max_length: int = DEFAULT_MAX_LENGTH,
        embed_dim: int = 64,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.backbone = backbone if mode == "hf" else "tiny"
        self.vocab_size = vocab_size
        self.max_length = max_length if mode == "tiny" else max(max_length, 256)
        if mode == "tiny":
            self.network: nn.Module = TinyRouterNet(
                vocab_size=vocab_size,
                embed_dim=embed_dim,
                hidden_dim=hidden_dim,
                dropout=dropout,
            )
        elif mode == "hf":
            self.network = HFRouterNet(backbone, max_length=self.max_length)
        else:
            raise ValueError(f"unknown router mode {mode!r}")

    def encode(self, texts: Sequence[str]) -> tuple[Tensor, Tensor]:
        if self.mode == "tiny":
            return encode_texts(
                texts,
                vocab_size=self.vocab_size,
                max_length=self.max_length,
            )
        hf_network = self.network
        if not isinstance(hf_network, HFRouterNet):
            raise TypeError("hf mode requires HFRouterNet")
        return hf_network.encode(texts)

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        logits = self.network(input_ids, attention_mask)
        if not isinstance(logits, Tensor):
            raise TypeError("router backbone must return a logit tensor")
        return logits

    def predict_logits(self, texts: Sequence[str]) -> Tensor:
        self.eval()
        input_ids, attention_mask = self.encode(texts)
        device = next(self.parameters()).device
        with torch.no_grad():
            logits = self.forward(input_ids.to(device), attention_mask.to(device))
        return logits.detach().cpu()
