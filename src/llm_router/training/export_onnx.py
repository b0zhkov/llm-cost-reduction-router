"""ONNX export and PyTorch vs ONNX Runtime numerical parity checks."""

from __future__ import annotations

import json
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from llm_router.training.model import RouterClassifier

DEFAULT_OPSET = 18
PARITY_ATOL = 1e-4


def export_router_onnx(
    model: RouterClassifier,
    output_path: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
    opset_version: int = DEFAULT_OPSET,
    sample_texts: Sequence[str] | None = None,
) -> tuple[Path, Path]:
    """Export the tiny router to ONNX with dynamic batch and sequence axes."""

    if model.mode != "tiny":
        raise ValueError("Phase 1 ONNX export currently supports the tiny CPU backbone")

    model = model.cpu().eval()
    onnx_path = Path(output_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    texts = list(sample_texts) if sample_texts else ["short local rewrite", "prove the theorem"]
    input_ids, attention_mask = model.encode(texts)

    batch = torch.export.Dim("batch", min=1)
    sequence = torch.export.Dim("sequence", min=1)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        torch.onnx.export(
            model,
            (input_ids, attention_mask),
            str(onnx_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_shapes={
                "input_ids": {0: batch, 1: sequence},
                "attention_mask": {0: batch, 1: sequence},
            },
            opset_version=opset_version,
            dynamo=True,
        )

    metadata_path = onnx_path.with_name("router_metadata.json")
    payload = {
        "temperature": 1.0,
        "optimal_tau": 0.65,
        "threshold": 0.65,
        "quality_retention_target": 0.95,
        "vocab_size": model.vocab_size,
        "max_length": model.max_length,
        "backbone": model.backbone,
        "router_version": "tiny-router-v1",
        "ece_before": None,
        "ece_after": None,
        "opset_version": opset_version,
    }
    if metadata:
        payload.update(metadata)
    metadata_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return onnx_path, metadata_path


def verify_onnx_parity(
    pytorch_model: RouterClassifier,
    onnx_path: str | Path,
    sample_inputs: Sequence[str] | tuple[Tensor, Tensor],
    *,
    atol: float = PARITY_ATOL,
) -> float:
    """Assert ``max_abs_diff < atol`` between PyTorch logits and ONNX Runtime."""

    try:
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover
        raise ImportError("ONNX parity checks require onnxruntime") from exc

    pytorch_model = pytorch_model.cpu().eval()
    if isinstance(sample_inputs, tuple):
        input_ids, attention_mask = sample_inputs
    else:
        input_ids, attention_mask = pytorch_model.encode(list(sample_inputs))

    with torch.no_grad():
        torch_logits = pytorch_model(input_ids, attention_mask).detach().cpu().numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_outputs = session.run(
        ["logits"],
        {
            "input_ids": input_ids.detach().cpu().numpy().astype(np.int64),
            "attention_mask": attention_mask.detach().cpu().numpy().astype(np.int64),
        },
    )
    onnx_logits = np.asarray(ort_outputs[0], dtype=np.float32).reshape(-1)
    torch_flat = np.asarray(torch_logits, dtype=np.float32).reshape(-1)
    max_abs_diff = float(np.max(np.abs(torch_flat - onnx_logits)))
    if max_abs_diff >= atol:
        raise AssertionError(f"ONNX parity failed: max_abs_diff={max_abs_diff:.6g} >= {atol}")
    return max_abs_diff
