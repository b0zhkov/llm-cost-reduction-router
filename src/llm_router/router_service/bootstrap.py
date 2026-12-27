"""Locate or materialize a tiny ONNX router bundle for local and CI boots."""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger("llm_router.router_service")

ONNX_NAME = "router.onnx"
METADATA_NAME = "router_metadata.json"


def artifact_paths(model_dir: Path) -> tuple[Path, Path]:
    return model_dir / ONNX_NAME, model_dir / METADATA_NAME


def artifacts_exist(onnx_path: Path, metadata_path: Path) -> bool:
    return onnx_path.is_file() and metadata_path.is_file()


def ensure_artifacts(
    *,
    onnx_path: Path,
    metadata_path: Path,
    auto_bootstrap: bool,
    epochs: int = 12,
    seed: int = 13,
) -> tuple[Path, Path]:
    """Return existing artifacts, or train/export a tiny bundle when allowed."""

    if artifacts_exist(onnx_path, metadata_path):
        return onnx_path, metadata_path
    if not auto_bootstrap:
        raise FileNotFoundError(
            f"ONNX router artifacts not found at {onnx_path} and {metadata_path}. "
            "Mount a Phase 1 export or set ROUTER_AUTO_BOOTSTRAP=true."
        )
    output_dir = onnx_path.parent
    logger.warning(
        "ROUTER_AUTO_BOOTSTRAP=true and no artifact at %s; training the tiny CPU bundle",
        output_dir,
    )
    bootstrap_tiny_bundle(output_dir, epochs=epochs, seed=seed)
    if not artifacts_exist(onnx_path, metadata_path):
        raise FileNotFoundError(f"bootstrap finished without writing {onnx_path}")
    return onnx_path, metadata_path


def bootstrap_tiny_bundle(
    output_dir: Path,
    *,
    epochs: int = 12,
    seed: int = 13,
) -> tuple[Path, Path]:
    """Train, calibrate, and export the deterministic tiny ONNX router.

    Requires the ``train`` extra (PyTorch). The serving runtime image never
    calls this path; Docker materializes the bundle in a builder stage instead.
    """

    try:
        import torch

        from llm_router.threshold import DEFAULT_QUALITY_RETENTION_TARGET, serving_tau_fields
        from llm_router.training.calibration import (
            TemperatureScaler,
            expected_calibration_error,
        )
        from llm_router.training.dataset import default_dataset_path, load_dataset, split_by_group
        from llm_router.training.evaluate import evaluate_router
        from llm_router.training.export_onnx import export_router_onnx, verify_onnx_parity
        from llm_router.training.train import TrainConfig, collect_logits, train_router
    except ImportError as exc:
        raise RuntimeError(
            "ROUTER_AUTO_BOOTSTRAP requires the train extra: "
            "pip install torch --index-url https://download.pytorch.org/whl/cpu && "
            "pip install -e '.[train]'"
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    records = load_dataset(default_dataset_path())
    splits = split_by_group(records, seed=seed)
    config = TrainConfig(
        mode="tiny",
        seed=seed,
        epochs=epochs,
        output_dir=str(output_dir),
    )
    result = train_router(splits.train, splits.val, config)
    val_logits, val_labels = collect_logits(result.model, splits.val)
    scaler = TemperatureScaler()
    temperature = scaler.fit(val_logits, val_labels)
    calibrated = scaler.calibrate_probs(val_logits)
    ece_before = expected_calibration_error(torch.sigmoid(val_logits), val_labels)
    ece_after = expected_calibration_error(calibrated, val_labels)
    val_report = evaluate_router(
        calibrated.tolist(),
        splits.val,
        min_quality_retention=DEFAULT_QUALITY_RETENTION_TARGET,
        temperature=temperature,
        ece=ece_after,
    )
    tau_fields = serving_tau_fields(
        val_report.optimal_threshold,
        quality_retention_target=DEFAULT_QUALITY_RETENTION_TARGET,
    )

    onnx_path, metadata_path = export_router_onnx(
        result.model,
        output_dir / ONNX_NAME,
        metadata={
            "temperature": temperature,
            **tau_fields,
            "tau_split": "validation",
            "vocab_size": result.model.vocab_size,
            "max_length": result.model.max_length,
            "backbone": result.model.backbone,
            "model_version": "tiny-router-v1",
            "router_version": "tiny-router-v1",
            "tokenizer": {
                "type": "hashed-crc32",
                "vocab_size": result.model.vocab_size,
                "max_length": result.model.max_length,
                "pad_id": 0,
                "unk_id": 1,
            },
            "ece_before": ece_before,
            "ece_after": ece_after,
        },
        sample_texts=[record.prompt for record in splits.val[:4]],
    )
    sample = [record.prompt for record in splits.test[:8]]
    verify_onnx_parity(result.model, onnx_path, sample)
    _ensure_serving_metadata(metadata_path)
    return onnx_path, metadata_path


def _ensure_serving_metadata(metadata_path: Path) -> None:
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    payload.setdefault("threshold", payload.get("optimal_tau", 0.65))
    payload.setdefault("optimal_tau", payload.get("threshold", 0.65))
    payload.setdefault("quality_retention_target", 0.95)
    payload.setdefault("model_version", payload.get("router_version", "tiny-router-v1"))
    payload.setdefault(
        "tokenizer",
        {
            "type": "hashed-crc32",
            "vocab_size": payload.get("vocab_size", 4096),
            "max_length": payload.get("max_length", 96),
            "pad_id": 0,
            "unk_id": 1,
        },
    )
    metadata_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    """CLI used by the Docker bootstrap stage: ``python -m llm_router.router_service.bootstrap``."""

    import argparse

    parser = argparse.ArgumentParser(description="Bootstrap a tiny ONNX router bundle.")
    parser.add_argument("--output-dir", type=Path, default=Path("/opt/router-model"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    onnx_path, metadata_path = bootstrap_tiny_bundle(
        args.output_dir, epochs=args.epochs, seed=args.seed
    )
    print(f"bootstrapped onnx={onnx_path} metadata={metadata_path}")


if __name__ == "__main__":
    main()
