"""CLI entry points for ``llm-router-train`` and ``llm-router-eval``."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import torch

from llm_router.threshold import DEFAULT_QUALITY_RETENTION_TARGET, serving_tau_fields
from llm_router.training.calibration import (
    TemperatureScaler,
    brier_score,
    expected_calibration_error,
)
from llm_router.training.dataset import default_dataset_path, load_dataset, split_by_group
from llm_router.training.evaluate import (
    Pricing,
    evaluate_router,
    run_regression_gate,
    write_evaluation_report,
)
from llm_router.training.export_onnx import export_router_onnx, verify_onnx_parity
from llm_router.training.model import RouterClassifier
from llm_router.training.train import TrainConfig, collect_logits, load_checkpoint, train_router


def train_main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train, calibrate, and export the LLM router.")
    parser.add_argument("--dataset", type=Path, default=None, help="Path to router_benchmark.jsonl")
    parser.add_argument("--output-dir", type=Path, default=Path("models/tiny-router"))
    parser.add_argument("--mode", choices=("tiny", "hf"), default="tiny")
    parser.add_argument("--backbone", default="tiny")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--fp-weight", type=float, default=2.0)
    parser.add_argument("--fn-weight", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument(
        "--min-quality-retention",
        type=float,
        default=DEFAULT_QUALITY_RETENTION_TARGET,
        help="Quality-retention target used to pick the Pareto-optimal tau on validation",
    )
    parser.add_argument(
        "--mlflow", action="store_true", help="Enable MLflow logging when available"
    )
    parser.add_argument("--mlflow-uri", default=None)
    parser.add_argument("--skip-onnx", action="store_true")
    args = parser.parse_args(argv)

    dataset_path = args.dataset or default_dataset_path()
    records = load_dataset(dataset_path)
    splits = split_by_group(records, seed=args.seed)
    config = TrainConfig(
        mode=args.mode,
        backbone=args.backbone,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        fp_weight=args.fp_weight,
        fn_weight=args.fn_weight,
        mlflow_enabled=args.mlflow,
        mlflow_tracking_uri=args.mlflow_uri,
        output_dir=str(args.output_dir),
    )
    result = train_router(splits.train, splits.val, config)

    val_logits, val_labels = collect_logits(result.model, splits.val)
    uncalibrated = torch.sigmoid(val_logits)
    ece_before = expected_calibration_error(uncalibrated, val_labels)
    scaler = TemperatureScaler()
    temperature = scaler.fit(val_logits, val_labels)
    calibrated = scaler.calibrate_probs(val_logits)
    ece_after = expected_calibration_error(calibrated, val_labels)
    brier = brier_score(calibrated, val_labels)
    val_report = evaluate_router(
        calibrated.tolist(),
        splits.val,
        pricing=Pricing.from_settings(),
        min_quality_retention=args.min_quality_retention,
        ece=ece_after,
        brier=brier,
        temperature=temperature,
    )
    tau_fields = serving_tau_fields(
        val_report.optimal_threshold,
        quality_retention_target=args.min_quality_retention,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    calibration_path = args.output_dir / "calibration.json"
    calibration_payload = {
        "temperature": temperature,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "brier": brier,
        "best_epoch": result.best_epoch,
        "best_val_loss": result.best_val_loss,
        "optimal_tau": tau_fields["optimal_tau"],
        "quality_retention_target": tau_fields["quality_retention_target"],
        "val_quality_retention_pct": val_report.learned.quality_retention_pct,
        "val_cost_savings_pct": val_report.learned.cost_savings_pct,
    }
    calibration_path.write_text(json.dumps(calibration_payload, indent=2) + "\n", encoding="utf-8")
    torch.save(
        {"log_temperature": scaler.log_temperature.detach().cpu()},
        args.output_dir / "temperature.pt",
    )

    if not args.skip_onnx and args.mode == "tiny":
        onnx_path, metadata_path = export_router_onnx(
            result.model,
            args.output_dir / "router.onnx",
            metadata={
                "temperature": temperature,
                **tau_fields,
                "vocab_size": result.model.vocab_size,
                "max_length": result.model.max_length,
                "backbone": result.model.backbone,
                "router_version": "tiny-router-v1",
                "model_version": "tiny-router-v1",
                "ece_before": ece_before,
                "ece_after": ece_after,
                "tau_split": "validation",
            },
            sample_texts=[record.prompt for record in splits.val[:4]],
        )
        sample = [record.prompt for record in splits.test[:8]]
        max_abs_diff = verify_onnx_parity(result.model, onnx_path, sample)
        print(f"onnx={onnx_path} metadata={metadata_path} max_abs_diff={max_abs_diff:.6g}")

    _maybe_log_mlflow_artifacts(config, args.output_dir, calibration_payload)
    print(
        "trained "
        f"best_epoch={result.best_epoch} val_loss={result.best_val_loss:.4f} "
        f"T={temperature:.4f} ece_before={ece_before:.4f} ece_after={ece_after:.4f} "
        f"optimal_tau={tau_fields['optimal_tau']:.2f} "
        f"quality_retention_target={tau_fields['quality_retention_target']:.2f}"
    )


def eval_main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the router on the held-out Pareto split."
    )
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--artifacts", type=Path, default=Path("models/tiny-router"))
    parser.add_argument("--report-dir", type=Path, default=Path("eval/reports"))
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--min-quality-retention", type=float, default=0.95)
    parser.add_argument(
        "--gate", action="store_true", help="Fail if the Pareto regression gate trips"
    )
    parser.add_argument("--min-auroc", type=float, default=0.75)
    parser.add_argument("--min-cost-savings-pct", type=float, default=5.0)
    args = parser.parse_args(argv)

    records = load_dataset(args.dataset or default_dataset_path())
    splits = split_by_group(records, seed=args.seed)
    checkpoint = args.artifacts / "router.pt"
    model = load_checkpoint(checkpoint)
    temperature = _load_temperature(args.artifacts)
    scaler = TemperatureScaler(initial_temperature=max(temperature, 1e-3))
    with torch.no_grad():
        scaler.log_temperature.copy_(torch.log(torch.tensor([temperature], dtype=torch.float32)))

    test_logits, test_labels = collect_logits(model, splits.test)
    probs = scaler.calibrate_probs(test_logits)
    ece = expected_calibration_error(probs, test_labels)
    brier = brier_score(probs, test_labels)
    report = evaluate_router(
        probs.tolist(),
        splits.test,
        pricing=Pricing.from_settings(),
        min_quality_retention=args.min_quality_retention,
        ece=ece,
        brier=brier,
        temperature=temperature,
    )
    json_path, md_path = write_evaluation_report(report, args.report_dir)

    onnx_path = args.artifacts / "router.onnx"
    if onnx_path.is_file() and model.mode == "tiny":
        verify_onnx_parity(model, onnx_path, [record.prompt for record in splits.test[:8]])
        _record_eval_tau(args.artifacts / "router_metadata.json", report.optimal_threshold)

    print(
        f"auroc={report.auroc:.3f} tau={report.optimal_threshold:.2f} "
        f"savings={report.learned.cost_savings_pct:.2f}% "
        f"retention={report.learned.quality_retention_pct:.2f}%"
    )
    print(f"wrote {json_path} and {md_path}")
    if args.gate:
        run_regression_gate(
            report,
            min_quality_retention=args.min_quality_retention,
            min_auroc=args.min_auroc,
            min_cost_savings_pct=args.min_cost_savings_pct,
        )
        print("Pareto regression gate passed")


def _load_temperature(artifacts: Path) -> float:
    calibration_path = artifacts / "calibration.json"
    if calibration_path.is_file():
        payload = json.loads(calibration_path.read_text(encoding="utf-8"))
        return float(payload["temperature"])
    metadata_path = artifacts / "router_metadata.json"
    if metadata_path.is_file():
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        return float(payload.get("temperature", 1.0))
    return 1.0


def _record_eval_tau(path: Path, tau: float) -> None:
    """Keep serving ``optimal_tau`` from the validation sweep; record the test-set tau.

    The held-out test Pareto curve belongs in the evaluation report. Overwriting
    serving metadata with the test operating point would leak test labels into
    the live threshold.
    """

    if not path.is_file():
        return
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["eval_optimal_tau"] = tau
    if "optimal_tau" not in payload:
        payload.update(serving_tau_fields(tau))
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _maybe_log_mlflow_artifacts(
    config: TrainConfig,
    output_dir: Path,
    metrics: dict[str, float | int],
) -> None:
    if not config.mlflow_enabled:
        return
    try:
        import mlflow
    except ImportError:
        return
    try:
        if config.mlflow_tracking_uri:
            mlflow.set_tracking_uri(config.mlflow_tracking_uri)
        mlflow.set_experiment(config.mlflow_experiment)
        with mlflow.start_run(run_name="calibration-export"):
            mlflow.log_metrics({key: float(value) for key, value in metrics.items()})
            for artifact in output_dir.glob("*"):
                if artifact.is_file():
                    mlflow.log_artifact(str(artifact))
    except Exception:
        return


def load_router_for_eval(checkpoint: Path) -> RouterClassifier:
    return load_checkpoint(checkpoint)
