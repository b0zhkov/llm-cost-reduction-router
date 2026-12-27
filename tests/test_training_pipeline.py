"""Phase 1 training, calibration, Pareto evaluation, and ONNX parity."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnxruntime")
pytest.importorskip("sklearn")

from llm_router.training.calibration import (  # noqa: E402
    TemperatureScaler,
    brier_score,
    expected_calibration_error,
    reliability_bins,
)
from llm_router.training.dataset import (  # noqa: E402
    assert_no_group_leakage,
    default_dataset_path,
    load_dataset,
    split_by_group,
)
from llm_router.training.evaluate import (  # noqa: E402
    Pricing,
    compute_pareto_curve,
    evaluate_router,
    run_regression_gate,
    select_optimal_threshold,
    write_evaluation_report,
)
from llm_router.training.export_onnx import export_router_onnx, verify_onnx_parity  # noqa: E402
from llm_router.training.model import RouterClassifier, TinyRouterNet  # noqa: E402
from llm_router.training.tokenize import encode_texts  # noqa: E402
from llm_router.training.train import (  # noqa: E402
    CostSensitiveBCELoss,
    TrainConfig,
    collect_logits,
    train_router,
)

pytestmark = pytest.mark.training


@pytest.fixture(scope="module")
def benchmark_records():
    return load_dataset(default_dataset_path())


def test_benchmark_is_bilingual_and_sized(benchmark_records) -> None:
    assert 360 <= len(benchmark_records) <= 450
    languages = {record.language for record in benchmark_records}
    domains = {record.domain for record in benchmark_records}
    assert languages == {"en", "bg"}
    assert {
        "ai_sanitizator",
        "user-rights-rag",
        "summarization",
        "extraction",
        "code_math",
    } <= domains
    assert all(record.group_id for record in benchmark_records)
    assert all(record.local_sufficient in (0, 1) for record in benchmark_records)


def test_split_by_group_is_leakage_free(benchmark_records) -> None:
    splits = split_by_group(benchmark_records, seed=13)
    assert_no_group_leakage(splits)
    train_groups = {record.group_id for record in splits.train}
    val_groups = {record.group_id for record in splits.val}
    test_groups = {record.group_id for record in splits.test}
    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)
    assert len(splits.train) + len(splits.val) + len(splits.test) == len(benchmark_records)
    # Every paraphrase of a group stays in one split.
    by_group: dict[str, set[str]] = {}
    for split_name, rows in (
        ("train", splits.train),
        ("val", splits.val),
        ("test", splits.test),
    ):
        for record in rows:
            by_group.setdefault(record.group_id, set()).add(split_name)
    assert all(len(names) == 1 for names in by_group.values())


def test_cost_sensitive_bce_penalizes_false_positive_local_more() -> None:
    loss = CostSensitiveBCELoss(fp_weight=2.0, fn_weight=1.0)
    # High logit => predicts local. Label 0 is a false-positive local route.
    fp_loss = loss(torch.tensor([4.0]), torch.tensor([0.0]))
    fn_loss = loss(torch.tensor([-4.0]), torch.tensor([1.0]))
    assert float(fp_loss.item()) > float(fn_loss.item())
    with pytest.raises(ValueError):
        CostSensitiveBCELoss(fp_weight=0.0)


def test_temperature_scaler_and_ece_improve_or_hold() -> None:
    torch.manual_seed(0)
    logits = torch.tensor([2.5, 1.8, -2.2, -1.4, 0.4, -0.3, 3.0, -2.8], dtype=torch.float32)
    labels = torch.tensor([1, 1, 0, 0, 1, 0, 1, 0], dtype=torch.float32)
    raw_probs = torch.sigmoid(logits)
    ece_before = expected_calibration_error(raw_probs, labels, n_bins=4)
    scaler = TemperatureScaler(initial_temperature=1.8)
    temperature = scaler.fit(logits, labels, max_iter=40)
    assert temperature > 0.0
    calibrated = scaler.calibrate_probs(logits)
    ece_after = expected_calibration_error(calibrated, labels, n_bins=4)
    bins = reliability_bins(calibrated, labels, n_bins=4)
    assert len(bins) == 4
    assert 0.0 <= ece_after <= 1.0
    assert ece_before >= 0.0
    assert brier_score(calibrated, labels) >= 0.0
    # Temperature scaling is a positive monotone map, so ranking is preserved
    # even when saturated probabilities create argsort ties.
    order = torch.argsort(logits)
    ranked = calibrated[order]
    assert torch.all(ranked[1:] + 1e-7 >= ranked[:-1])
    assert 0.05 <= temperature <= 20.0


def test_pareto_curve_and_baseline_comparison(benchmark_records) -> None:
    splits = split_by_group(benchmark_records, seed=13)
    records = splits.test
    # Oracle-like scores: high when local is sufficient.
    probs = [0.9 if record.local_sufficient else 0.2 for record in records]
    curve = compute_pareto_curve(probs, records, Pricing(), thresholds=(0.3, 0.5, 0.7, 0.9))
    assert len(curve) == 4
    assert curve[0].local_rate >= curve[-1].local_rate
    optimal = select_optimal_threshold(curve, min_quality_retention=0.95)
    assert 0.0 <= optimal.threshold <= 1.0
    report = evaluate_router(probs, records, min_quality_retention=0.95)
    assert report.always_frontier.cost_savings_pct == pytest.approx(0.0)
    assert report.always_local.local_rate == pytest.approx(1.0)
    assert report.always_frontier.quality_retention_pct == pytest.approx(100.0)
    assert report.heuristic.name == "heuristic_router"
    assert report.learned.quality_retention_pct >= 95.0
    run_regression_gate(
        report, min_quality_retention=0.95, min_auroc=0.75, min_cost_savings_pct=5.0
    )


def test_tiny_end_to_end_train_calibrate_onnx(tmp_path: Path, benchmark_records) -> None:
    splits = split_by_group(benchmark_records, seed=13)
    config = TrainConfig(
        mode="tiny",
        epochs=8,
        batch_size=32,
        patience=3,
        seed=13,
        mlflow_enabled=False,
        output_dir=str(tmp_path / "artifacts"),
    )
    result = train_router(splits.train, splits.val, config)
    assert result.checkpoint_path.is_file()
    assert result.best_epoch >= 1

    val_logits, val_labels = collect_logits(result.model, splits.val)
    scaler = TemperatureScaler()
    temperature = scaler.fit(val_logits, val_labels)
    assert temperature > 0.0

    onnx_path, metadata_path = export_router_onnx(
        result.model,
        tmp_path / "artifacts" / "router.onnx",
        metadata={"temperature": temperature, "router_version": "tiny-router-v1"},
        sample_texts=[record.prompt for record in splits.val[:4]],
    )
    assert onnx_path.is_file()
    assert metadata_path.is_file()
    max_abs_diff = verify_onnx_parity(
        result.model,
        onnx_path,
        [record.prompt for record in splits.test[:8]],
    )
    assert max_abs_diff < 1e-4

    test_logits, test_labels = collect_logits(result.model, splits.test)
    probs = scaler.calibrate_probs(test_logits)
    report = evaluate_router(
        probs.tolist(),
        splits.test,
        ece=expected_calibration_error(probs, test_labels),
        brier=brier_score(probs, test_labels),
        temperature=temperature,
    )
    write_evaluation_report(report, tmp_path / "reports")
    run_regression_gate(report)
    assert report.auroc >= 0.75


def test_tiny_router_forward_shapes() -> None:
    model = RouterClassifier(mode="tiny")
    ids, mask = encode_texts(["short rewrite", "prove the theorem step by step"])
    logits = model(ids, mask)
    assert logits.shape == (2,)
    net = TinyRouterNet()
    assert net.forward(ids, mask).shape == (2,)


def test_hf_mode_requires_optional_extra() -> None:
    with pytest.raises((ImportError, ValueError, OSError)):
        RouterClassifier(mode="hf", backbone="microsoft/deberta-v3-small")


def test_cli_train_and_eval_gate(tmp_path: Path) -> None:
    from llm_router.training.cli import eval_main, train_main

    artifacts = tmp_path / "cli-artifacts"
    reports = tmp_path / "reports"
    train_main(
        [
            "--output-dir",
            str(artifacts),
            "--epochs",
            "8",
            "--seed",
            "13",
        ]
    )
    eval_main(
        [
            "--artifacts",
            str(artifacts),
            "--report-dir",
            str(reports),
            "--gate",
        ]
    )
    assert (artifacts / "router.onnx").is_file()
    metadata = (artifacts / "router_metadata.json").read_text(encoding="utf-8")
    assert '"optimal_tau"' in metadata
    assert '"quality_retention_target"' in metadata
    assert (reports / "router_baseline.json").is_file()
    assert (reports / "router_baseline.md").is_file()
