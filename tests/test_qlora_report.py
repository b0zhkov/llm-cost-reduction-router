"""QLoRA verified-run report formatting with mocked CUDA metrics."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_router.training.qlora import QLoRAError, load_qlora_config, main, run_qlora_training
from llm_router.training.qlora_report import (
    QLoRARunReport,
    collect_cuda_metrics,
    loss_curve_from_log_history,
    render_qlora_report,
    write_qlora_report,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "qlora_8gb.yaml"
SFT_PATH = REPO_ROOT / "data" / "sft_sample.jsonl"


def _mock_report() -> QLoRARunReport:
    return QLoRARunReport(
        gpu_name="MockGPU-Test-Only",
        driver_version="000.00",
        cuda_version="12.4",
        peak_memory_allocated_bytes=3_221_225_472,
        nvidia_smi_memory_used_mib=4096.0,
        nvidia_smi_memory_total_mib=8192.0,
        nvidia_smi_raw="mocked nvidia-smi output for unit tests",
        loss_curve=[{"step": 1.0, "loss": 1.25}, {"step": 2.0, "loss": 1.10}],
        tokens_per_second=123.4,
        elapsed_seconds=12.5,
        stage="sft",
        base_model="Qwen/Qwen2.5-3B-Instruct",
        output_dir="models/qlora-sft",
        notes="Mocked metrics: this fixture is not a live GPU measurement.",
    )


def test_render_and_write_report_from_mocked_metrics(tmp_path: Path) -> None:
    report = _mock_report()
    markdown = render_qlora_report(report)
    assert "MockGPU-Test-Only" in markdown
    assert "3.0000 GiB" in markdown or "Peak `torch.cuda.max_memory_allocated()`" in markdown
    assert "| 1 | 1.250000 |" in markdown
    assert "mocked nvidia-smi output" in markdown
    path = write_qlora_report(report, tmp_path / "qlora-report.md")
    sidecar = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["gpu_name"] == "MockGPU-Test-Only"
    assert sidecar["peak_memory_allocated_bytes"] == 3_221_225_472
    assert sidecar["loss_curve"][1]["loss"] == pytest.approx(1.10)


def test_loss_curve_from_log_history_skips_rows_without_loss() -> None:
    curve = loss_curve_from_log_history(
        [
            {"step": 1, "loss": 1.5},
            {"step": 2, "eval_loss": 1.2},
            {"step": 3, "loss": 1.1},
        ]
    )
    assert curve == [{"step": 1.0, "loss": 1.5}, {"step": 3.0, "loss": 1.1}]


def test_dry_run_rejects_record_report(tmp_path: Path) -> None:
    config = load_qlora_config(CONFIG_PATH).model_copy(update={"dataset_path": str(SFT_PATH)})
    with pytest.raises(QLoRAError, match="--record-report"):
        run_qlora_training(config, dry_run=True, record_report=tmp_path / "nope.md")


def test_cli_dry_run_still_works_without_gpu(capsys: pytest.CaptureFixture[str]) -> None:
    main(["--config", str(CONFIG_PATH), "--dry-run", "--dataset", str(SFT_PATH)])
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True


def test_render_report_handles_missing_optional_metrics() -> None:
    report = QLoRARunReport(
        gpu_name="MockGPU-Test-Only",
        driver_version="000.00",
        cuda_version="12.4",
        peak_memory_allocated_bytes=1024,
        nvidia_smi_memory_used_mib=None,
        nvidia_smi_memory_total_mib=None,
        nvidia_smi_raw="",
        loss_curve=[],
        tokens_per_second=None,
        elapsed_seconds=1.0,
    )
    markdown = render_qlora_report(report)
    assert "Tokens/sec" not in markdown
    assert "nvidia-smi` memory" not in markdown
    assert "| n/a | n/a |" in markdown
    assert "## nvidia-smi sample" not in markdown


def test_render_report_marks_unknown_total_memory() -> None:
    report = _mock_report()
    report.nvidia_smi_memory_total_mib = None
    markdown = render_qlora_report(report)
    assert "4096 / n/a MiB" in markdown


def test_loss_curve_skips_non_numeric_loss() -> None:
    curve = loss_curve_from_log_history(
        [
            {"step": 1, "loss": "bad"},
            {"step": 2, "loss": 0.9},
        ]
    )
    assert curve == [{"step": 2.0, "loss": 0.9}]


def test_collect_cuda_metrics_requires_cuda() -> None:
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        pytest.skip("this assertion is for CPU-only CI runners")
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        collect_cuda_metrics()


def test_sample_nvidia_smi_handles_missing_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil

    from llm_router.training.qlora_report import _sample_nvidia_smi

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert _sample_nvidia_smi() == {"raw": "nvidia-smi not found on PATH"}
