"""QLoRA config loading, VRAM math, dataset validation, and dry-run CLI."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from llm_router.training.qlora import (
    QLoRAConfig,
    QLoRADependencyError,
    QLoRAError,
    estimate_vram_gb,
    load_dpo_dataset,
    load_qlora_config,
    load_sft_dataset,
    main,
    run_qlora_training,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "qlora_8gb.yaml"
SFT_PATH = REPO_ROOT / "data" / "sft_sample.jsonl"
DPO_PATH = REPO_ROOT / "data" / "dpo_sample.jsonl"


def test_load_qlora_8gb_config() -> None:
    config = load_qlora_config(CONFIG_PATH)
    assert config.stage == "sft"
    assert config.quantization_bits == 4
    assert config.quant_type == "nf4"
    assert config.double_quant is True
    assert config.optim == "paged_adamw_8bit"
    assert config.gradient_checkpointing is True
    assert config.vram_limit_gb == 8.0
    assert config.per_device_train_batch_size == 1
    assert "q_proj" in config.target_modules


def test_qlora_config_rejects_unknown_fields(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("stage: sft\nnot_a_field: 1\n", encoding="utf-8")
    with pytest.raises(QLoRAError, match="invalid QLoRA config"):
        load_qlora_config(path)


def test_sft_and_dpo_sample_datasets_validate() -> None:
    sft = load_sft_dataset(SFT_PATH)
    dpo = load_dpo_dataset(DPO_PATH)
    assert len(sft) >= 6
    assert len(dpo) >= 6
    assert any(example.messages for example in sft)
    assert any(example.prompt and example.completion for example in sft)
    assert all(example.chosen != example.rejected for example in dpo)
    chunks: list[str] = []
    for example in sft:
        chunks.append(example.prompt or "")
        chunks.append(example.completion or "")
        if example.messages:
            chunks.extend(message.get("content", "") for message in example.messages)
    joined = " ".join(chunks)
    assert "Екип" in joined or "пребиваване" in joined


def test_sft_dataset_rejects_incomplete_rows(tmp_path: Path) -> None:
    path = tmp_path / "bad_sft.jsonl"
    path.write_text('{"prompt": "only prompt"}\n', encoding="utf-8")
    with pytest.raises(QLoRAError, match="invalid SFT row"):
        load_sft_dataset(path)


def test_dpo_dataset_rejects_missing_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad_dpo.jsonl"
    path.write_text('{"prompt": "p", "chosen": "c"}\n', encoding="utf-8")
    with pytest.raises(QLoRAError, match="invalid DPO row"):
        load_dpo_dataset(path)


def test_vram_estimate_fits_8gb_qlora_and_rejects_fp16_lora() -> None:
    config = load_qlora_config(CONFIG_PATH)
    qlora = estimate_vram_gb(config, config.model_params_billions)
    assert qlora.fits_budget is True
    assert qlora.total_gb < 8.0
    assert qlora.weights_gb < 3.0
    assert qlora.lora_adapters_gb > 0
    assert qlora.optimizer_gb > 0
    assert qlora.activations_gb > 0
    assert qlora.kv_and_overhead_gb > 0

    fp16 = config.model_copy(update={"quantization_bits": 16, "double_quant": False})
    fp16_estimate = estimate_vram_gb(fp16, fp16.model_params_billions)
    assert fp16_estimate.weights_gb > 6.5
    assert fp16_estimate.fits_budget is False
    assert fp16_estimate.total_gb > qlora.total_gb


def test_budget_enforcement_fails_dry_run_when_over_limit() -> None:
    config = load_qlora_config(CONFIG_PATH).model_copy(
        update={"quantization_bits": 16, "double_quant": False, "vram_limit_gb": 8.0}
    )
    with pytest.raises(QLoRAError, match="exceeds budget"):
        run_qlora_training(config, dry_run=True)


def test_dry_run_emits_plan_without_gpu_packages() -> None:
    config = load_qlora_config(CONFIG_PATH).model_copy(update={"dataset_path": str(SFT_PATH)})
    plan = run_qlora_training(config, dry_run=True)
    assert plan["dry_run"] is True
    assert plan["n_examples"] >= 6
    assert plan["vram"]["fits_budget"] is True
    assert plan["quantization"]["quant_type"] == "nf4"


def test_dpo_dry_run_validates_preference_file() -> None:
    config = load_qlora_config(CONFIG_PATH).model_copy(
        update={"stage": "dpo", "dataset_path": str(DPO_PATH), "output_dir": "models/qlora-dpo"}
    )
    plan = run_qlora_training(config, dry_run=True)
    assert plan["stage"] == "dpo"
    assert plan["n_examples"] >= 6
    assert plan["vram"]["fits_budget"] is True


def test_cli_dry_run_prints_json_plan(capsys: pytest.CaptureFixture[str]) -> None:
    main(
        [
            "--config",
            str(CONFIG_PATH),
            "--dry-run",
            "--dataset",
            str(SFT_PATH),
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["vram"]["fits_budget"] is True


def test_cli_missing_config_exits(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--config", str(tmp_path / "missing.yaml"), "--dry-run"])
    assert excinfo.value.code == 2


def test_live_mode_errors_cleanly_without_qlora_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_qlora_config(CONFIG_PATH).model_copy(update={"dataset_path": str(SFT_PATH)})

    def _missing() -> None:
        raise QLoRADependencyError('missing optional QLoRA packages.\n  pip install -e ".[qlora]"')

    monkeypatch.setattr("llm_router.training.qlora._require_qlora_dependencies", _missing)
    with pytest.raises(QLoRADependencyError, match=r"\[qlora\]"):
        run_qlora_training(config, dry_run=False)


def test_empty_target_modules_rejected() -> None:
    with pytest.raises(ValueError, match="target_modules"):
        QLoRAConfig(target_modules=["", "  "])


def test_json_config_and_missing_dataset(tmp_path: Path) -> None:
    config_path = tmp_path / "cfg.json"
    config_path.write_text(
        json.dumps(
            {
                "stage": "sft",
                "dataset_path": str(tmp_path / "missing.jsonl"),
                "quantization_bits": 4,
            }
        ),
        encoding="utf-8",
    )
    config = load_qlora_config(config_path)
    with pytest.raises(QLoRAError, match="dataset file not found"):
        run_qlora_training(config, dry_run=True)


def test_dry_run_rejects_non_4bit_quantization() -> None:
    config = load_qlora_config(CONFIG_PATH).model_copy(
        update={"dataset_path": str(SFT_PATH), "quantization_bits": 8}
    )
    with pytest.raises(QLoRAError, match="quantization_bits=4"):
        run_qlora_training(config, dry_run=True)


def test_config_and_dataset_error_paths(tmp_path: Path) -> None:
    missing = tmp_path / "nope.yaml"
    with pytest.raises(QLoRAError, match="config file not found"):
        load_qlora_config(missing)

    mapping = tmp_path / "list.yaml"
    mapping.write_text("- just a list\n", encoding="utf-8")
    with pytest.raises(QLoRAError, match="must be a mapping"):
        load_qlora_config(mapping)

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(QLoRAError, match="empty"):
        load_sft_dataset(empty)
    with pytest.raises(QLoRAError, match="empty"):
        load_dpo_dataset(empty)

    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text("{not json\n", encoding="utf-8")
    with pytest.raises(QLoRAError, match="invalid JSON"):
        load_sft_dataset(bad_json)

    not_object = tmp_path / "array.jsonl"
    not_object.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(QLoRAError, match="JSON object"):
        load_sft_dataset(not_object)

    bad_messages = tmp_path / "messages.jsonl"
    bad_messages.write_text('{"messages": [{"role": "user"}]}\n', encoding="utf-8")
    with pytest.raises(QLoRAError, match="invalid SFT row"):
        load_sft_dataset(bad_messages)

    blank_dpo = tmp_path / "blank_dpo.jsonl"
    blank_dpo.write_text('{"prompt": "p", "chosen": " ", "rejected": "r"}\n', encoding="utf-8")
    with pytest.raises(QLoRAError, match="invalid DPO row"):
        load_dpo_dataset(blank_dpo)

    with pytest.raises(QLoRAError, match="must be positive"):
        estimate_vram_gb(load_qlora_config(CONFIG_PATH), 0.0)


def test_vram_estimator_covers_quant_and_optimizer_variants() -> None:
    config = load_qlora_config(CONFIG_PATH)
    no_dq = estimate_vram_gb(config.model_copy(update={"double_quant": False}), 3.8)
    eight_bit = estimate_vram_gb(
        config.model_copy(update={"quantization_bits": 8, "double_quant": False}),
        3.8,
    )
    paged32 = estimate_vram_gb(
        config.model_copy(update={"optim": "paged_adamw_32bit", "gradient_checkpointing": False}),
        3.8,
    )
    torch_adam = estimate_vram_gb(config.model_copy(update={"optim": "adamw_torch"}), 3.8)
    assert no_dq.weights_gb > estimate_vram_gb(config, 3.8).weights_gb
    assert eight_bit.weights_gb > estimate_vram_gb(config, 3.8).weights_gb
    assert paged32.activations_gb > estimate_vram_gb(config, 3.8).activations_gb
    assert torch_adam.optimizer_gb > 0


def test_cli_overrides_stage_and_vram(capsys: pytest.CaptureFixture[str]) -> None:
    main(
        [
            "--config",
            str(CONFIG_PATH),
            "--dry-run",
            "--stage",
            "dpo",
            "--dataset",
            str(DPO_PATH),
            "--output-dir",
            "models/qlora-dpo",
            "--base-model",
            "Qwen/Qwen2.5-3B-Instruct",
            "--model-params-billions",
            "3.8",
            "--vram-limit-gb",
            "8.0",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["stage"] == "dpo"


def _install_fake_qlora_stack(
    monkeypatch: pytest.MonkeyPatch,
    *,
    oom: bool = False,
    fail: bool = False,
) -> None:
    torch = types.ModuleType("torch")
    torch.bfloat16 = "bf16"
    torch.float16 = "fp16"

    transformers = types.ModuleType("transformers")

    class BitsAndBytesConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class AutoTokenizer:
        pad_token = None
        eos_token = "</s>"

        @classmethod
        def from_pretrained(cls, *_args: Any, **_kwargs: Any) -> AutoTokenizer:
            return cls()

        def save_pretrained(self, path: str) -> None:
            Path(path).mkdir(parents=True, exist_ok=True)

    class AutoModelForCausalLM:
        def __init__(self) -> None:
            self.config = types.SimpleNamespace(use_cache=True)

        @classmethod
        def from_pretrained(cls, *_args: Any, **_kwargs: Any) -> AutoModelForCausalLM:
            return cls()

        def gradient_checkpointing_enable(self) -> None:
            return None

    class TrainingArguments:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    transformers.BitsAndBytesConfig = BitsAndBytesConfig
    transformers.AutoTokenizer = AutoTokenizer
    transformers.AutoModelForCausalLM = AutoModelForCausalLM
    transformers.TrainingArguments = TrainingArguments

    datasets = types.ModuleType("datasets")

    class Dataset:
        @staticmethod
        def from_list(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return rows

    datasets.Dataset = Dataset

    peft = types.ModuleType("peft")

    class LoraConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class TaskType:
        CAUSAL_LM = "CAUSAL_LM"

    peft.LoraConfig = LoraConfig
    peft.TaskType = TaskType

    trl = types.ModuleType("trl")

    class _Trainer:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        def train(self) -> None:
            if oom:
                raise RuntimeError("CUDA out of memory")
            if fail:
                raise RuntimeError("trainer exploded")

        def save_model(self, path: str) -> None:
            Path(path).mkdir(parents=True, exist_ok=True)

    class DPOConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    trl.SFTTrainer = _Trainer
    trl.DPOTrainer = _Trainer
    trl.DPOConfig = DPOConfig

    bitsandbytes = types.ModuleType("bitsandbytes")

    for name, module in {
        "torch": torch,
        "transformers": transformers,
        "datasets": datasets,
        "peft": peft,
        "trl": trl,
        "bitsandbytes": bitsandbytes,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


def test_live_sft_and_dpo_with_fake_gpu_stack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_qlora_stack(monkeypatch)
    sft = load_qlora_config(CONFIG_PATH).model_copy(
        update={"dataset_path": str(SFT_PATH), "output_dir": str(tmp_path / "sft")}
    )
    plan = run_qlora_training(sft, dry_run=False)
    assert plan["status"] == "completed"
    dpo = sft.model_copy(
        update={
            "stage": "dpo",
            "dataset_path": str(DPO_PATH),
            "output_dir": str(tmp_path / "dpo"),
            "bf16": False,
            "gradient_checkpointing": True,
        }
    )
    plan = run_qlora_training(dpo, dry_run=False)
    assert plan["stage"] == "dpo"


def test_live_training_maps_cuda_oom(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_qlora_stack(monkeypatch, oom=True)
    config = load_qlora_config(CONFIG_PATH).model_copy(
        update={"dataset_path": str(SFT_PATH), "output_dir": str(tmp_path / "oom")}
    )
    with pytest.raises(QLoRAError, match="CUDA OOM during SFT"):
        run_qlora_training(config, dry_run=False)
    dpo = config.model_copy(
        update={"stage": "dpo", "dataset_path": str(DPO_PATH), "output_dir": str(tmp_path / "oomd")}
    )
    with pytest.raises(QLoRAError, match="CUDA OOM during DPO"):
        run_qlora_training(dpo, dry_run=False)


def test_live_training_reraises_non_oom_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_qlora_stack(monkeypatch, fail=True)
    config = load_qlora_config(CONFIG_PATH).model_copy(
        update={"dataset_path": str(SFT_PATH), "output_dir": str(tmp_path / "fail")}
    )
    with pytest.raises(RuntimeError, match="trainer exploded"):
        run_qlora_training(config, dry_run=False)
    dpo = config.model_copy(
        update={
            "stage": "dpo",
            "dataset_path": str(DPO_PATH),
            "output_dir": str(tmp_path / "faild"),
        }
    )
    with pytest.raises(RuntimeError, match="trainer exploded"):
        run_qlora_training(dpo, dry_run=False)


def test_missing_qlora_packages_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def _blocked(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in {"peft", "trl", "bitsandbytes"}:
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked)
    from llm_router.training.qlora import _require_qlora_dependencies

    with pytest.raises(QLoRADependencyError, match="missing optional QLoRA packages"):
        _require_qlora_dependencies()


def test_yaml_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def _blocked(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "yaml":
            raise ImportError("yaml")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked)
    from llm_router.training.qlora import _load_yaml

    with pytest.raises(QLoRAError, match="PyYAML is required"):
        _load_yaml("stage: sft\n")
