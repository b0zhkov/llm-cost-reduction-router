"""8 GB VRAM QLoRA post-training: config, VRAM math, datasets, SFT and DPO.

Dry-run mode validates the config, JSONL schema, and analytical VRAM budget
without importing transformers, peft, trl, or bitsandbytes. Live training
lazy-imports the optional ``[qlora]`` extra.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Stage = Literal["sft", "dpo"]
OptimName = Literal["paged_adamw_8bit", "adamw_8bit", "paged_adamw_32bit", "adamw_torch"]

_GIB = 1024**3
_QLORA_EXTRA_HINT = (
    "Live QLoRA training requires the optional GPU extra. Install it with:\n"
    '  pip install -e ".[qlora]"\n'
    "and a CUDA build of PyTorch. Use --dry-run to validate config, data, and "
    "the 8 GB VRAM budget without those packages."
)


class QLoRAError(ValueError):
    """Raised when config, dataset, or VRAM budget validation fails."""


class QLoRADependencyError(RuntimeError):
    """Raised when live training is requested without the [qlora] extra."""


class QLoRAConfig(BaseModel):
    """Typed QLoRA run configuration tuned for consumer 8 GB cards."""

    model_config = ConfigDict(extra="forbid")

    stage: Stage = "sft"
    base_model: str = "Qwen/Qwen2.5-3B-Instruct"
    model_params_billions: float = Field(default=3.8, gt=0.0, le=70.0)
    quantization_bits: int = Field(default=4, ge=4, le=16)
    quant_type: Literal["nf4", "fp4"] = "nf4"
    double_quant: bool = True
    lora_r: int = Field(default=16, ge=1, le=256)
    lora_alpha: int = Field(default=32, ge=1, le=512)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    max_seq_len: int = Field(default=1024, ge=128, le=8192)
    per_device_train_batch_size: int = Field(default=1, ge=1, le=16)
    gradient_accumulation_steps: int = Field(default=8, ge=1, le=128)
    gradient_checkpointing: bool = True
    optim: OptimName = "paged_adamw_8bit"
    vram_limit_gb: float = Field(default=8.0, gt=0.0, le=80.0)
    learning_rate: float = Field(default=2.0e-4, gt=0.0)
    num_train_epochs: float = Field(default=1.0, gt=0.0)
    warmup_ratio: float = Field(default=0.03, ge=0.0, lt=1.0)
    logging_steps: int = Field(default=5, ge=1)
    save_steps: int = Field(default=50, ge=1)
    dataset_path: str = "data/sft_sample.jsonl"
    output_dir: str = "models/qlora-sft"
    seed: int = 13
    bf16: bool = True
    max_steps: int = Field(default=-1, ge=-1)

    @field_validator("target_modules")
    @classmethod
    def target_modules_must_be_non_empty(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value if item.strip()]
        if not cleaned:
            raise ValueError("target_modules must contain at least one module name")
        return cleaned


class VramBreakdown(BaseModel):
    """Analytical VRAM estimate used to accept or reject an 8 GB run."""

    model_config = ConfigDict(extra="forbid")

    weights_gb: float
    lora_adapters_gb: float
    optimizer_gb: float
    activations_gb: float
    kv_and_overhead_gb: float
    total_gb: float
    fits_budget: bool
    vram_limit_gb: float
    model_params_billions: float


class SFTExample(BaseModel):
    """One supervised fine-tuning row: chat messages or prompt/completion."""

    model_config = ConfigDict(extra="allow")

    messages: list[dict[str, str]] | None = None
    prompt: str | None = None
    completion: str | None = None

    @model_validator(mode="after")
    def require_messages_or_prompt_completion(self) -> SFTExample:
        if self.messages:
            for index, message in enumerate(self.messages):
                if "role" not in message or "content" not in message:
                    raise ValueError(f"messages[{index}] must include role and content")
            return self
        if self.prompt and self.completion:
            return self
        raise ValueError("SFT rows need messages or both prompt and completion")


class DPOExample(BaseModel):
    """One preference row for Direct Preference Optimization."""

    model_config = ConfigDict(extra="allow")

    prompt: str
    chosen: str
    rejected: str

    @field_validator("prompt", "chosen", "rejected")
    @classmethod
    def non_empty_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt, chosen, and rejected must be non-empty")
        return value


def load_qlora_config(path: Path | str) -> QLoRAConfig:
    """Load a YAML or JSON QLoRA config from disk."""

    config_path = Path(path)
    if not config_path.is_file():
        raise QLoRAError(f"config file not found: {config_path}")
    text = config_path.read_text(encoding="utf-8")
    payload: Any
    if config_path.suffix.lower() in {".yaml", ".yml"}:
        payload = _load_yaml(text)
    else:
        payload = json.loads(text)
    if not isinstance(payload, dict):
        raise QLoRAError("QLoRA config must be a mapping")
    try:
        return QLoRAConfig.model_validate(payload)
    except Exception as exc:
        raise QLoRAError(f"invalid QLoRA config: {exc}") from exc


def estimate_vram_gb(config: QLoRAConfig, model_params_billions: float) -> VramBreakdown:
    """Return a structured VRAM breakdown for ``model_params_billions``.

    The estimator is intentionally conservative and analytical: it does not
    query a GPU. GiB uses 1024**3 bytes so an "8 GB" consumer card matches
    the budget field ``vram_limit_gb``.
    """

    if model_params_billions <= 0:
        raise QLoRAError("model_params_billions must be positive")

    params = model_params_billions * 1_000_000_000
    hidden, layers = _hidden_and_layers(model_params_billions)
    weight_bytes = _weight_bytes_per_param(config) * params
    lora_params = _lora_param_count(config, hidden=hidden, layers=layers)
    adapter_bytes = lora_params * 2  # fp16 / bf16 adapters
    optimizer_bytes = lora_params * _optimizer_bytes_per_param(config.optim)
    if "paged" in config.optim:
        # Paged AdamW keeps most optimizer state in CPU RAM under pressure.
        optimizer_bytes *= 0.35
    activation_bytes = _activation_bytes(config, hidden=hidden, layers=layers)
    overhead_bytes = _overhead_bytes(weight_bytes, activation_bytes, config)

    weights_gb = weight_bytes / _GIB
    lora_adapters_gb = adapter_bytes / _GIB
    optimizer_gb = optimizer_bytes / _GIB
    activations_gb = activation_bytes / _GIB
    kv_and_overhead_gb = overhead_bytes / _GIB
    total_gb = weights_gb + lora_adapters_gb + optimizer_gb + activations_gb + kv_and_overhead_gb
    return VramBreakdown(
        weights_gb=round(weights_gb, 4),
        lora_adapters_gb=round(lora_adapters_gb, 4),
        optimizer_gb=round(optimizer_gb, 4),
        activations_gb=round(activations_gb, 4),
        kv_and_overhead_gb=round(kv_and_overhead_gb, 4),
        total_gb=round(total_gb, 4),
        fits_budget=total_gb <= config.vram_limit_gb,
        vram_limit_gb=config.vram_limit_gb,
        model_params_billions=model_params_billions,
    )


def load_sft_dataset(path: Path | str) -> list[SFTExample]:
    """Load and validate an SFT JSONL file."""

    rows = _read_jsonl(path)
    examples: list[SFTExample] = []
    for index, row in enumerate(rows, start=1):
        try:
            examples.append(SFTExample.model_validate(row))
        except Exception as exc:
            raise QLoRAError(f"invalid SFT row {index} in {path}: {exc}") from exc
    if not examples:
        raise QLoRAError(f"SFT dataset is empty: {path}")
    return examples


def load_dpo_dataset(path: Path | str) -> list[DPOExample]:
    """Load and validate a DPO JSONL file."""

    rows = _read_jsonl(path)
    examples: list[DPOExample] = []
    for index, row in enumerate(rows, start=1):
        try:
            examples.append(DPOExample.model_validate(row))
        except Exception as exc:
            raise QLoRAError(f"invalid DPO row {index} in {path}: {exc}") from exc
    if not examples:
        raise QLoRAError(f"DPO dataset is empty: {path}")
    return examples


def validate_stage_dataset(config: QLoRAConfig) -> int:
    """Validate the dataset for ``config.stage`` and return the row count."""

    if config.stage == "sft":
        return len(load_sft_dataset(config.dataset_path))
    return len(load_dpo_dataset(config.dataset_path))


def build_training_plan(config: QLoRAConfig) -> dict[str, Any]:
    """Validate config inputs and return a JSON-serializable dry-run plan."""

    n_examples = validate_stage_dataset(config)
    vram = estimate_vram_gb(config, config.model_params_billions)
    if not vram.fits_budget:
        raise QLoRAError(
            "estimated VRAM "
            f"{vram.total_gb:.2f} GiB exceeds budget {config.vram_limit_gb:.2f} GiB; "
            "lower max_seq_len, keep 4-bit NF4 + double quant, enable gradient "
            "checkpointing, or use paged_adamw_8bit"
        )
    if config.quantization_bits != 4:
        raise QLoRAError("8 GB QLoRA runs require quantization_bits=4 (NF4)")
    return {
        "stage": config.stage,
        "base_model": config.base_model,
        "dataset_path": config.dataset_path,
        "n_examples": n_examples,
        "output_dir": config.output_dir,
        "quantization": {
            "bits": config.quantization_bits,
            "quant_type": config.quant_type,
            "double_quant": config.double_quant,
        },
        "lora": {
            "r": config.lora_r,
            "alpha": config.lora_alpha,
            "dropout": config.lora_dropout,
            "target_modules": list(config.target_modules),
        },
        "train": {
            "max_seq_len": config.max_seq_len,
            "per_device_train_batch_size": config.per_device_train_batch_size,
            "gradient_accumulation_steps": config.gradient_accumulation_steps,
            "gradient_checkpointing": config.gradient_checkpointing,
            "optim": config.optim,
            "learning_rate": config.learning_rate,
            "num_train_epochs": config.num_train_epochs,
        },
        "vram": vram.model_dump(),
        "dry_run": True,
    }


def run_qlora_training(
    config: QLoRAConfig,
    *,
    dry_run: bool = False,
    record_report: Path | None = None,
) -> dict[str, Any]:
    """Validate and optionally launch SFT or DPO QLoRA training."""

    plan = build_training_plan(config)
    if dry_run:
        if record_report is not None:
            raise QLoRAError(
                "--record-report requires a live CUDA run; --dry-run cannot write a GPU report"
            )
        return plan
    _require_qlora_dependencies()
    if record_report is not None:
        _prepare_cuda_recording()
    started = time.perf_counter()
    train_metrics = _run_sft(config) if config.stage == "sft" else _run_dpo(config)
    elapsed = time.perf_counter() - started
    plan["dry_run"] = False
    plan["status"] = "completed"
    plan["elapsed_seconds"] = elapsed
    plan["train_metrics"] = train_metrics
    if record_report is not None:
        report_path = _write_verified_report(config, train_metrics, elapsed, record_report)
        plan["record_report"] = str(report_path)
    return plan


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for ``llm-router-qlora``."""

    parser = argparse.ArgumentParser(
        description="QLoRA SFT/DPO post-training with an 8 GB VRAM dry-run planner."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/qlora_8gb.yaml"))
    parser.add_argument("--dry-run", action="store_true", help="Validate only; do not train")
    parser.add_argument("--stage", choices=("sft", "dpo"), default=None)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--model-params-billions", type=float, default=None)
    parser.add_argument("--vram-limit-gb", type=float, default=None)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional short-run cap for a verified 8 GB recording",
    )
    parser.add_argument(
        "--record-report",
        type=Path,
        default=None,
        help="Write a measured CUDA/nvidia-smi Markdown report after live training",
    )
    args = parser.parse_args(argv)

    try:
        config = load_qlora_config(args.config)
        updates: dict[str, Any] = {}
        if args.stage is not None:
            updates["stage"] = args.stage
        if args.dataset is not None:
            updates["dataset_path"] = str(args.dataset)
        if args.output_dir is not None:
            updates["output_dir"] = str(args.output_dir)
        if args.base_model is not None:
            updates["base_model"] = args.base_model
        if args.model_params_billions is not None:
            updates["model_params_billions"] = args.model_params_billions
        if args.vram_limit_gb is not None:
            updates["vram_limit_gb"] = args.vram_limit_gb
        if args.max_steps is not None:
            updates["max_steps"] = args.max_steps
        if updates:
            config = config.model_copy(update=updates)
        plan = run_qlora_training(config, dry_run=args.dry_run, record_report=args.record_report)
    except (QLoRAError, QLoRADependencyError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from exc

    print(json.dumps(plan, indent=2, sort_keys=True))


def _load_yaml(text: str) -> Any:
    try:
        import yaml
    except ImportError as exc:
        raise QLoRAError(
            "PyYAML is required to read YAML configs. Install pyyaml or pass a JSON config."
        ) from exc
    return yaml.safe_load(text)


def _read_jsonl(path: Path | str) -> list[Mapping[str, Any]]:
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise QLoRAError(f"dataset file not found: {dataset_path}")
    rows: list[Mapping[str, Any]] = []
    with dataset_path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise QLoRAError(f"invalid JSON on line {line_no} of {dataset_path}") from exc
            if not isinstance(payload, dict):
                raise QLoRAError(f"line {line_no} of {dataset_path} must be a JSON object")
            rows.append(payload)
    return rows


def _hidden_and_layers(params_billions: float) -> tuple[int, int]:
    scale = (params_billions / 3.8) ** 0.5
    hidden = max(512, int(round(3072 * scale / 64.0) * 64))
    layers = max(8, round(28 * (params_billions / 3.8) ** 0.4))
    return hidden, layers


def _weight_bytes_per_param(config: QLoRAConfig) -> float:
    bytes_per = config.quantization_bits / 8.0
    if config.quantization_bits > 8:
        return bytes_per
    if config.double_quant:
        # 8-bit first-level scales plus a fp32 second-level scale every 256 blocks.
        return bytes_per + (1.0 / 64.0) + (4.0 / (64.0 * 256.0))
    return bytes_per + (4.0 / 64.0)


def _lora_param_count(config: QLoRAConfig, *, hidden: int, layers: int) -> int:
    # Square projection approximation: each target stores A (r x hidden) and B.
    return layers * len(config.target_modules) * 2 * hidden * config.lora_r


def _optimizer_bytes_per_param(optim: str) -> float:
    if "8bit" in optim:
        return 2.0
    if optim == "paged_adamw_32bit":
        return 8.0
    return 8.0


def _activation_bytes(config: QLoRAConfig, *, hidden: int, layers: int) -> float:
    batch = config.per_device_train_batch_size
    seq = config.max_seq_len
    bytes_per = 2.0
    stored_inputs = batch * seq * hidden * layers * bytes_per
    working_layers = 1 if config.gradient_checkpointing else layers
    working = batch * seq * hidden * working_layers * 12 * bytes_per
    vocab = 128_000
    logits = batch * seq * vocab * bytes_per
    dpo_factor = 2.0 if config.stage == "dpo" else 1.0
    return (stored_inputs + working + logits) * dpo_factor


def _overhead_bytes(weight_bytes: float, activation_bytes: float, config: QLoRAConfig) -> float:
    cuda_context = 0.90 * _GIB
    fragmentation = 0.08 * (weight_bytes + activation_bytes)
    dpo_ref = 0.35 * weight_bytes if config.stage == "dpo" else 0.0
    return cuda_context + fragmentation + dpo_ref


def _require_qlora_dependencies() -> None:
    missing: list[str] = []
    for module_name in ("torch", "transformers", "peft", "trl", "bitsandbytes", "datasets"):
        try:
            __import__(module_name)
        except ImportError:
            missing.append(module_name)
    if missing:
        raise QLoRADependencyError(
            "missing optional QLoRA packages: " + ", ".join(missing) + ".\n" + _QLORA_EXTRA_HINT
        )


def _bnb_config(config: QLoRAConfig) -> Any:
    import torch
    from transformers import BitsAndBytesConfig

    compute_dtype = torch.bfloat16 if config.bf16 else torch.float16
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=config.quant_type,
        bnb_4bit_use_double_quant=config.double_quant,
        bnb_4bit_compute_dtype=compute_dtype,
    )


def _lora_config(config: QLoRAConfig) -> Any:
    from peft import LoraConfig, TaskType

    return LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=list(config.target_modules),
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )


def _sft_records(config: QLoRAConfig) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for example in load_sft_dataset(config.dataset_path):
        if example.messages:
            records.append({"messages": example.messages})
        else:
            records.append(
                {
                    "messages": [
                        {"role": "user", "content": example.prompt or ""},
                        {"role": "assistant", "content": example.completion or ""},
                    ]
                }
            )
    return records


def _run_sft(config: QLoRAConfig) -> dict[str, Any]:
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
    from trl import SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(config.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        config.base_model,
        quantization_config=_bnb_config(config),
        device_map="auto",
    )
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    dataset = Dataset.from_list(_sft_records(config))
    args = TrainingArguments(
        output_dir=config.output_dir,
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        num_train_epochs=config.num_train_epochs,
        warmup_ratio=config.warmup_ratio,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        optim=config.optim,
        bf16=config.bf16,
        gradient_checkpointing=config.gradient_checkpointing,
        report_to=[],
        seed=config.seed,
        remove_unused_columns=False,
        max_steps=config.max_steps,
    )
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=_lora_config(config),
    )
    try:
        result = trainer.train()
        trainer.save_model(config.output_dir)
        tokenizer.save_pretrained(config.output_dir)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            raise QLoRAError(
                "CUDA OOM during SFT. Re-run with --dry-run, cut max_seq_len, "
                "keep batch size 1, and confirm gradient_checkpointing=true. "
                "See docs/qlora-8gb-vram-guide.md."
            ) from exc
        raise
    return _trainer_metrics(trainer, result)


def _run_dpo(config: QLoRAConfig) -> dict[str, Any]:
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    tokenizer = AutoTokenizer.from_pretrained(config.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        config.base_model,
        quantization_config=_bnb_config(config),
        device_map="auto",
    )
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    rows = [
        {"prompt": item.prompt, "chosen": item.chosen, "rejected": item.rejected}
        for item in load_dpo_dataset(config.dataset_path)
    ]
    dataset = Dataset.from_list(rows)
    args = DPOConfig(
        output_dir=config.output_dir,
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        num_train_epochs=config.num_train_epochs,
        warmup_ratio=config.warmup_ratio,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        optim=config.optim,
        bf16=config.bf16,
        gradient_checkpointing=config.gradient_checkpointing,
        report_to=[],
        seed=config.seed,
        max_length=config.max_seq_len,
        remove_unused_columns=False,
        max_steps=config.max_steps,
    )
    trainer = DPOTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=_lora_config(config),
    )
    try:
        result = trainer.train()
        trainer.save_model(config.output_dir)
        tokenizer.save_pretrained(config.output_dir)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            raise QLoRAError(
                "CUDA OOM during DPO. DPO keeps chosen and rejected forwards; "
                "lower max_seq_len first. See docs/qlora-8gb-vram-guide.md."
            ) from exc
        raise
    return _trainer_metrics(trainer, result)


def _trainer_metrics(trainer: Any, result: Any) -> dict[str, Any]:
    history = list(getattr(getattr(trainer, "state", None), "log_history", []) or [])
    metrics = dict(getattr(result, "metrics", {}) or {})
    tokens_per_second = metrics.get("train_tokens_per_second")
    return {
        "log_history": history,
        "metrics": metrics,
        "tokens_per_second": None if tokens_per_second is None else float(tokens_per_second),
    }


def _prepare_cuda_recording() -> None:
    try:
        import torch
    except ImportError as exc:
        raise QLoRAError("torch is required to record a QLoRA GPU report") from exc
    if not torch.cuda.is_available():
        raise QLoRAError(
            "--record-report requires a real NVIDIA GPU with CUDA. "
            "Use --dry-run on CPU-only machines."
        )
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()


def _write_verified_report(
    config: QLoRAConfig,
    train_metrics: Mapping[str, Any],
    elapsed_seconds: float,
    path: Path,
) -> Path:
    from llm_router.training.qlora_report import (
        QLoRARunReport,
        collect_cuda_metrics,
        loss_curve_from_log_history,
        write_qlora_report,
    )

    cuda = collect_cuda_metrics()
    history = train_metrics.get("log_history", [])
    if not isinstance(history, list):
        history = []
    report = QLoRARunReport(
        gpu_name=str(cuda["gpu_name"]),
        driver_version=str(cuda["driver_version"]),
        cuda_version=str(cuda["cuda_version"]),
        peak_memory_allocated_bytes=int(cuda["peak_memory_allocated_bytes"]),
        nvidia_smi_memory_used_mib=cuda.get("nvidia_smi_memory_used_mib"),
        nvidia_smi_memory_total_mib=cuda.get("nvidia_smi_memory_total_mib"),
        nvidia_smi_raw=str(cuda.get("nvidia_smi_raw", "")),
        loss_curve=loss_curve_from_log_history(history),
        tokens_per_second=train_metrics.get("tokens_per_second"),
        elapsed_seconds=elapsed_seconds,
        stage=config.stage,
        base_model=config.base_model,
        output_dir=config.output_dir,
    )
    return write_qlora_report(report, path)


if __name__ == "__main__":
    main()
