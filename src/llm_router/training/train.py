"""Cost-sensitive router training with early stopping and optional MLflow."""

from __future__ import annotations

import json
import os
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from llm_router.training.dataset import RoutingExample
from llm_router.training.model import BackboneMode, RouterClassifier


class CostSensitiveBCELoss(nn.Module):
    """Asymmetric binary cross-entropy for local-sufficiency routing.

    Let ``z`` be the logit, ``p = sigmoid(z)``, and ``y = 1`` when the local
    tier is sufficient. The per-example loss is

    ``L = -[fn_weight * y * log(p) + fp_weight * (1 - y) * log(1 - p)]``.

    ``fp_weight`` (default 2.0) penalizes false-positive local routing more
    heavily than ``fn_weight`` (default 1.0) penalizes an unnecessary frontier
    call. Ranking can still be thresholded later with a Pareto ``tau``.
    """

    def __init__(self, fp_weight: float = 2.0, fn_weight: float = 1.0) -> None:
        super().__init__()
        if fp_weight <= 0.0 or fn_weight <= 0.0:
            raise ValueError("fp_weight and fn_weight must be positive")
        self.fp_weight = fp_weight
        self.fn_weight = fn_weight

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        if logits.shape != targets.shape:
            raise ValueError(
                f"logits shape {tuple(logits.shape)} != targets {tuple(targets.shape)}"
            )
        targets = targets.to(dtype=logits.dtype)
        log_p = nn.functional.logsigmoid(logits)
        log_not_p = nn.functional.logsigmoid(-logits)
        per_example = -(
            self.fn_weight * targets * log_p + self.fp_weight * (1.0 - targets) * log_not_p
        )
        return per_example.mean()


@dataclass(slots=True)
class TrainConfig:
    """Reproducible training hyperparameters."""

    mode: BackboneMode = "tiny"
    backbone: str = "tiny"
    seed: int = 13
    epochs: int = 12
    batch_size: int = 32
    learning_rate: float = 2e-3
    weight_decay: float = 0.01
    patience: int = 4
    fp_weight: float = 2.0
    fn_weight: float = 1.0
    vocab_size: int = 4096
    max_length: int = 96
    embed_dim: int = 64
    hidden_dim: int = 64
    dropout: float = 0.1
    mlflow_enabled: bool = False
    mlflow_experiment: str = "llm-router"
    mlflow_tracking_uri: str | None = None
    output_dir: str = "models/tiny-router"


@dataclass(slots=True)
class TrainResult:
    """Best checkpoint and validation traces from ``train_router``."""

    model: RouterClassifier
    best_val_loss: float
    best_epoch: int
    history: list[dict[str, float]]
    checkpoint_path: Path
    config: TrainConfig


class _PromptDataset(Dataset[tuple[str, float]]):
    def __init__(self, records: Sequence[RoutingExample]) -> None:
        self._records = list(records)

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> tuple[str, float]:
        record = self._records[index]
        return record.prompt, float(record.local_sufficient)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for deterministic CPU runs."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)
    os.environ["PYTHONHASHSEED"] = str(seed)


def train_router(
    train_records: Sequence[RoutingExample],
    val_records: Sequence[RoutingExample],
    config: TrainConfig | None = None,
) -> TrainResult:
    """Train a router, keep the best validation checkpoint, optionally log MLflow."""

    cfg = config or TrainConfig()
    if not train_records or not val_records:
        raise ValueError("train_records and val_records must be non-empty")

    seed_everything(cfg.seed)
    device = torch.device("cpu")
    model = RouterClassifier(
        mode=cfg.mode,
        backbone=cfg.backbone,
        vocab_size=cfg.vocab_size,
        max_length=cfg.max_length,
        embed_dim=cfg.embed_dim,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
    ).to(device)
    criterion = CostSensitiveBCELoss(fp_weight=cfg.fp_weight, fn_weight=cfg.fn_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    train_loader = _loader(train_records, batch_size=cfg.batch_size, shuffle=True, seed=cfg.seed)
    val_loader = _loader(val_records, batch_size=cfg.batch_size, shuffle=False, seed=cfg.seed)

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "router.pt"

    history: list[dict[str, float]] = []
    best_val = float("inf")
    best_epoch = 0
    stale = 0
    mlflow_run = _start_mlflow(cfg)

    try:
        for epoch in range(1, cfg.epochs + 1):
            train_loss = _run_epoch(
                model,
                train_loader,
                criterion,
                device=device,
                optimizer=optimizer,
            )
            val_loss = _run_epoch(
                model,
                val_loader,
                criterion,
                device=device,
                optimizer=None,
            )
            history.append({"epoch": float(epoch), "train_loss": train_loss, "val_loss": val_loss})
            _mlflow_log_metrics(mlflow_run, {"train_loss": train_loss, "val_loss": val_loss}, epoch)

            if val_loss + 1e-6 < best_val:
                best_val = val_loss
                best_epoch = epoch
                stale = 0
                _save_checkpoint(model, cfg, checkpoint_path)
            else:
                stale += 1
                if stale >= cfg.patience:
                    break
    finally:
        _end_mlflow(mlflow_run)

    if not checkpoint_path.is_file():
        _save_checkpoint(model, cfg, checkpoint_path)
    restored = load_checkpoint(checkpoint_path)
    return TrainResult(
        model=restored,
        best_val_loss=best_val,
        best_epoch=best_epoch,
        history=history,
        checkpoint_path=checkpoint_path,
        config=cfg,
    )


def load_checkpoint(path: str | Path) -> RouterClassifier:
    """Restore a ``RouterClassifier`` saved by ``train_router``."""

    checkpoint_path = Path(path)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"invalid checkpoint: {checkpoint_path}")
    config_payload = payload.get("config", {})
    if not isinstance(config_payload, dict):
        raise ValueError("checkpoint config is missing")
    model = RouterClassifier(
        mode=config_payload.get("mode", "tiny"),
        backbone=str(config_payload.get("backbone", "tiny")),
        vocab_size=int(config_payload.get("vocab_size", 4096)),
        max_length=int(config_payload.get("max_length", 96)),
        embed_dim=int(config_payload.get("embed_dim", 64)),
        hidden_dim=int(config_payload.get("hidden_dim", 64)),
        dropout=float(config_payload.get("dropout", 0.1)),
    )
    state = payload.get("state_dict")
    if not isinstance(state, dict):
        raise ValueError("checkpoint state_dict is missing")
    model.load_state_dict(state)
    model.eval()
    return model


def collect_logits(
    model: RouterClassifier, records: Sequence[RoutingExample]
) -> tuple[Tensor, Tensor]:
    """Return CPU logits and labels for a record list."""

    prompts = [record.prompt for record in records]
    labels = torch.tensor(
        [float(record.local_sufficient) for record in records], dtype=torch.float32
    )
    logits = model.predict_logits(prompts)
    return logits, labels


def _loader(
    records: Sequence[RoutingExample],
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader[tuple[str, float]]:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        _PromptDataset(records),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        collate_fn=_collate,
    )


def _collate(batch: Sequence[tuple[str, float]]) -> tuple[list[str], Tensor]:
    prompts = [item[0] for item in batch]
    labels = torch.tensor([item[1] for item in batch], dtype=torch.float32)
    return prompts, labels


def _run_epoch(
    model: RouterClassifier,
    loader: DataLoader[tuple[str, float]],
    criterion: CostSensitiveBCELoss,
    *,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
) -> float:
    train = optimizer is not None
    model.train(train)
    total_loss = 0.0
    total_count = 0
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for prompts, labels in loader:
            input_ids, attention_mask = model.encode(prompts)
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            batch_size = int(labels.shape[0])
            total_loss += float(loss.item()) * batch_size
            total_count += batch_size
    if total_count == 0:
        raise ValueError("empty data loader")
    return total_loss / total_count


def _save_checkpoint(model: RouterClassifier, config: TrainConfig, path: Path) -> None:
    payload = {
        "state_dict": model.state_dict(),
        "config": {
            "mode": config.mode,
            "backbone": config.backbone,
            "vocab_size": config.vocab_size,
            "max_length": config.max_length,
            "embed_dim": config.embed_dim,
            "hidden_dim": config.hidden_dim,
            "dropout": config.dropout,
        },
    }
    torch.save(payload, path)
    meta_path = path.with_suffix(".train.json")
    meta_path.write_text(json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8")


def _start_mlflow(config: TrainConfig) -> Any | None:
    if not config.mlflow_enabled:
        return None
    try:
        import mlflow
    except ImportError:
        return None
    try:
        if config.mlflow_tracking_uri:
            mlflow.set_tracking_uri(config.mlflow_tracking_uri)
        mlflow.set_experiment(config.mlflow_experiment)
        run = mlflow.start_run()
        mlflow.log_params(
            {
                "mode": config.mode,
                "backbone": config.backbone,
                "seed": config.seed,
                "epochs": config.epochs,
                "batch_size": config.batch_size,
                "learning_rate": config.learning_rate,
                "fp_weight": config.fp_weight,
                "fn_weight": config.fn_weight,
                "vocab_size": config.vocab_size,
                "max_length": config.max_length,
            }
        )
        return run
    except Exception:
        return None


def _mlflow_log_metrics(run: Any | None, metrics: dict[str, float], step: int) -> None:
    if run is None:
        return
    try:
        import mlflow

        mlflow.log_metrics(metrics, step=step)
    except Exception:
        return


def _end_mlflow(run: Any | None) -> None:
    if run is None:
        return
    try:
        import mlflow

        mlflow.end_run()
    except Exception:
        return
