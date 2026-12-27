"""Post-hoc temperature scaling and calibration metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn


def _as_float_tensor(values: Tensor | Sequence[float]) -> Tensor:
    if isinstance(values, Tensor):
        return values.detach().to(dtype=torch.float32).reshape(-1)
    return torch.tensor(list(values), dtype=torch.float32)


class TemperatureScaler(nn.Module):
    """Learn a scalar temperature ``T > 0`` on validation logits.

    Calibrated probability is ``sigmoid(logit / T)``. ``T`` is fit with L-BFGS
    by minimizing binary negative log-likelihood on a held-out validation set.
    Ranking is unchanged; only the probability scale moves.
    """

    def __init__(self, initial_temperature: float = 1.5) -> None:
        super().__init__()
        if initial_temperature <= 0.0:
            raise ValueError("initial_temperature must be positive")
        self.log_temperature = nn.Parameter(
            torch.log(torch.tensor([initial_temperature], dtype=torch.float32))
        )

    @property
    def temperature(self) -> Tensor:
        # Keep T in a stable range. Unconstrained NLL on already-correct logits
        # otherwise drives T toward 0 and saturates every probability to {0, 1}.
        return self.log_temperature.exp().clamp(min=0.05, max=20.0)

    def forward(self, logits: Tensor) -> Tensor:
        return logits / self.temperature

    def fit(
        self,
        logits: Tensor | Sequence[float],
        labels: Tensor | Sequence[float],
        *,
        max_iter: int = 50,
    ) -> float:
        """Fit ``T`` on validation logits. Returns the learned temperature."""

        logit_tensor = _as_float_tensor(logits)
        label_tensor = _as_float_tensor(labels)
        if logit_tensor.numel() != label_tensor.numel():
            raise ValueError("logits and labels must have the same length")
        if logit_tensor.numel() == 0:
            raise ValueError("cannot fit temperature on an empty validation set")

        self.train()
        optimizer = torch.optim.LBFGS([self.log_temperature], lr=0.1, max_iter=max_iter)
        criterion = nn.BCEWithLogitsLoss()

        def closure() -> Tensor:
            optimizer.zero_grad()
            loss = criterion(self.forward(logit_tensor), label_tensor)
            if not isinstance(loss, Tensor):
                raise TypeError("calibration loss must be a tensor")
            loss.backward()  # type: ignore[no-untyped-call]
            return loss

        optimizer.step(closure)  # type: ignore[no-untyped-call]
        self.eval()
        return float(self.temperature.detach().item())

    def calibrate_probs(self, logits: Tensor | Sequence[float]) -> Tensor:
        """Return calibrated ``P(local_sufficient)`` values."""

        self.eval()
        with torch.no_grad():
            scaled = self.forward(_as_float_tensor(logits))
            return torch.sigmoid(scaled)


@dataclass(frozen=True, slots=True)
class ReliabilityBin:
    """One equal-width reliability diagram bin."""

    bin_index: int
    lower: float
    upper: float
    count: int
    confidence: float
    accuracy: float


def reliability_bins(
    probs: Tensor | Sequence[float],
    labels: Tensor | Sequence[float],
    n_bins: int = 10,
) -> list[ReliabilityBin]:
    """Return equal-width reliability bins over ``[0, 1]``."""

    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    prob_tensor = _as_float_tensor(probs).clamp(0.0, 1.0)
    label_tensor = _as_float_tensor(labels)
    if prob_tensor.numel() != label_tensor.numel():
        raise ValueError("probs and labels must have the same length")

    bins: list[ReliabilityBin] = []
    edges = torch.linspace(0.0, 1.0, n_bins + 1)
    for index in range(n_bins):
        lower = float(edges[index].item())
        upper = float(edges[index + 1].item())
        if index == n_bins - 1:
            mask = (prob_tensor >= lower) & (prob_tensor <= upper)
        else:
            mask = (prob_tensor >= lower) & (prob_tensor < upper)
        count = int(mask.sum().item())
        if count == 0:
            confidence = 0.0
            accuracy = 0.0
        else:
            confidence = float(prob_tensor[mask].mean().item())
            accuracy = float(label_tensor[mask].mean().item())
        bins.append(
            ReliabilityBin(
                bin_index=index,
                lower=lower,
                upper=upper,
                count=count,
                confidence=confidence,
                accuracy=accuracy,
            )
        )
    return bins


def expected_calibration_error(
    probs: Tensor | Sequence[float],
    labels: Tensor | Sequence[float],
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error with equal-width bins."""

    bins = reliability_bins(probs, labels, n_bins=n_bins)
    total = sum(item.count for item in bins)
    if total == 0:
        raise ValueError("cannot compute ECE on empty inputs")
    error = 0.0
    for item in bins:
        if item.count == 0:
            continue
        error += (item.count / total) * abs(item.accuracy - item.confidence)
    return error


def brier_score(probs: Tensor | Sequence[float], labels: Tensor | Sequence[float]) -> float:
    """Mean squared error between predicted probabilities and binary labels."""

    prob_tensor = _as_float_tensor(probs)
    label_tensor = _as_float_tensor(labels)
    if prob_tensor.numel() != label_tensor.numel():
        raise ValueError("probs and labels must have the same length")
    if prob_tensor.numel() == 0:
        raise ValueError("cannot compute Brier score on empty inputs")
    return float(torch.mean((prob_tensor - label_tensor) ** 2).item())
