"""Cost-quality Pareto evaluation, baseline comparison, and report writing."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from llm_router.config import Settings
from llm_router.routing.heuristic import HeuristicRouter
from llm_router.schemas import ChatMessage
from llm_router.training.dataset import RoutingExample

DEFAULT_THRESHOLDS: tuple[float, ...] = tuple(
    round(value, 2) for value in np.linspace(0.05, 0.95, 19)
)


@dataclass(frozen=True, slots=True)
class Pricing:
    """USD prices per 1M tokens for the local and frontier tiers."""

    local_input_price_per_1m: float = 0.05
    local_output_price_per_1m: float = 0.08
    frontier_input_price_per_1m: float = 0.15
    frontier_output_price_per_1m: float = 0.60

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> Pricing:
        cfg = settings or Settings()
        return cls(
            local_input_price_per_1m=cfg.local_input_price_per_1m,
            local_output_price_per_1m=cfg.local_output_price_per_1m,
            frontier_input_price_per_1m=cfg.frontier_input_price_per_1m,
            frontier_output_price_per_1m=cfg.frontier_output_price_per_1m,
        )


@dataclass(frozen=True, slots=True)
class ParetoPoint:
    """One threshold on the cost-quality curve."""

    threshold: float
    local_rate: float
    cost_savings_pct: float
    quality_retention_pct: float
    auroc: float
    f1: float
    mean_quality: float
    mean_cost_usd: float


@dataclass(frozen=True, slots=True)
class PolicySummary:
    """Aggregate metrics for a named routing policy."""

    name: str
    local_rate: float
    cost_savings_pct: float
    quality_retention_pct: float
    auroc: float | None
    f1: float | None
    mean_quality: float
    mean_cost_usd: float
    threshold: float | None = None


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Full Pareto report plus baseline comparisons."""

    n_examples: int
    auroc: float
    f1_at_optimal: float
    optimal_threshold: float
    min_quality_retention: float
    curve: tuple[ParetoPoint, ...]
    learned: PolicySummary
    always_frontier: PolicySummary
    always_local: PolicySummary
    heuristic: PolicySummary
    ece: float | None = None
    brier: float | None = None
    temperature: float | None = None


def example_cost_usd(record: RoutingExample, *, local: bool, pricing: Pricing) -> float:
    prompt = record.prompt_tokens / 1_000_000.0
    completion = record.completion_tokens / 1_000_000.0
    if local:
        return (
            prompt * pricing.local_input_price_per_1m
            + completion * pricing.local_output_price_per_1m
        )
    return (
        prompt * pricing.frontier_input_price_per_1m
        + completion * pricing.frontier_output_price_per_1m
    )


def compute_pareto_curve(
    probs: Sequence[float],
    records: Sequence[RoutingExample],
    pricing: Pricing | None = None,
    thresholds: Sequence[float] | None = None,
) -> list[ParetoPoint]:
    """Sweep ``tau`` and return local rate, savings, quality retention, AUROC, F1."""

    if len(probs) != len(records):
        raise ValueError("probs and records must have the same length")
    if not records:
        raise ValueError("cannot compute a Pareto curve on an empty set")

    prices = pricing or Pricing()
    taus = list(thresholds) if thresholds is not None else list(DEFAULT_THRESHOLDS)
    labels = [record.local_sufficient for record in records]
    auroc = _safe_auroc(labels, probs)
    frontier_quality = float(np.mean([record.frontier_quality for record in records]))
    frontier_cost = float(
        np.mean([example_cost_usd(record, local=False, pricing=prices) for record in records])
    )

    curve: list[ParetoPoint] = []
    for tau in taus:
        routed_local = [prob >= tau for prob in probs]
        qualities = [
            record.local_quality if choose_local else record.frontier_quality
            for record, choose_local in zip(records, routed_local, strict=True)
        ]
        costs = [
            example_cost_usd(record, local=choose_local, pricing=prices)
            for record, choose_local in zip(records, routed_local, strict=True)
        ]
        mean_quality = float(np.mean(qualities))
        mean_cost = float(np.mean(costs))
        local_rate = float(np.mean(routed_local))
        savings = (
            0.0 if frontier_cost <= 0.0 else (frontier_cost - mean_cost) / frontier_cost * 100.0
        )
        retention = 100.0 if frontier_quality <= 0.0 else mean_quality / frontier_quality * 100.0
        preds = [1 if choose_local else 0 for choose_local in routed_local]
        f1 = float(f1_score(labels, preds, zero_division=0))
        curve.append(
            ParetoPoint(
                threshold=float(tau),
                local_rate=local_rate,
                cost_savings_pct=savings,
                quality_retention_pct=retention,
                auroc=auroc,
                f1=f1,
                mean_quality=mean_quality,
                mean_cost_usd=mean_cost,
            )
        )
    return curve


def select_optimal_threshold(
    curve: Sequence[ParetoPoint],
    min_quality_retention: float = 0.95,
) -> ParetoPoint:
    """Pick the max-savings point that still keeps quality retention.

    ``min_quality_retention`` is a fraction (0.95 = 95%). Curve points store
    retention as a percentage.
    """

    if not curve:
        raise ValueError("cannot select a threshold from an empty curve")
    min_pct = (
        min_quality_retention * 100.0 if min_quality_retention <= 1.0 else min_quality_retention
    )
    eligible = [point for point in curve if point.quality_retention_pct + 1e-9 >= min_pct]
    if eligible:
        return max(eligible, key=lambda point: (point.cost_savings_pct, point.threshold))
    return max(curve, key=lambda point: (point.quality_retention_pct, point.cost_savings_pct))


def heuristic_probs(records: Sequence[RoutingExample], *, threshold: float = 0.65) -> list[float]:
    """Score benchmark prompts with the Phase 0 ``HeuristicRouter``."""

    router = HeuristicRouter(threshold=threshold)
    probs: list[float] = []
    for record in records:
        decision = router.score([ChatMessage(role="user", content=record.prompt)])
        probs.append(decision.calibrated_prob)
    return probs


def summarize_policy(
    name: str,
    records: Sequence[RoutingExample],
    routed_local: Sequence[bool],
    pricing: Pricing,
    *,
    probs: Sequence[float] | None = None,
    threshold: float | None = None,
) -> PolicySummary:
    if len(routed_local) != len(records):
        raise ValueError("routed_local and records must have the same length")
    qualities = [
        record.local_quality if choose_local else record.frontier_quality
        for record, choose_local in zip(records, routed_local, strict=True)
    ]
    costs = [
        example_cost_usd(record, local=choose_local, pricing=pricing)
        for record, choose_local in zip(records, routed_local, strict=True)
    ]
    frontier_quality = float(np.mean([record.frontier_quality for record in records]))
    frontier_cost = float(
        np.mean([example_cost_usd(record, local=False, pricing=pricing) for record in records])
    )
    mean_quality = float(np.mean(qualities))
    mean_cost = float(np.mean(costs))
    labels = [record.local_sufficient for record in records]
    auroc: float | None = None
    f1: float | None = None
    if probs is not None:
        auroc = _safe_auroc(labels, probs)
        cut = 0.5 if threshold is None else threshold
        preds = [1 if prob >= cut else 0 for prob in probs]
        f1 = float(f1_score(labels, preds, zero_division=0))
    savings = 0.0 if frontier_cost <= 0.0 else (frontier_cost - mean_cost) / frontier_cost * 100.0
    retention = 100.0 if frontier_quality <= 0.0 else mean_quality / frontier_quality * 100.0
    return PolicySummary(
        name=name,
        local_rate=float(np.mean(routed_local)),
        cost_savings_pct=savings,
        quality_retention_pct=retention,
        auroc=auroc,
        f1=f1,
        mean_quality=mean_quality,
        mean_cost_usd=mean_cost,
        threshold=threshold,
    )


def evaluate_router(
    probs: Sequence[float],
    records: Sequence[RoutingExample],
    *,
    pricing: Pricing | None = None,
    thresholds: Sequence[float] | None = None,
    min_quality_retention: float = 0.95,
    heuristic_threshold: float = 0.65,
    ece: float | None = None,
    brier: float | None = None,
    temperature: float | None = None,
) -> EvaluationReport:
    """Compare the learned router against always-frontier, always-local, and heuristic."""

    prices = pricing or Pricing()
    curve = compute_pareto_curve(probs, records, prices, thresholds=thresholds)
    optimal = select_optimal_threshold(curve, min_quality_retention=min_quality_retention)
    learned_local = [prob >= optimal.threshold for prob in probs]
    heuristic = heuristic_probs(records, threshold=heuristic_threshold)
    heuristic_local = [prob >= heuristic_threshold for prob in heuristic]

    learned = summarize_policy(
        "learned_router",
        records,
        learned_local,
        prices,
        probs=probs,
        threshold=optimal.threshold,
    )
    always_frontier = summarize_policy(
        "always_frontier",
        records,
        [False] * len(records),
        prices,
    )
    always_local = summarize_policy(
        "always_local",
        records,
        [True] * len(records),
        prices,
    )
    heuristic_summary = summarize_policy(
        "heuristic_router",
        records,
        heuristic_local,
        prices,
        probs=heuristic,
        threshold=heuristic_threshold,
    )
    labels = [record.local_sufficient for record in records]
    return EvaluationReport(
        n_examples=len(records),
        auroc=_safe_auroc(labels, probs),
        f1_at_optimal=optimal.f1,
        optimal_threshold=optimal.threshold,
        min_quality_retention=min_quality_retention,
        curve=tuple(curve),
        learned=learned,
        always_frontier=always_frontier,
        always_local=always_local,
        heuristic=heuristic_summary,
        ece=ece,
        brier=brier,
        temperature=temperature,
    )


def write_evaluation_report(
    report: EvaluationReport,
    output_dir: str | Path,
    *,
    stem: str = "router_baseline",
) -> tuple[Path, Path]:
    """Write JSON and Markdown evaluation reports."""

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / f"{stem}.json"
    md_path = directory / f"{stem}.md"
    json_path.write_text(json.dumps(_report_to_dict(report), indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_report_to_markdown(report), encoding="utf-8")
    return json_path, md_path


def run_regression_gate(
    report: EvaluationReport,
    *,
    min_quality_retention: float = 0.95,
    min_auroc: float = 0.75,
    min_cost_savings_pct: float = 5.0,
) -> None:
    """Fail if the learned policy misses the CI Pareto bar."""

    min_pct = (
        min_quality_retention * 100.0 if min_quality_retention <= 1.0 else min_quality_retention
    )
    failures: list[str] = []
    if report.learned.quality_retention_pct + 1e-9 < min_pct:
        failures.append(
            f"quality_retention_pct={report.learned.quality_retention_pct:.2f} < {min_pct:.2f}"
        )
    if report.auroc + 1e-9 < min_auroc:
        failures.append(f"auroc={report.auroc:.3f} < {min_auroc:.3f}")
    if report.learned.cost_savings_pct + 1e-9 < min_cost_savings_pct:
        failures.append(
            f"cost_savings_pct={report.learned.cost_savings_pct:.2f} < {min_cost_savings_pct:.2f}"
        )
    if report.learned.quality_retention_pct + 1e-9 < report.always_local.quality_retention_pct:
        failures.append("learned router retained less quality than always-local")
    if failures:
        raise AssertionError("Pareto regression gate failed: " + "; ".join(failures))


def _safe_auroc(labels: Sequence[int], probs: Sequence[float]) -> float:
    unique = set(labels)
    if len(unique) < 2:
        return 0.5
    return float(roc_auc_score(labels, probs))


def _report_to_dict(report: EvaluationReport) -> dict[str, object]:
    return {
        "n_examples": report.n_examples,
        "auroc": report.auroc,
        "f1_at_optimal": report.f1_at_optimal,
        "optimal_threshold": report.optimal_threshold,
        "min_quality_retention": report.min_quality_retention,
        "ece": report.ece,
        "brier": report.brier,
        "temperature": report.temperature,
        "learned": asdict(report.learned),
        "always_frontier": asdict(report.always_frontier),
        "always_local": asdict(report.always_local),
        "heuristic": asdict(report.heuristic),
        "curve": [asdict(point) for point in report.curve],
    }


def _report_to_markdown(report: EvaluationReport) -> str:
    def row(policy: PolicySummary) -> str:
        auroc = "n/a" if policy.auroc is None else f"{policy.auroc:.3f}"
        f1 = "n/a" if policy.f1 is None else f"{policy.f1:.3f}"
        tau = "n/a" if policy.threshold is None else f"{policy.threshold:.2f}"
        return (
            f"| {policy.name} | {tau} | {policy.local_rate:.3f} | "
            f"{policy.cost_savings_pct:.2f} | {policy.quality_retention_pct:.2f} | "
            f"{auroc} | {f1} |"
        )

    lines = [
        "# Router baseline evaluation",
        "",
        f"- Examples: {report.n_examples}",
        f"- AUROC: {report.auroc:.3f}",
        f"- Optimal tau: {report.optimal_threshold:.2f}",
        f"- Minimum quality retention: {report.min_quality_retention:.2f}",
    ]
    if report.temperature is not None:
        lines.append(f"- Temperature: {report.temperature:.4f}")
    if report.ece is not None:
        lines.append(f"- ECE: {report.ece:.4f}")
    if report.brier is not None:
        lines.append(f"- Brier: {report.brier:.4f}")
    lines.extend(
        [
            "",
            "| Policy | tau | local_rate | cost_savings_pct | quality_retention_pct | AUROC | F1 |",
            "| --- | --- | --- | --- | --- | --- | --- |",
            row(report.learned),
            row(report.always_frontier),
            row(report.always_local),
            row(report.heuristic),
            "",
            "## Pareto curve",
            "",
            "| tau | local_rate | cost_savings_pct | quality_retention_pct | F1 |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for point in report.curve:
        lines.append(
            f"| {point.threshold:.2f} | {point.local_rate:.3f} | "
            f"{point.cost_savings_pct:.2f} | {point.quality_retention_pct:.2f} | {point.f1:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)
