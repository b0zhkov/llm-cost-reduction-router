"""Live OpenAI-compatible empirical evaluation harness (EN + BG).

This module never invents quality numbers. ``--dry-run`` validates the dataset
and prints a cost *estimate* from configurable prices and whitespace token
counts. Live mode calls cheap/strong (and optional judge) endpoints and writes
measured latency, TTFT, tokens, USD cost, and judge scores.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

DEFAULT_DATASET = Path("data/real_world_prompts_en_bg.jsonl")
DEFAULT_RESULTS = Path("eval/live/results.jsonl")
DEFAULT_REPORT = Path("docs/live-benchmark-report.md")
JUDGE_SYSTEM = (
    "You are a strict bilingual evaluator. Score the assistant answer from 1 to 5. "
    'Return JSON only: {"score": <int 1-5>, "rationale": <short string>}.'
)


class LiveEvalError(ValueError):
    """Raised when dataset, config, or judge output is invalid."""


@dataclass(frozen=True, slots=True)
class LivePrompt:
    id: str
    language: str
    difficulty: str
    domain: str
    task: str
    prompt: str


@dataclass(frozen=True, slots=True)
class EndpointConfig:
    base_url: str
    api_key: str
    model: str
    input_price_per_1m: float
    output_price_per_1m: float
    timeout_seconds: float = 120.0


@dataclass(slots=True)
class CallMeasurement:
    text: str
    latency_seconds: float
    ttft_seconds: float | None
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    streamed: bool
    error: str | None = None


def default_dataset_path() -> Path:
    candidates = (
        Path.cwd() / DEFAULT_DATASET,
        Path(__file__).resolve().parents[2] / DEFAULT_DATASET,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def load_live_prompts(path: str | Path) -> list[LivePrompt]:
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise LiveEvalError(f"live eval dataset not found: {dataset_path}")
    prompts: list[LivePrompt] = []
    seen: set[str] = set()
    with dataset_path.open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise LiveEvalError(f"invalid JSON on line {line_no}") from exc
            prompt = _parse_prompt(payload, line_no)
            if prompt.id in seen:
                raise LiveEvalError(f"duplicate prompt id {prompt.id}")
            seen.add(prompt.id)
            prompts.append(prompt)
    _validate_balance(prompts)
    return prompts


def estimate_tokens(text: str) -> int:
    return max(1, len(text.split()))


def estimate_call_cost(
    prompt_tokens: int,
    completion_tokens: int,
    *,
    input_price_per_1m: float,
    output_price_per_1m: float,
) -> float:
    return (prompt_tokens / 1_000_000.0) * input_price_per_1m + (
        completion_tokens / 1_000_000.0
    ) * output_price_per_1m


def parse_judge_payload(text: str) -> dict[str, Any]:
    """Parse a deterministic judge JSON object with a 1-5 score."""

    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = candidate.strip("`")
        if candidate.lower().startswith("json"):
            candidate = candidate[4:]
        candidate = candidate.strip()
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start < 0 or end <= start:
        raise LiveEvalError("judge response did not contain a JSON object")
    try:
        payload = json.loads(candidate[start : end + 1])
    except json.JSONDecodeError as exc:
        raise LiveEvalError("judge response was not valid JSON") from exc
    if not isinstance(payload, dict):
        raise LiveEvalError("judge JSON must be an object")
    try:
        score = int(payload["score"])
    except (KeyError, TypeError, ValueError) as exc:
        raise LiveEvalError("judge JSON must include integer score") from exc
    if score < 1 or score > 5:
        raise LiveEvalError(f"judge score {score} is outside 1-5")
    rationale = str(payload.get("rationale", "")).strip()
    return {"score": score, "rationale": rationale}


def dry_run_plan(
    prompts: Sequence[LivePrompt],
    *,
    cheap: EndpointConfig,
    strong: EndpointConfig,
    judge: EndpointConfig | None,
    limit: int | None = None,
) -> dict[str, Any]:
    selected = list(prompts[:limit] if limit is not None else prompts)
    cheap_prompt_tokens = sum(estimate_tokens(item.prompt) for item in selected)
    # Completions are unknown before a live call; estimate 64 tokens per answer.
    assumed_completion = 64
    cheap_cost = estimate_call_cost(
        cheap_prompt_tokens,
        assumed_completion * len(selected),
        input_price_per_1m=cheap.input_price_per_1m,
        output_price_per_1m=cheap.output_price_per_1m,
    )
    strong_cost = estimate_call_cost(
        cheap_prompt_tokens,
        assumed_completion * len(selected),
        input_price_per_1m=strong.input_price_per_1m,
        output_price_per_1m=strong.output_price_per_1m,
    )
    judge_cost = 0.0
    if judge is not None:
        judge_cost = estimate_call_cost(
            cheap_prompt_tokens * 2,
            32 * len(selected) * 2,
            input_price_per_1m=judge.input_price_per_1m,
            output_price_per_1m=judge.output_price_per_1m,
        )
    languages = {item.language for item in selected}
    difficulties = {item.difficulty for item in selected}
    return {
        "dry_run": True,
        "n_prompts": len(selected),
        "languages": sorted(languages),
        "difficulties": sorted(difficulties),
        "cheap_model": cheap.model,
        "strong_model": strong.model,
        "judge_model": None if judge is None else judge.model,
        "estimated_prompt_tokens": cheap_prompt_tokens,
        "assumed_completion_tokens_per_answer": assumed_completion,
        "estimated_cost_usd": {
            "cheap": round(cheap_cost, 8),
            "strong": round(strong_cost, 8),
            "judge": round(judge_cost, 8),
            "total": round(cheap_cost + strong_cost + judge_cost, 8),
        },
        "note": (
            "Dry-run estimates use whitespace token counts and an assumed "
            "completion length. They are not measured live results."
        ),
    }


def run_live_eval(
    prompts: Sequence[LivePrompt],
    *,
    cheap: EndpointConfig,
    strong: EndpointConfig,
    judge: EndpointConfig | None,
    router_url: str | None,
    stream: bool,
    limit: int | None,
    results_path: Path,
    report_path: Path,
    client: httpx.Client | None = None,
    max_retries: int = 4,
) -> dict[str, Any]:
    selected = list(prompts[:limit] if limit is not None else prompts)
    owns_client = client is None
    http = client or httpx.Client(timeout=max(cheap.timeout_seconds, strong.timeout_seconds))
    rows: list[dict[str, Any]] = []
    try:
        for prompt in selected:
            cheap_call = call_chat_completions(
                http, cheap, prompt.prompt, stream=stream, max_retries=max_retries
            )
            strong_call = call_chat_completions(
                http, strong, prompt.prompt, stream=stream, max_retries=max_retries
            )
            cheap_score = None
            strong_score = None
            if judge is not None and cheap_call.error is None:
                cheap_score = judge_answer(
                    http, judge, prompt.prompt, cheap_call.text, max_retries=max_retries
                )
            if judge is not None and strong_call.error is None:
                strong_score = judge_answer(
                    http, judge, prompt.prompt, strong_call.text, max_retries=max_retries
                )
            router_prob = score_router(http, router_url, prompt.prompt) if router_url else None
            rows.append(
                {
                    "id": prompt.id,
                    "language": prompt.language,
                    "difficulty": prompt.difficulty,
                    "domain": prompt.domain,
                    "task": prompt.task,
                    "prompt": prompt.prompt,
                    "cheap": asdict(cheap_call),
                    "strong": asdict(strong_call),
                    "cheap_judge": cheap_score,
                    "strong_judge": strong_score,
                    "p_local": router_prob,
                }
            )
    finally:
        if owns_client:
            http.close()

    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = build_live_report(rows)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_live_report(report), encoding="utf-8")
    return report


def call_chat_completions(
    client: httpx.Client,
    endpoint: EndpointConfig,
    prompt: str,
    *,
    stream: bool,
    max_retries: int,
) -> CallMeasurement:
    url = _completions_url(endpoint.base_url)
    headers = {"Content-Type": "application/json"}
    if endpoint.api_key:
        headers["Authorization"] = f"Bearer {endpoint.api_key}"
    payload = {
        "model": endpoint.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "stream": stream,
    }
    last_error = "unknown error"
    for attempt in range(max_retries):
        started = time.perf_counter()
        try:
            if stream:
                return _stream_call(client, url, headers, payload, endpoint, started)
            response = client.post(
                url, json=payload, headers=headers, timeout=endpoint.timeout_seconds
            )
            if response.status_code == 429:
                last_error = "rate limited"
                time.sleep(min(2**attempt, 8))
                continue
            response.raise_for_status()
            body = response.json()
            text = _completion_text(body)
            usage = body.get("usage") if isinstance(body, dict) else None
            prompt_tokens, completion_tokens = _usage_or_estimate(prompt, text, usage)
            latency = time.perf_counter() - started
            return CallMeasurement(
                text=text,
                latency_seconds=latency,
                ttft_seconds=None,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=estimate_call_cost(
                    prompt_tokens,
                    completion_tokens,
                    input_price_per_1m=endpoint.input_price_per_1m,
                    output_price_per_1m=endpoint.output_price_per_1m,
                ),
                streamed=False,
            )
        except (httpx.HTTPError, ValueError, LiveEvalError) as exc:
            last_error = str(exc)
            time.sleep(min(2**attempt, 8))
    return CallMeasurement(
        text="",
        latency_seconds=0.0,
        ttft_seconds=None,
        prompt_tokens=estimate_tokens(prompt),
        completion_tokens=0,
        cost_usd=0.0,
        streamed=stream,
        error=last_error,
    )


def judge_answer(
    client: httpx.Client,
    endpoint: EndpointConfig,
    prompt: str,
    answer: str,
    *,
    max_retries: int,
) -> dict[str, Any] | None:
    url = _completions_url(endpoint.base_url)
    headers = {"Content-Type": "application/json"}
    if endpoint.api_key:
        headers["Authorization"] = f"Bearer {endpoint.api_key}"
    payload = {
        "model": endpoint.model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Prompt:\n{prompt}\n\nAnswer:\n{answer}\n\n"
                    "Return JSON only with keys score and rationale."
                ),
            },
        ],
    }
    last_error = "judge failed"
    for attempt in range(max_retries):
        try:
            response = client.post(
                url, json=payload, headers=headers, timeout=endpoint.timeout_seconds
            )
            if response.status_code == 429:
                time.sleep(min(2**attempt, 8))
                continue
            response.raise_for_status()
            text = _completion_text(response.json())
            return parse_judge_payload(text)
        except (httpx.HTTPError, LiveEvalError, ValueError) as exc:
            last_error = str(exc)
            time.sleep(min(2**attempt, 8))
    return {"score": None, "rationale": last_error, "error": last_error}


def score_router(client: httpx.Client, router_url: str, prompt: str) -> float | None:
    trimmed = router_url.rstrip("/")
    url = trimmed if trimmed.endswith("/score") else f"{trimmed}/score"
    try:
        response = client.post(url, json={"prompt": prompt}, timeout=5.0)
        response.raise_for_status()
        body = response.json()
        p_escalate = float(body["p_escalate"])
        return min(1.0, max(0.0, 1.0 - p_escalate))
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        return None


def build_live_report(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise LiveEvalError("cannot build a live report from zero rows")
    n = len(rows)
    cheap_cost = sum(float(row["cheap"]["cost_usd"]) for row in rows)
    strong_cost = sum(float(row["strong"]["cost_usd"]) for row in rows)
    cheap_latency = [float(row["cheap"]["latency_seconds"]) for row in rows]
    strong_latency = [float(row["strong"]["latency_seconds"]) for row in rows]
    cheap_scores = [
        int(row["cheap_judge"]["score"])
        for row in rows
        if isinstance(row.get("cheap_judge"), dict) and row["cheap_judge"].get("score") is not None
    ]
    strong_scores = [
        int(row["strong_judge"]["score"])
        for row in rows
        if isinstance(row.get("strong_judge"), dict)
        and row["strong_judge"].get("score") is not None
    ]
    pareto: dict[str, Any] | None = None
    scored_rows = [
        row
        for row in rows
        if row.get("p_local") is not None
        and isinstance(row.get("cheap_judge"), dict)
        and isinstance(row.get("strong_judge"), dict)
        and row["cheap_judge"].get("score") is not None
        and row["strong_judge"].get("score") is not None
    ]
    if scored_rows:
        pareto = sweep_live_pareto(scored_rows)
    return {
        "n_prompts": n,
        "cheap_mean_latency_seconds": sum(cheap_latency) / n,
        "strong_mean_latency_seconds": sum(strong_latency) / n,
        "cheap_total_cost_usd": cheap_cost,
        "strong_total_cost_usd": strong_cost,
        "cheap_mean_judge": (sum(cheap_scores) / len(cheap_scores)) if cheap_scores else None,
        "strong_mean_judge": (sum(strong_scores) / len(strong_scores)) if strong_scores else None,
        "pareto": pareto,
        "measured": True,
    }


def sweep_live_pareto(
    rows: Sequence[Mapping[str, Any]],
    *,
    min_quality_retention: float = 0.95,
    cheap_input_price_per_1m: float = 0.05,
    cheap_output_price_per_1m: float = 0.08,
    strong_input_price_per_1m: float = 0.15,
    strong_output_price_per_1m: float = 0.60,
) -> dict[str, Any]:
    """Sweep tau on live judge scores without importing the training stack."""

    if not rows:
        raise LiveEvalError("cannot sweep Pareto on an empty live result set")
    frontier_quality = sum(float(row["strong_judge"]["score"]) for row in rows) / len(rows)
    frontier_cost = 0.0
    prepared: list[tuple[float, float, float, float, float]] = []
    for row in rows:
        prompt_tokens = float(row["cheap"]["prompt_tokens"])
        cheap_completion = float(row["cheap"]["completion_tokens"])
        strong_completion = float(row["strong"]["completion_tokens"])
        cheap_cost = estimate_call_cost(
            int(prompt_tokens),
            int(cheap_completion),
            input_price_per_1m=cheap_input_price_per_1m,
            output_price_per_1m=cheap_output_price_per_1m,
        )
        strong_cost = estimate_call_cost(
            int(row["strong"]["prompt_tokens"]),
            int(strong_completion),
            input_price_per_1m=strong_input_price_per_1m,
            output_price_per_1m=strong_output_price_per_1m,
        )
        frontier_cost += strong_cost
        prepared.append(
            (
                float(row["p_local"]),
                float(row["cheap_judge"]["score"]),
                float(row["strong_judge"]["score"]),
                cheap_cost,
                strong_cost,
            )
        )
    frontier_cost /= len(rows)
    thresholds = [round(value, 2) for value in [0.05 + 0.05 * idx for idx in range(19)]]
    curve: list[dict[str, float]] = []
    for tau in thresholds:
        qualities: list[float] = []
        costs: list[float] = []
        local_flags: list[float] = []
        for prob, cheap_score, strong_score, cheap_cost, strong_cost in prepared:
            choose_local = prob >= tau
            local_flags.append(1.0 if choose_local else 0.0)
            qualities.append(cheap_score if choose_local else strong_score)
            costs.append(cheap_cost if choose_local else strong_cost)
        mean_quality = sum(qualities) / len(qualities)
        mean_cost = sum(costs) / len(costs)
        retention = 100.0 if frontier_quality <= 0 else mean_quality / frontier_quality * 100.0
        savings = 0.0 if frontier_cost <= 0 else (frontier_cost - mean_cost) / frontier_cost * 100.0
        curve.append(
            {
                "threshold": tau,
                "local_rate": sum(local_flags) / len(local_flags),
                "cost_savings_pct": savings,
                "quality_retention_pct": retention,
            }
        )
    min_pct = min_quality_retention * 100.0
    eligible = [point for point in curve if point["quality_retention_pct"] + 1e-9 >= min_pct]
    if eligible:
        optimal = max(eligible, key=lambda point: (point["cost_savings_pct"], point["threshold"]))
    else:
        optimal = max(
            curve, key=lambda point: (point["quality_retention_pct"], point["cost_savings_pct"])
        )
    return {
        "n_examples": len(rows),
        "optimal_tau": optimal["threshold"],
        "quality_retention_pct": optimal["quality_retention_pct"],
        "cost_savings_pct": optimal["cost_savings_pct"],
        "curve": curve,
    }


def render_live_report(report: Mapping[str, Any]) -> str:
    lines = [
        "# Live empirical benchmark report",
        "",
        "This file is written by `llm-router-live-eval` after a live run.",
        "Numbers below come from that execution. They are not CI fixtures.",
        "",
        f"- Prompts: {report['n_prompts']}",
        f"- Cheap mean latency (s): {report['cheap_mean_latency_seconds']:.4f}",
        f"- Strong mean latency (s): {report['strong_mean_latency_seconds']:.4f}",
        f"- Cheap total cost (USD): {report['cheap_total_cost_usd']:.8f}",
        f"- Strong total cost (USD): {report['strong_total_cost_usd']:.8f}",
    ]
    if report.get("cheap_mean_judge") is not None:
        lines.append(f"- Cheap mean judge score: {report['cheap_mean_judge']:.3f}")
    if report.get("strong_mean_judge") is not None:
        lines.append(f"- Strong mean judge score: {report['strong_mean_judge']:.3f}")
    pareto = report.get("pareto")
    if isinstance(pareto, dict):
        lines.extend(
            [
                "",
                "## Pareto sweep on live judge scores",
                "",
                f"- Examples: {pareto['n_examples']}",
                f"- Optimal tau: {pareto['optimal_tau']:.2f}",
                f"- Quality retention %: {pareto['quality_retention_pct']:.2f}",
                f"- Cost savings %: {pareto['cost_savings_pct']:.2f}",
                "",
                "| tau | local_rate | cost_savings_pct | quality_retention_pct |",
                "| --- | --- | --- | --- |",
            ]
        )
        for point in pareto["curve"]:
            lines.append(
                f"| {point['threshold']:.2f} | {point['local_rate']:.3f} | "
                f"{point['cost_savings_pct']:.2f} | {point['quality_retention_pct']:.2f} |"
            )
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run a live EN+BG empirical benchmark against OpenAI-compatible endpoints."
    )
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--cheap-base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--cheap-api-key", default="")
    parser.add_argument("--cheap-model", default="local-llama")
    parser.add_argument("--strong-base-url", default="https://api.openai.com/v1")
    parser.add_argument("--strong-api-key", default="")
    parser.add_argument("--strong-model", default="gpt-4o-mini")
    parser.add_argument("--judge-base-url", default=None)
    parser.add_argument("--judge-api-key", default="")
    parser.add_argument("--judge-model", default="gpt-4o-mini")
    parser.add_argument("--router-url", default=None)
    parser.add_argument("--cheap-input-price-per-1m", type=float, default=0.05)
    parser.add_argument("--cheap-output-price-per-1m", type=float, default=0.08)
    parser.add_argument("--strong-input-price-per-1m", type=float, default=0.15)
    parser.add_argument("--strong-output-price-per-1m", type=float, default=0.60)
    parser.add_argument("--judge-input-price-per-1m", type=float, default=0.15)
    parser.add_argument("--judge-output-price-per-1m", type=float, default=0.60)
    parser.add_argument("--timeout-seconds", type=float, default=120.0)
    parser.add_argument("--stream", action="store_true", help="Measure TTFT with stream=true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args(argv)

    try:
        prompts = load_live_prompts(args.dataset or default_dataset_path())
        cheap = EndpointConfig(
            base_url=args.cheap_base_url,
            api_key=args.cheap_api_key,
            model=args.cheap_model,
            input_price_per_1m=args.cheap_input_price_per_1m,
            output_price_per_1m=args.cheap_output_price_per_1m,
            timeout_seconds=args.timeout_seconds,
        )
        strong = EndpointConfig(
            base_url=args.strong_base_url,
            api_key=args.strong_api_key,
            model=args.strong_model,
            input_price_per_1m=args.strong_input_price_per_1m,
            output_price_per_1m=args.strong_output_price_per_1m,
            timeout_seconds=args.timeout_seconds,
        )
        judge = None
        if args.judge_base_url:
            judge = EndpointConfig(
                base_url=args.judge_base_url,
                api_key=args.judge_api_key,
                model=args.judge_model,
                input_price_per_1m=args.judge_input_price_per_1m,
                output_price_per_1m=args.judge_output_price_per_1m,
                timeout_seconds=args.timeout_seconds,
            )
        if args.limit is not None and args.limit < 1:
            raise LiveEvalError("--limit must be >= 1")
        if args.dry_run:
            plan = dry_run_plan(prompts, cheap=cheap, strong=strong, judge=judge, limit=args.limit)
            print(json.dumps(plan, indent=2, ensure_ascii=False))
            return
        report = run_live_eval(
            prompts,
            cheap=cheap,
            strong=strong,
            judge=judge,
            router_url=args.router_url,
            stream=args.stream,
            limit=args.limit,
            results_path=args.results,
            report_path=args.report,
        )
    except LiveEvalError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from exc
    print(json.dumps(report, indent=2, ensure_ascii=False))


def _parse_prompt(payload: object, line_no: int) -> LivePrompt:
    if not isinstance(payload, dict):
        raise LiveEvalError(f"line {line_no} must be a JSON object")
    required = ("id", "language", "difficulty", "domain", "task", "prompt")
    missing = [field for field in required if not str(payload.get(field, "")).strip()]
    if missing:
        raise LiveEvalError(f"line {line_no} missing fields: {', '.join(missing)}")
    language = str(payload["language"])
    difficulty = str(payload["difficulty"])
    if language not in {"en", "bg"}:
        raise LiveEvalError(f"line {line_no} language must be en or bg")
    if difficulty not in {"easy", "hard"}:
        raise LiveEvalError(f"line {line_no} difficulty must be easy or hard")
    return LivePrompt(
        id=str(payload["id"]),
        language=language,
        difficulty=difficulty,
        domain=str(payload["domain"]),
        task=str(payload["task"]),
        prompt=str(payload["prompt"]),
    )


def _validate_balance(prompts: Sequence[LivePrompt]) -> None:
    if len(prompts) != 80:
        raise LiveEvalError(f"expected 80 live prompts, found {len(prompts)}")
    en = [item for item in prompts if item.language == "en"]
    bg = [item for item in prompts if item.language == "bg"]
    if len(en) != 40 or len(bg) != 40:
        raise LiveEvalError("dataset must contain 40 English and 40 Bulgarian prompts")
    for language, rows in (("en", en), ("bg", bg)):
        easy = sum(1 for item in rows if item.difficulty == "easy")
        hard = sum(1 for item in rows if item.difficulty == "hard")
        if easy != 20 or hard != 20:
            raise LiveEvalError(
                f"{language} prompts must be balanced 20 easy / 20 hard, got {easy}/{hard}"
            )


def _completions_url(base_url: str) -> str:
    trimmed = base_url.rstrip("/")
    if trimmed.endswith("/chat/completions"):
        return trimmed
    return f"{trimmed}/chat/completions"


def _completion_text(body: object) -> str:
    if not isinstance(body, dict):
        raise LiveEvalError("completion body must be a JSON object")
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LiveEvalError("completion body missing choices")
    first = choices[0]
    if not isinstance(first, dict):
        raise LiveEvalError("invalid choice payload")
    message = first.get("message")
    if isinstance(message, dict) and isinstance(message.get("content"), str):
        return str(message["content"])
    if isinstance(first.get("text"), str):
        return str(first["text"])
    raise LiveEvalError("completion body missing assistant text")


def _usage_or_estimate(prompt: str, completion: str, usage: object) -> tuple[int, int]:
    if isinstance(usage, dict):
        try:
            return int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
        except (TypeError, ValueError):
            pass
    return estimate_tokens(prompt), estimate_tokens(completion)


def _stream_call(
    client: httpx.Client,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    endpoint: EndpointConfig,
    started: float,
) -> CallMeasurement:
    ttft: float | None = None
    pieces: list[str] = []
    usage: dict[str, Any] | None = None
    with client.stream(
        "POST", url, json=payload, headers=headers, timeout=endpoint.timeout_seconds
    ) as response:
        if response.status_code == 429:
            raise LiveEvalError("rate limited")
        response.raise_for_status()
        buffer = ""
        for chunk in response.iter_text():
            buffer += chunk
            while "\n\n" in buffer:
                raw_event, buffer = buffer.split("\n\n", 1)
                data_lines = [
                    line[5:].lstrip() for line in raw_event.splitlines() if line.startswith("data:")
                ]
                if not data_lines:
                    continue
                data = "\n".join(data_lines)
                if data.strip() == "[DONE]":
                    continue
                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if not isinstance(event, dict):
                    continue
                choices = event.get("choices")
                if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                    delta = choices[0].get("delta")
                    if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                        content = str(delta["content"])
                        if content and ttft is None:
                            ttft = time.perf_counter() - started
                        pieces.append(content)
                if isinstance(event.get("usage"), dict):
                    usage = event["usage"]
    text = "".join(pieces)
    prompt_tokens, completion_tokens = _usage_or_estimate(
        str(payload["messages"][0]["content"]), text, usage
    )
    latency = time.perf_counter() - started
    return CallMeasurement(
        text=text,
        latency_seconds=latency,
        ttft_seconds=ttft,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost_usd=estimate_call_cost(
            prompt_tokens,
            completion_tokens,
            input_price_per_1m=endpoint.input_price_per_1m,
            output_price_per_1m=endpoint.output_price_per_1m,
        ),
        streamed=True,
    )


if __name__ == "__main__":
    main()
