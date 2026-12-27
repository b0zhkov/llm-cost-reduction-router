"""Live-eval dataset validation, cost math, judge parsing, and dry-run."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from llm_router.live_eval import (
    EndpointConfig,
    LiveEvalError,
    build_live_report,
    dry_run_plan,
    estimate_call_cost,
    load_live_prompts,
    main,
    parse_judge_payload,
    run_live_eval,
    sweep_live_pareto,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET = REPO_ROOT / "data" / "real_world_prompts_en_bg.jsonl"


def _endpoint(model: str, input_price: float, output_price: float) -> EndpointConfig:
    return EndpointConfig(
        base_url="http://eval.test/v1",
        api_key="test-key",
        model=model,
        input_price_per_1m=input_price,
        output_price_per_1m=output_price,
        timeout_seconds=5.0,
    )


def test_dataset_is_balanced_en_bg_easy_hard() -> None:
    prompts = load_live_prompts(DATASET)
    assert len(prompts) == 80
    assert sum(1 for item in prompts if item.language == "en") == 40
    assert sum(1 for item in prompts if item.language == "bg") == 40
    assert any("пребиваване" in item.prompt or "жалба" in item.prompt for item in prompts)
    assert any("SQL" in item.prompt or "Python" in item.prompt for item in prompts)
    assert any(item.domain == "ai_sanitizator" for item in prompts)
    assert any(item.domain == "user-rights-rag" for item in prompts)


def test_cost_math_uses_per_million_prices() -> None:
    cost = estimate_call_cost(
        1_000_000,
        500_000,
        input_price_per_1m=0.15,
        output_price_per_1m=0.60,
    )
    assert cost == pytest.approx(0.15 + 0.30)


def test_judge_json_parser_accepts_fenced_payload() -> None:
    parsed = parse_judge_payload('```json\n{"score": 4, "rationale": "grounded"}\n```')
    assert parsed["score"] == 4
    assert parsed["rationale"] == "grounded"
    with pytest.raises(LiveEvalError, match="outside 1-5"):
        parse_judge_payload('{"score": 9, "rationale": "nope"}')
    with pytest.raises(LiveEvalError, match="JSON object"):
        parse_judge_payload("score is four")


def test_dry_run_plan_does_not_claim_measured_quality() -> None:
    prompts = load_live_prompts(DATASET)
    plan = dry_run_plan(
        prompts,
        cheap=_endpoint("cheap", 0.05, 0.08),
        strong=_endpoint("strong", 0.15, 0.60),
        judge=_endpoint("judge", 0.15, 0.60),
        limit=4,
    )
    assert plan["dry_run"] is True
    assert plan["n_prompts"] == 4
    assert plan["estimated_cost_usd"]["total"] > 0
    assert "not measured live results" in plan["note"]


def test_cli_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
    main(["--dry-run", "--dataset", str(DATASET), "--limit", "2"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["n_prompts"] == 2


def test_pareto_sweep_on_mocked_live_rows() -> None:
    rows = []
    for index, (prob, cheap, strong) in enumerate(
        ((0.9, 5, 5), (0.8, 4, 5), (0.2, 2, 5), (0.1, 1, 4)),
        start=1,
    ):
        rows.append(
            {
                "id": f"r{index}",
                "p_local": prob,
                "cheap_judge": {"score": cheap},
                "strong_judge": {"score": strong},
                "cheap": {
                    "prompt_tokens": 20,
                    "completion_tokens": 40,
                    "cost_usd": 0.001,
                },
                "strong": {
                    "prompt_tokens": 20,
                    "completion_tokens": 40,
                    "cost_usd": 0.01,
                },
            }
        )
    pareto = sweep_live_pareto(rows, min_quality_retention=0.95)
    assert 0.0 <= pareto["optimal_tau"] <= 1.0
    assert pareto["curve"]
    report = build_live_report(
        [
            {
                **row,
                "language": "en",
                "prompt": "hello",
                "cheap": {**row["cheap"], "latency_seconds": 0.1},
                "strong": {**row["strong"], "latency_seconds": 0.2},
            }
            for row in rows
        ]
    )
    assert report["pareto"] is not None
    assert report["measured"] is True


def test_live_eval_with_mocked_http(tmp_path: Path) -> None:
    prompts = load_live_prompts(DATASET)[:2]

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        if request.url.path.endswith("/score"):
            return httpx.Response(200, json={"p_escalate": 0.2})
        user = payload["messages"][-1]["content"]
        if "score" in user and "rationale" in user:
            content = '{"score": 4, "rationale": "ok"}'
        else:
            content = "Deterministic mocked answer."
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-live",
                "choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
            },
        )

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport)
    try:
        report = run_live_eval(
            prompts,
            cheap=_endpoint("cheap", 0.05, 0.08),
            strong=_endpoint("strong", 0.15, 0.60),
            judge=_endpoint("judge", 0.15, 0.60),
            router_url="http://eval.test",
            stream=False,
            limit=None,
            results_path=tmp_path / "results.jsonl",
            report_path=tmp_path / "report.md",
            client=client,
            max_retries=1,
        )
    finally:
        client.close()
    assert report["n_prompts"] == 2
    assert report["cheap_mean_judge"] == pytest.approx(4.0)
    assert (tmp_path / "results.jsonl").is_file()
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "Live empirical benchmark report" in text
    assert "Optimal tau" in text
