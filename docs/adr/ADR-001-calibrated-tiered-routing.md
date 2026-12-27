# ADR-001: Calibrated tiered routing with a Cost-Quality Pareto threshold

- Status: Accepted
- Date: 2026-12-26
- Deciders: Georgi Bozhkov

## Context

This gateway sits in front of two OpenAI-compatible backends:

- a **local** tier (llama.cpp or a similar self-hosted server) with near-zero marginal token cost and finite capacity;
- a **frontier** tier (hosted API) with higher quality on hard prompts and a real per-token bill.

Callers include `ai_sanitizator-main` (long local rewrites, llama.cpp sampling fields) and `user-rights-rag-system` (short, grounded legal answers). Both already speak Chat Completions. The product question is which requests can stay local without a measurable quality drop.

Three naive policies fail that question:

1. **Always-frontier.** Quality is easy to defend and cost is not. Every sanitizer rewrite and every RAG turn pays frontier prices, including short, templated, or extractive prompts that a local model already handles.
2. **Always-local.** Cost looks excellent until a hard prompt silently degrades. Legal answers with citation constraints and long creative rewrites are exactly the cases where a small local model is most likely to fail closed or hallucinate.
3. **Uncalibrated softmax heuristics.** A classifier (or a hand-written score) that emits a raw probability and routes with `argmax` treats 0.51 and 0.99 as the same decision. Softmax scores from DeBERTa/ModernBERT are not probabilities of "local is good enough". Without calibration, the operating point cannot be moved when the cost of a quality miss changes.

## Decision

Phase 1 will train a compact encoder router (DeBERTa or ModernBERT) that predicts whether the local tier can satisfy the request. Phase 0 already installs the serving contract that model must fill: `RouterProtocol.score(messages) -> RoutingDecision` with `local_confidence`, `calibrated_prob`, `selected_tier`, `reason`, `latency_ms`, and `router_version`.

Routing uses a **calibrated probability** `p_local` and a **Cost-Quality Pareto threshold** `tau`. Training writes the validation-set Pareto `optimal_tau` (and the quality-retention target used to pick it) into `router_metadata.json`. Serving loads that value unless `ROUTER_THRESHOLD` is set explicitly. The in-process heuristic fallback remains `0.65` when no artifact is present:

- if `p_local >= tau`, send the request to the local tier;
- otherwise send it to the frontier tier.

`tau` is an explicit operating point on the cost-quality curve, not a hidden argmax. Raising `tau` buys quality (more frontier traffic). Lowering `tau` buys savings (more local traffic). Operators can sweep `tau` against a held-out quality set and pick the knee of the Pareto front.

Until the trained model exists, Phase 0 ships a deterministic heuristic router behind the same protocol. It scores prompt length, code / academic / reasoning signals, and multi-turn depth, then maps that score onto `calibrated_prob`. The heuristic is a baseline and a CI stand-in, not the long-term policy.

A circuit breaker sits after the threshold: if the local tier is failing, traffic escalates to frontier even when `p_local >= tau`. Availability is not traded away for a routing experiment.

## Alternatives considered

| Alternative | Why it was rejected |
| --- | --- |
| Always-frontier | Correct but economically dominated for the two target apps, which issue many easy or templated calls. |
| Always-local | Cheapest until quality incidents appear; no knob to recover. |
| Uncalibrated softmax / argmax | Cannot express a Cost-Quality trade-off; scores are not comparable across model versions. |
| Per-request human review | Does not scale and breaks the OpenAI-compatible drop-in contract. |
| Prompt-length-only routing | Length correlates with difficulty and is not difficulty. Code and multi-turn legal follow-ups can be short and still hard. |

## Consequences

- Every router implementation, heuristic today and ONNX DeBERTa/ModernBERT later, must emit a calibrated `p_local` in `[0, 1]`.
- `tau` is configuration, not a code constant, so Pareto sweeps do not require a redeploy of routing logic.
- `llm-router-train` selects `optimal_tau` on the validation split (never the held-out test report) and persists it with `quality_retention_target`. `llm-router-eval` records the test-set operating point as `eval_optimal_tau` and does not overwrite the serving threshold.
- Phase 0 metrics record tier, fallback, and estimated USD saved versus an always-frontier baseline, which is the cost axis of the Pareto plot.
- Calibration quality becomes a Phase 1 evaluation requirement (reliability diagrams, ECE), not an afterthought.
