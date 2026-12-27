# ADR-008: OpenAI-compatible SSE streaming and TTFT observability

- Status: Accepted
- Date: 2026-12-27
- Deciders: Georgi Bozhkov

## Context

`POST /v1/chat/completions` originally buffered the full upstream completion and returned a single JSON body. That contract is enough for batch jobs and for the Phase 0–4 CI suite, but it is not what production OpenAI clients do:

- Official SDKs, `ai_sanitizator-main`, and interactive RAG UIs send `stream: true` and render tokens as they arrive.
- Operators cannot manage a streaming gateway from end-to-end latency alone. A 12-second rewrite can still feel healthy if the first token arrives in 200 ms, and it can feel broken if Time To First Token (`TTFT`) is 8 seconds even when total duration is unchanged.
- The two drop-in clients already speak Chat Completions. A gateway that rejects `stream: true` forces every caller to special-case this hop.

Three weaker designs showed up immediately:

1. **Keep rejecting streams.** Simple, and incompatible with the drop-in promise.
2. **Buffer the upstream completion, then fake an SSE sequence.** Clients see `text/event-stream`, but TTFT collapses to total latency and llama.cpp rewrites still occupy a worker until the last token.
3. **WebSockets or a custom event protocol.** Bidirectional sockets help collaborative editing; they do not match the Chat Completions streaming contract the clients already implement.

## Decision

The gateway accepts `stream: true` and **passthrough-forwards OpenAI SSE** (`data: {...}\n\n` terminated by `data: [DONE]\n\n`). Routing, canary/shadow, circuit breaking, and `X-Router-*` headers still run **before** the first byte is flushed. TTFT is a Prometheus histogram, not a log scrape.

### 1. Why SSE passthrough, not buffered JSON or WebSockets

Chat Completions streaming is already specified as HTTP SSE. Passthrough keeps:

- the same path, auth headers, and llama.cpp extras (`chat_template_kwargs`, `min_p`, `n`) as the buffered hop;
- true first-token latency, because the gateway yields upstream chunks instead of waiting for `finish_reason`;
- a local/CI mock that emits the same SSE shape without API keys.

WebSockets would require a second client stack, a second probe story, and a translation layer back to SSE for the existing SDKs. Buffering-then-faking SSE would make `llm_router_ttft_seconds` a copy of `llm_router_request_latency_seconds`.

HTTP upstreams use `httpx.AsyncClient.stream(...)`. The mock backend synthesizes role / content / stop / usage chunks so Compose demos and tests exercise the same parser.

### 2. Cache, shadow, and circuit breaking

Streaming requests **bypass** the completion cache. The cache stores a finished JSON envelope; replaying that body is not a token stream, and a cache hit would report a fake TTFT of near zero. `X-Router-Cache: BYPASS` is set on every streaming response.

Shadow comparison stays off the user path. `CanaryShadowRouter.ascore` already schedules the v2 score as an `asyncio` task; the gateway starts the upstream stream only after the live routing decision returns.

If the local tier fails **before** the first upstream chunk, the circuit breaker records a failure and the gateway falls back to frontier, matching the buffered path. If the stream breaks **after** headers are sent, the gateway cannot change HTTP status: it emits an SSE error object, `data: [DONE]`, increments `llm_router_stream_errors_total`, and records a local-tier failure.

### 3. TTFT histogram

`llm_router_ttft_seconds{tier,model}` measures wall time from gateway request start (including routing) to the first SSE chunk that carries a content or tool-call delta. That is the number a client SDK observes, not the upstream-only generate time.

Companion series:

- `llm_router_stream_duration_seconds{tier,model}` — start to stream completion
- `llm_router_stream_errors_total{tier,model}` — streams that failed after routing

Grafana plots TTFT p50/p95. Prometheus warns when TTFT p95 stays above 5 seconds.

Savings headers on a stream are estimated from prompt tokens at response start, because completion usage is unknown until the last chunk. Prometheus cost counters are updated from streamed usage (or a token estimate) when the stream ends.

## Alternatives considered

| Alternative | Why it was rejected |
| --- | --- |
| Reject `stream: true` | Breaks OpenAI SDKs and the drop-in contract. |
| Buffer, then emit synthetic SSE | Hides TTFT and holds the rewrite until the last token. |
| WebSockets | Extra protocol; clients already speak SSE Chat Completions. |
| Cache streamed completions | Cache hits are not streams and would falsify TTFT. |
| Log-based TTFT | Cannot produce histogram quantiles or Alertmanager rules. |

## Consequences

- `POST /v1/chat/completions` returns `application/json` or `text/event-stream` depending on `stream`.
- Load tests mix streaming and buffered calls so Prometheus scrapes real TTFT series.
- Unknown llama.cpp fields still pass through on streaming requests (`extra="allow"`).
- A future token-usage trailer can refine cost headers without changing the SSE contract.
