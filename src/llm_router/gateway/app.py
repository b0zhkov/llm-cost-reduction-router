"""OpenAI-compatible FastAPI gateway with routing, cache, fallback, and probes."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from llm_router.backends.base import BackendError, LLMBackend
from llm_router.backends.http_backend import OpenAICompatibleBackend
from llm_router.backends.mock_backend import MockLLMBackend
from llm_router.cache.store import (
    CacheStore,
    build_cache_store,
    cache_key_for_request,
    request_is_cacheable,
)
from llm_router.config import BackendMode, Settings, get_settings
from llm_router.cost import (
    estimate_savings_usd,
    estimate_tier_cost,
    usage_from_response,
    usage_from_stream_text,
)
from llm_router.observability.metrics import Metrics
from llm_router.routing.base import RouterProtocol
from llm_router.routing.canary import CanaryShadowRouter
from llm_router.routing.circuit_breaker import CircuitBreaker
from llm_router.routing.heuristic import HeuristicRouter
from llm_router.routing.http_onnx import HttpOnnxRouter
from llm_router.routing.scoring import close_router, score_messages
from llm_router.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    HealthStatus,
    ModelCard,
    ModelList,
    RoutingDecision,
    Tier,
)
from llm_router.streaming import (
    SSE_DONE,
    SSE_MEDIA_TYPE,
    event_has_token,
    extract_delta_text,
    extract_usage,
    format_sse,
    split_sse_buffer,
)
from llm_router.threshold import HEURISTIC_DEFAULT_TAU, resolve_router_threshold

logger = logging.getLogger("llm_router")

CACHE_HIT = "HIT"
CACHE_MISS = "MISS"
CACHE_BYPASS = "BYPASS"


class GatewayRuntime:
    """Initialized collaborators stored on ``app.state``."""

    def __init__(
        self,
        *,
        settings: Settings,
        router: RouterProtocol,
        cache: CacheStore,
        local_backend: LLMBackend,
        frontier_backend: LLMBackend,
        circuit_breaker: CircuitBreaker,
        metrics: Metrics,
    ) -> None:
        self.settings = settings
        self.router = router
        self.cache = cache
        self.local_backend = local_backend
        self.frontier_backend = frontier_backend
        self.circuit_breaker = circuit_breaker
        self.metrics = metrics
        self.ready = False


def _build_backends(settings: Settings) -> tuple[LLMBackend, LLMBackend]:
    if settings.backend_mode is BackendMode.MOCK:
        local: LLMBackend = MockLLMBackend(
            tier=Tier.LOCAL,
            model_name=settings.local_model_name,
            latency_ms=settings.mock_local_latency_ms,
        )
        frontier: LLMBackend = MockLLMBackend(
            tier=Tier.FRONTIER,
            model_name=settings.frontier_model_name,
            latency_ms=settings.mock_frontier_latency_ms,
        )
        return local, frontier
    local = OpenAICompatibleBackend(
        tier=Tier.LOCAL,
        base_url=settings.local_llm_base_url,
        api_key=settings.local_api_key,
        timeout_seconds=settings.upstream_timeout_seconds,
        default_model=settings.local_model_name,
    )
    frontier = OpenAICompatibleBackend(
        tier=Tier.FRONTIER,
        base_url=settings.frontier_llm_base_url,
        api_key=settings.frontier_api_key,
        timeout_seconds=settings.upstream_timeout_seconds,
        default_model=settings.frontier_model_name,
    )
    return local, frontier


def _runtime(request: Request) -> GatewayRuntime:
    runtime = getattr(request.app.state, "runtime", None)
    if not isinstance(runtime, GatewayRuntime):
        raise HTTPException(status_code=503, detail="gateway is not initialized")
    return runtime


def _headers(
    *,
    tier: Tier,
    confidence: float,
    cache_status: str,
    fallback: bool,
    savings_usd: float,
    score: float,
    variant: str,
) -> dict[str, str]:
    return {
        "X-Router-Tier": tier.value,
        "X-Router-Confidence": f"{confidence:.6f}",
        "X-Router-Score": f"{score:.6f}",
        "X-Router-Variant": variant,
        "X-Router-Cache": cache_status,
        "X-Router-Fallback": "true" if fallback else "false",
        "X-Router-Estimated-Savings-USD": f"{savings_usd:.8f}",
    }


def _decision_score(decision: RoutingDecision) -> float:
    if decision.p_escalate is not None:
        return decision.p_escalate
    return 1.0 - decision.calibrated_prob


def _effective_threshold(settings: Settings) -> float:
    if settings.router_threshold is None:
        return HEURISTIC_DEFAULT_TAU
    return settings.router_threshold


def _build_router(settings: Settings, metrics: Metrics) -> RouterProtocol:
    threshold = _effective_threshold(settings)
    heuristic = HeuristicRouter(
        threshold=threshold,
        router_version=settings.router_version,
    )
    if not settings.router_service_url:
        return heuristic
    timeout_ms = settings.router_timeout_ms
    primary = HttpOnnxRouter(
        base_url=settings.router_service_url,
        timeout_ms=timeout_ms,
        threshold=threshold,
        fallback=heuristic,
        circuit_breaker=CircuitBreaker(
            failure_threshold=settings.circuit_breaker_failure_threshold,
            recovery_timeout_seconds=settings.circuit_breaker_recovery_timeout_seconds,
            half_open_success_threshold=settings.circuit_breaker_half_open_success_threshold,
        ),
        metrics=metrics,
        variant="v1",
    )
    candidate: HttpOnnxRouter | None = None
    if settings.router_canary_url:
        candidate = HttpOnnxRouter(
            base_url=settings.router_canary_url,
            timeout_ms=timeout_ms,
            threshold=threshold,
            fallback=heuristic,
            circuit_breaker=CircuitBreaker(
                failure_threshold=settings.circuit_breaker_failure_threshold,
                recovery_timeout_seconds=settings.circuit_breaker_recovery_timeout_seconds,
                half_open_success_threshold=settings.circuit_breaker_half_open_success_threshold,
            ),
            metrics=metrics,
            variant="v2",
        )
    if candidate is None and not settings.router_shadow_enabled:
        return primary
    return CanaryShadowRouter(
        primary=primary,
        candidate=candidate,
        canary_weight=settings.router_canary_weight,
        shadow_enabled=settings.router_shadow_enabled,
        use_hash=settings.router_canary_hash,
        metrics=metrics,
    )


def _apply_threshold(decision: RoutingDecision, tau: float) -> Tier:
    return Tier.LOCAL if decision.calibrated_prob >= tau else Tier.FRONTIER


async def _complete_with_fallback(
    runtime: GatewayRuntime,
    payload: ChatCompletionRequest,
    proposed: Tier,
) -> tuple[ChatCompletionResponse, Tier, bool]:
    fallback = False
    tier = proposed
    if proposed is Tier.LOCAL and not runtime.circuit_breaker.allow_request():
        logger.warning("local circuit open; escalating to frontier")
        tier = Tier.FRONTIER
        fallback = True

    if tier is Tier.LOCAL:
        started = time.perf_counter()
        try:
            response = await runtime.local_backend.complete(payload)
        except Exception as exc:
            runtime.metrics.observe_upstream(Tier.LOCAL, time.perf_counter() - started)
            runtime.circuit_breaker.record_failure()
            runtime.metrics.set_circuit_state(runtime.circuit_breaker.state)
            logger.warning("local backend failed (%s); falling back to frontier", exc)
            fallback = True
            tier = Tier.FRONTIER
        else:
            runtime.metrics.observe_upstream(Tier.LOCAL, time.perf_counter() - started)
            runtime.circuit_breaker.record_success()
            runtime.metrics.set_circuit_state(runtime.circuit_breaker.state)
            return response, Tier.LOCAL, False

    started = time.perf_counter()
    try:
        response = await runtime.frontier_backend.complete(payload)
    except Exception as exc:
        runtime.metrics.observe_upstream(Tier.FRONTIER, time.perf_counter() - started)
        runtime.metrics.record_request(Tier.FRONTIER, "error")
        raise HTTPException(status_code=502, detail=f"frontier backend failed: {exc}") from exc
    runtime.metrics.observe_upstream(Tier.FRONTIER, time.perf_counter() - started)
    return response, Tier.FRONTIER, fallback


async def _iterate_backend_stream(
    backend: LLMBackend, payload: ChatCompletionRequest
) -> AsyncIterator[bytes]:
    stream = backend.stream(payload)
    async for chunk in stream:
        yield chunk


async def _prime_stream(
    backend: LLMBackend, payload: ChatCompletionRequest
) -> tuple[bytes, AsyncIterator[bytes]]:
    agen = _iterate_backend_stream(backend, payload)
    first = await agen.__anext__()
    return first, agen


async def _chain_first(first: bytes, rest: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    yield first
    async for chunk in rest:
        yield chunk


async def _open_stream_with_fallback(
    runtime: GatewayRuntime,
    payload: ChatCompletionRequest,
    proposed: Tier,
) -> tuple[AsyncIterator[bytes], Tier, bool, str]:
    fallback = False
    tier = proposed
    if proposed is Tier.LOCAL and not runtime.circuit_breaker.allow_request():
        logger.warning("local circuit open; escalating streaming request to frontier")
        tier = Tier.FRONTIER
        fallback = True

    if tier is Tier.LOCAL:
        started = time.perf_counter()
        try:
            first, rest = await _prime_stream(runtime.local_backend, payload)
        except Exception as exc:
            runtime.metrics.observe_upstream(Tier.LOCAL, time.perf_counter() - started)
            runtime.circuit_breaker.record_failure()
            runtime.metrics.set_circuit_state(runtime.circuit_breaker.state)
            logger.warning("local stream failed (%s); falling back to frontier", exc)
            fallback = True
            tier = Tier.FRONTIER
        else:
            runtime.metrics.observe_upstream(Tier.LOCAL, time.perf_counter() - started)
            runtime.circuit_breaker.record_success()
            runtime.metrics.set_circuit_state(runtime.circuit_breaker.state)
            model = payload.model or runtime.settings.local_model_name
            return _chain_first(first, rest), Tier.LOCAL, False, model

    started = time.perf_counter()
    try:
        first, rest = await _prime_stream(runtime.frontier_backend, payload)
    except Exception as exc:
        runtime.metrics.observe_upstream(Tier.FRONTIER, time.perf_counter() - started)
        runtime.metrics.record_request(Tier.FRONTIER, "error")
        model = payload.model or runtime.settings.frontier_model_name
        runtime.metrics.record_stream_error(Tier.FRONTIER, model)
        raise HTTPException(
            status_code=502, detail=f"frontier backend stream failed: {exc}"
        ) from exc
    runtime.metrics.observe_upstream(Tier.FRONTIER, time.perf_counter() - started)
    model = payload.model or runtime.settings.frontier_model_name
    return _chain_first(first, rest), Tier.FRONTIER, fallback, model


async def _fetch_service_tau(base_url: str, timeout_ms: int) -> float | None:
    """Read the serving tau advertised by router-service."""

    trimmed = base_url.rstrip("/")
    timeout = max(timeout_ms / 1000.0, 0.05)
    urls = (f"{trimmed}/metadata", f"{trimmed}/readyz")
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            for url in urls:
                try:
                    response = await client.get(url)
                except httpx.HTTPError:
                    continue
                if response.status_code >= 400:
                    continue
                try:
                    body = response.json()
                except ValueError:
                    continue
                if not isinstance(body, dict):
                    continue
                raw = body.get("optimal_tau", body.get("threshold"))
                if raw is None:
                    continue
                try:
                    tau = float(raw)
                except (TypeError, ValueError):
                    continue
                if 0.0 <= tau <= 1.0:
                    return tau
    except httpx.HTTPError:
        logger.warning("could not fetch router-service metadata from %s", base_url)
    return None


async def _settings_with_resolved_threshold(settings: Settings) -> Settings:
    """Fill ``router_threshold`` from metadata or router-service when unset."""

    if settings.router_threshold is not None:
        return settings
    metadata_path = settings.resolved_metadata_path()
    service_tau: float | None = None
    metadata_tau = resolve_router_threshold(
        None,
        metadata_path=metadata_path if metadata_path.is_file() else None,
        fallback=HEURISTIC_DEFAULT_TAU,
    )
    if metadata_path.is_file():
        logger.info("loaded optimal_tau=%.4f from %s", metadata_tau, metadata_path)
        return settings.model_copy(update={"router_threshold": metadata_tau})
    if settings.router_service_url:
        service_tau = await _fetch_service_tau(
            settings.router_service_url, settings.router_timeout_ms
        )
    tau = resolve_router_threshold(
        None,
        service_tau=service_tau,
        fallback=HEURISTIC_DEFAULT_TAU,
    )
    if service_tau is not None:
        logger.info("loaded optimal_tau=%.4f from router-service", tau)
    return settings.model_copy(update={"router_threshold": tau})


async def _stream_chat_completions(
    runtime: GatewayRuntime, payload: ChatCompletionRequest
) -> StreamingResponse:
    """Route, then passthrough an OpenAI-compatible SSE stream.

    Streaming requests bypass the completion cache: a cached JSON body is not a
    valid token stream, and replaying cached tokens would hide TTFT. Shadow
    scoring stays non-blocking because ``score_messages`` already schedules it
    as a background task before the upstream stream starts.
    """

    started = time.perf_counter()
    decision = await score_messages(
        runtime.router,
        payload.messages,
        request_id=payload.user,
    )
    runtime.metrics.observe_decision(decision.latency_ms)
    proposed = _apply_threshold(decision, _effective_threshold(runtime.settings))

    try:
        chunks, served_tier, fallback, model = await _open_stream_with_fallback(
            runtime, payload, proposed
        )
    except HTTPException:
        runtime.metrics.observe_request(time.perf_counter() - started)
        raise
    except BackendError as exc:
        runtime.metrics.record_request(proposed, "error")
        runtime.metrics.observe_request(time.perf_counter() - started)
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    header_fallback = fallback or decision.fallback
    score = _decision_score(decision)
    prompt_usage = usage_from_stream_text(payload, "", None)
    header_savings = estimate_savings_usd(prompt_usage, served_tier, runtime.settings)
    headers = _headers(
        tier=served_tier,
        confidence=decision.calibrated_prob,
        cache_status=CACHE_BYPASS,
        fallback=header_fallback,
        savings_usd=header_savings,
        score=score,
        variant=decision.variant,
    )
    headers["Cache-Control"] = "no-cache"
    headers["X-Accel-Buffering"] = "no"

    async def events() -> AsyncIterator[bytes]:
        ttft_recorded = False
        saw_done = False
        completion_parts: list[str] = []
        usage_payload: dict[str, int] | None = None
        buffer = ""
        try:
            async for raw in chunks:
                buffer += raw.decode("utf-8", errors="replace")
                parsed, buffer = split_sse_buffer(buffer)
                for data in parsed:
                    if data.strip() == "[DONE]":
                        saw_done = True
                    text = extract_delta_text(data)
                    if text:
                        completion_parts.append(text)
                    usage = extract_usage(data)
                    if usage is not None:
                        usage_payload = usage
                    if not ttft_recorded and event_has_token(data):
                        runtime.metrics.observe_ttft(
                            served_tier, model, time.perf_counter() - started
                        )
                        ttft_recorded = True
                yield raw
            if buffer.strip():
                parsed, _ = split_sse_buffer(buffer + "\n\n")
                for data in parsed:
                    if data.strip() == "[DONE]":
                        saw_done = True
                    text = extract_delta_text(data)
                    if text:
                        completion_parts.append(text)
            if not saw_done:
                yield SSE_DONE
            final_usage = usage_from_stream_text(
                payload, "".join(completion_parts), usage_payload
            )
            savings = estimate_savings_usd(final_usage, served_tier, runtime.settings)
            runtime.metrics.add_savings(savings)
            runtime.metrics.add_cost(
                estimate_tier_cost(final_usage, served_tier, runtime.settings)
            )
            runtime.metrics.record_request(served_tier, "success")
        except Exception as exc:
            logger.warning("stream failed after headers were sent: %s", exc)
            runtime.metrics.record_stream_error(served_tier, model)
            runtime.metrics.record_request(served_tier, "error")
            if served_tier is Tier.LOCAL:
                runtime.circuit_breaker.record_failure()
                runtime.metrics.set_circuit_state(runtime.circuit_breaker.state)
            yield format_sse(
                {
                    "error": {
                        "message": f"upstream stream failed: {exc}",
                        "type": "upstream_error",
                    }
                }
            )
            yield SSE_DONE
        finally:
            elapsed = time.perf_counter() - started
            runtime.metrics.observe_stream_duration(served_tier, model, elapsed)
            runtime.metrics.observe_request(elapsed)

    return StreamingResponse(events(), media_type=SSE_MEDIA_TYPE, headers=headers)


def create_app(
    settings: Settings | None = None,
    *,
    router: RouterProtocol | None = None,
    cache: CacheStore | None = None,
    local_backend: LLMBackend | None = None,
    frontier_backend: LLMBackend | None = None,
    circuit_breaker: CircuitBreaker | None = None,
    metrics: Metrics | None = None,
) -> FastAPI:
    """Build a gateway app. Tests inject backends, cache, and breaker as needed."""

    resolved = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        resolved_local = local_backend
        resolved_frontier = frontier_backend
        if resolved_local is None or resolved_frontier is None:
            built_local, built_frontier = _build_backends(resolved)
            resolved_local = resolved_local or built_local
            resolved_frontier = resolved_frontier or built_frontier
        runtime_metrics = metrics or Metrics()
        resolved_settings = await _settings_with_resolved_threshold(resolved)
        runtime = GatewayRuntime(
            settings=resolved_settings,
            router=router or _build_router(resolved_settings, runtime_metrics),
            cache=cache or await build_cache_store(resolved_settings),
            local_backend=resolved_local,
            frontier_backend=resolved_frontier,
            circuit_breaker=circuit_breaker
            or CircuitBreaker(
                failure_threshold=resolved_settings.circuit_breaker_failure_threshold,
                recovery_timeout_seconds=resolved_settings.circuit_breaker_recovery_timeout_seconds,
                half_open_success_threshold=resolved_settings.circuit_breaker_half_open_success_threshold,
            ),
            metrics=runtime_metrics,
        )
        runtime.ready = True
        runtime.metrics.set_circuit_state(runtime.circuit_breaker.state)
        app.state.runtime = runtime
        try:
            yield
        finally:
            runtime.ready = False
            await runtime.cache.close()
            await close_router(runtime.router)
            await runtime.local_backend.aclose()
            await runtime.frontier_backend.aclose()

    app = FastAPI(
        title=resolved.app_name,
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/healthz", response_model=HealthStatus)
    async def healthz() -> HealthStatus:
        return HealthStatus(status="ok")

    @app.get("/readyz")
    async def readyz(request: Request) -> JSONResponse:
        runtime = getattr(request.app.state, "runtime", None)
        if not isinstance(runtime, GatewayRuntime) or not runtime.ready:
            return JSONResponse(status_code=503, content={"status": "not_ready"})
        return JSONResponse(status_code=200, content={"status": "ready"})

    @app.get("/metrics")
    async def metrics_endpoint(request: Request) -> Response:
        runtime = _runtime(request)
        return Response(content=runtime.metrics.render(), media_type="text/plain; version=0.0.4")

    @app.get("/v1/models", response_model=ModelList)
    async def list_models(request: Request) -> ModelList:
        runtime = _runtime(request)
        return ModelList(
            data=[
                ModelCard(id=runtime.settings.local_model_name, owned_by="local"),
                ModelCard(id=runtime.settings.frontier_model_name, owned_by="frontier"),
            ]
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(payload: ChatCompletionRequest, request: Request) -> Response:
        runtime = _runtime(request)
        if not runtime.ready:
            raise HTTPException(status_code=503, detail="gateway is not ready")
        if payload.stream:
            return await _stream_chat_completions(runtime, payload)

        started = time.perf_counter()
        cacheable = request_is_cacheable(payload, runtime.settings)
        cache_status = CACHE_BYPASS
        cache_key = cache_key_for_request(payload) if cacheable else ""

        if cacheable:
            cached = await runtime.cache.get(cache_key)
            if cached is not None:
                envelope = json.loads(cached)
                runtime.metrics.record_cache(hit=True)
                runtime.metrics.record_request(Tier(envelope["tier"]), "cache_hit")
                runtime.metrics.observe_request(time.perf_counter() - started)
                confidence = float(envelope["confidence"])
                headers = _headers(
                    tier=Tier(envelope["tier"]),
                    confidence=confidence,
                    cache_status=CACHE_HIT,
                    fallback=bool(envelope["fallback"]),
                    savings_usd=float(envelope["savings_usd"]),
                    score=float(envelope.get("score", 1.0 - confidence)),
                    variant=str(envelope.get("variant", "heuristic")),
                )
                return JSONResponse(content=envelope["response"], headers=headers)
            runtime.metrics.record_cache(hit=False)
            cache_status = CACHE_MISS

        decision = await score_messages(
            runtime.router,
            payload.messages,
            request_id=payload.user,
        )
        runtime.metrics.observe_decision(decision.latency_ms)
        proposed = _apply_threshold(decision, _effective_threshold(runtime.settings))

        try:
            response, served_tier, fallback = await _complete_with_fallback(
                runtime, payload, proposed
            )
        except HTTPException:
            runtime.metrics.observe_request(time.perf_counter() - started)
            raise
        except BackendError as exc:
            runtime.metrics.record_request(proposed, "error")
            runtime.metrics.observe_request(time.perf_counter() - started)
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        usage = usage_from_response(payload, response)
        savings = estimate_savings_usd(usage, served_tier, runtime.settings)
        runtime.metrics.add_savings(savings)
        runtime.metrics.add_cost(estimate_tier_cost(usage, served_tier, runtime.settings))
        runtime.metrics.record_request(served_tier, "success")
        runtime.metrics.observe_request(time.perf_counter() - started)
        header_fallback = fallback or decision.fallback
        score = _decision_score(decision)

        body: dict[str, Any] = response.model_dump(mode="json")
        if cacheable:
            envelope = {
                "response": body,
                "tier": served_tier.value,
                "confidence": decision.calibrated_prob,
                "fallback": header_fallback,
                "savings_usd": savings,
                "score": score,
                "variant": decision.variant,
            }
            await runtime.cache.set(
                cache_key,
                json.dumps(envelope),
                runtime.settings.cache_ttl_seconds,
            )

        headers = _headers(
            tier=served_tier,
            confidence=decision.calibrated_prob,
            cache_status=cache_status,
            fallback=header_fallback,
            savings_usd=savings,
            score=score,
            variant=decision.variant,
        )
        return JSONResponse(content=body, headers=headers)

    @app.get("/", response_class=PlainTextResponse)
    async def root() -> str:
        return "llm-cost-reduction-router Phase 2 gateway"

    return app


app = create_app()


def run() -> None:
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "llm_router.gateway.app:app",
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
    )
