"""FastAPI ONNX scoring service with health, readiness, and Prometheus metrics."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from llm_router.router_service.bootstrap import ensure_artifacts
from llm_router.router_service.config import RouterServiceSettings, get_router_service_settings
from llm_router.router_service.metrics import RouterServiceMetrics
from llm_router.router_service.model import OnnxRouterModel
from llm_router.router_service.schemas import ScoreRequest, ScoreResponse, conversation_text
from llm_router.schemas import HealthStatus

logger = logging.getLogger("llm_router.router_service")


class RouterRuntime:
    """Initialized collaborators stored on ``app.state``."""

    def __init__(
        self,
        *,
        settings: RouterServiceSettings,
        model: OnnxRouterModel | None,
        metrics: RouterServiceMetrics,
    ) -> None:
        self.settings = settings
        self.model = model
        self.metrics = metrics

    @property
    def ready(self) -> bool:
        return self.model is not None and self.model.ready


def _runtime(request: Request) -> RouterRuntime:
    runtime = getattr(request.app.state, "runtime", None)
    if not isinstance(runtime, RouterRuntime):
        raise HTTPException(status_code=503, detail="router-service is not initialized")
    return runtime


def _load_model(settings: RouterServiceSettings) -> OnnxRouterModel:
    onnx_path, metadata_path = ensure_artifacts(
        onnx_path=settings.resolved_model_path(),
        metadata_path=settings.resolved_metadata_path(),
        auto_bootstrap=settings.router_auto_bootstrap,
        epochs=settings.router_bootstrap_epochs,
        seed=settings.router_bootstrap_seed,
    )
    return OnnxRouterModel(
        onnx_path,
        metadata_path,
        threshold_override=settings.router_threshold,
        model_version_override=settings.router_model_version,
    )


def create_app(
    settings: RouterServiceSettings | None = None,
    *,
    model: OnnxRouterModel | None = None,
    metrics: RouterServiceMetrics | None = None,
) -> FastAPI:
    """Build a router-service app. Tests inject a loaded model as needed."""

    resolved = settings or get_router_service_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        loaded = model
        runtime_metrics = metrics or RouterServiceMetrics()
        if loaded is None:
            try:
                loaded = _load_model(resolved)
            except Exception:
                logger.exception("failed to load ONNX router model")
                loaded = None
        runtime = RouterRuntime(settings=resolved, model=loaded, metrics=runtime_metrics)
        if loaded is not None:
            runtime_metrics.set_model_version(loaded.model_version)
            runtime_metrics.set_ready(True)
            logger.info("loaded router model_version=%s", loaded.model_version)
        else:
            runtime_metrics.set_ready(False)
        app.state.runtime = runtime
        try:
            yield
        finally:
            runtime_metrics.set_ready(False)

    app = FastAPI(
        title=resolved.app_name,
        version="0.2.0",
        lifespan=lifespan,
    )

    @app.get("/healthz", response_model=HealthStatus)
    async def healthz() -> HealthStatus:
        return HealthStatus(status="ok")

    @app.get("/readyz")
    async def readyz(request: Request) -> JSONResponse:
        runtime = getattr(request.app.state, "runtime", None)
        if not isinstance(runtime, RouterRuntime) or not runtime.ready:
            return JSONResponse(status_code=503, content={"status": "not_ready"})
        version = runtime.model.model_version if runtime.model is not None else ""
        metadata = getattr(runtime.model, "metadata", None) if runtime.model is not None else None
        threshold = getattr(metadata, "threshold", None)
        temperature = getattr(metadata, "temperature", None)
        return JSONResponse(
            status_code=200,
            content={
                "status": "ready",
                "model_version": version,
                "threshold": threshold,
                "optimal_tau": threshold,
                "temperature": temperature,
            },
        )

    @app.get("/metadata")
    async def metadata(request: Request) -> JSONResponse:
        runtime = _runtime(request)
        if runtime.model is None or not runtime.ready:
            raise HTTPException(status_code=503, detail="ONNX session is not loaded")
        model = runtime.model
        metadata = getattr(model, "metadata", None)
        threshold = getattr(metadata, "threshold", None)
        temperature = getattr(metadata, "temperature", None)
        calibrated = getattr(metadata, "calibrated", True)
        return JSONResponse(
            status_code=200,
            content={
                "model_version": model.model_version,
                "threshold": threshold,
                "optimal_tau": threshold,
                "temperature": temperature,
                "calibrated": calibrated,
            },
        )

    @app.get("/metrics")
    async def metrics_endpoint(request: Request) -> Response:
        runtime = _runtime(request)
        return Response(
            content=runtime.metrics.render(),
            media_type="text/plain; version=0.0.4",
        )

    @app.post("/score", response_model=ScoreResponse)
    async def score(payload: ScoreRequest, request: Request) -> ScoreResponse:
        runtime = _runtime(request)
        if runtime.model is None or not runtime.ready:
            runtime.metrics.record_request("unready")
            raise HTTPException(status_code=503, detail="ONNX session is not loaded")
        text = conversation_text(payload)
        try:
            result = runtime.model.score_text(text)
        except Exception as exc:
            runtime.metrics.record_request("error")
            logger.exception("ONNX scoring failed")
            raise HTTPException(status_code=500, detail=f"scoring failed: {exc}") from exc
        runtime.metrics.record_request("success")
        runtime.metrics.observe_score(latency_ms=result.latency_ms, p_escalate=result.p_escalate)
        return ScoreResponse(
            p_escalate=result.p_escalate,
            tier=result.tier,
            threshold=result.threshold,
            temperature=result.temperature,
            model_version=result.model_version,
            latency_ms=result.latency_ms,
            calibrated=result.calibrated,
        )

    return app


def run() -> None:
    import uvicorn

    settings = get_router_service_settings()
    uvicorn.run(
        "llm_router.router_service.app:create_app",
        factory=True,
        host=settings.router_host,
        port=settings.router_port,
        log_level=settings.log_level.lower(),
    )
