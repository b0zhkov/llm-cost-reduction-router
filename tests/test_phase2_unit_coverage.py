"""Torch-free coverage for Phase 2 serving, bootstrap helpers, and canary paths."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from llm_router.router_service import bootstrap as bootstrap_mod
from llm_router.router_service.app import create_app
from llm_router.router_service.bootstrap import (
    artifact_paths,
    artifacts_exist,
    ensure_artifacts,
)
from llm_router.router_service.cli import main as scorer_main
from llm_router.router_service.config import RouterServiceSettings, get_router_service_settings
from llm_router.router_service.model import OnnxRouterModel, RouterModelMetadata, _sigmoid
from llm_router.router_service.schemas import ScoreRequest, conversation_text
from llm_router.router_service.tokenize import encode_texts, hash_token
from llm_router.routing.canary import (
    CanaryShadowRouter,
    conversation_identity,
    select_canary_variant,
)
from llm_router.routing.heuristic import HeuristicRouter
from llm_router.routing.scoring import close_router, score_messages
from llm_router.schemas import ChatMessage, RoutingDecision, Tier

MESSAGES = [ChatMessage(role="user", content="Say hello")]


class _FakeInput:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeSession:
    def __init__(
        self,
        *_args: object,
        logit: float = 1.25,
        inputs: tuple[str, ...] | None = None,
    ) -> None:
        self.logit = logit
        self._inputs = inputs or ("input_ids", "attention_mask")

    def get_inputs(self) -> list[_FakeInput]:
        return [_FakeInput(name) for name in self._inputs]

    def run(self, *_args: object, **_kwargs: object) -> list[np.ndarray]:
        return [np.asarray([self.logit], dtype=np.float32)]


def _write_metadata(path: Path, **overrides: Any) -> None:
    payload = {
        "temperature": 1.2,
        "optimal_tau": 0.65,
        "vocab_size": 4096,
        "max_length": 96,
        "router_version": "tiny-router-v1",
    }
    payload.update(overrides)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_settings_resolve_default_and_override_paths(tmp_path: Path) -> None:
    settings = RouterServiceSettings(
        router_model_dir=tmp_path,
        router_model_path="",
        router_metadata_path="",
    )
    assert settings.router_model_path is None
    assert settings.resolved_model_path() == tmp_path / "router.onnx"
    assert settings.resolved_metadata_path() == tmp_path / "router_metadata.json"
    custom = RouterServiceSettings(
        router_model_path=tmp_path / "custom.onnx",
        router_metadata_path=tmp_path / "custom.json",
    )
    assert custom.resolved_model_path() == tmp_path / "custom.onnx"
    assert custom.resolved_metadata_path() == tmp_path / "custom.json"
    get_router_service_settings.cache_clear()
    assert get_router_service_settings().router_port == 8001


def test_bootstrap_helpers_and_metadata_fill(tmp_path: Path) -> None:
    onnx_path, metadata_path = artifact_paths(tmp_path)
    assert artifacts_exist(onnx_path, metadata_path) is False
    onnx_path.write_bytes(b"onnx")
    _write_metadata(metadata_path)
    assert artifacts_exist(onnx_path, metadata_path) is True
    found = ensure_artifacts(
        onnx_path=onnx_path,
        metadata_path=metadata_path,
        auto_bootstrap=False,
    )
    assert found == (onnx_path, metadata_path)
    bootstrap_mod._ensure_serving_metadata(metadata_path)
    filled = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert filled["threshold"] == 0.65
    assert filled["optimal_tau"] == 0.65
    assert filled["quality_retention_target"] == 0.95
    assert filled["model_version"] == "tiny-router-v1"
    assert filled["tokenizer"]["type"] == "hashed-crc32"


def test_ensure_artifacts_bootstraps_when_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_bootstrap(output_dir: Path, *, epochs: int = 12, seed: int = 13) -> tuple[Path, Path]:
        onnx_path = output_dir / "router.onnx"
        metadata_path = output_dir / "router_metadata.json"
        onnx_path.write_bytes(b"onnx")
        _write_metadata(metadata_path)
        return onnx_path, metadata_path

    monkeypatch.setattr(bootstrap_mod, "bootstrap_tiny_bundle", fake_bootstrap)
    onnx_path, metadata_path = ensure_artifacts(
        onnx_path=tmp_path / "router.onnx",
        metadata_path=tmp_path / "router_metadata.json",
        auto_bootstrap=True,
        epochs=2,
        seed=1,
    )
    assert onnx_path.is_file()
    assert metadata_path.is_file()


def test_ensure_artifacts_raises_when_bootstrap_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        bootstrap_mod,
        "bootstrap_tiny_bundle",
        lambda *_args, **_kwargs: (tmp_path / "missing.onnx", tmp_path / "missing.json"),
    )
    with pytest.raises(FileNotFoundError, match="bootstrap finished"):
        ensure_artifacts(
            onnx_path=tmp_path / "router.onnx",
            metadata_path=tmp_path / "router_metadata.json",
            auto_bootstrap=True,
        )


def test_bootstrap_requires_train_extra(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "torch" or name.startswith("llm_router.training"):
            raise ImportError("missing train extra")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="train extra"):
        bootstrap_mod.bootstrap_tiny_bundle(tmp_path)


def test_bootstrap_main_invokes_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    called: dict[str, object] = {}

    def fake_bootstrap(output_dir: Path, *, epochs: int = 12, seed: int = 13) -> tuple[Path, Path]:
        called["output_dir"] = output_dir
        called["epochs"] = epochs
        called["seed"] = seed
        return output_dir / "router.onnx", output_dir / "router_metadata.json"

    monkeypatch.setattr(bootstrap_mod, "bootstrap_tiny_bundle", fake_bootstrap)
    monkeypatch.setattr(
        "sys.argv",
        ["bootstrap", "--output-dir", str(tmp_path), "--epochs", "3", "--seed", "7"],
    )
    bootstrap_mod.main()
    assert called["output_dir"] == tmp_path
    assert called["epochs"] == 3
    assert called["seed"] == 7


def test_metadata_and_sigmoid_branches() -> None:
    meta = RouterModelMetadata.from_mapping({"temperature": 1.0, "threshold": 0.4})
    assert meta.threshold == 0.4
    assert meta.model_version == "unknown"
    with pytest.raises(ValueError, match="temperature"):
        RouterModelMetadata.from_mapping({"temperature": 0.0})
    assert _sigmoid(1.5) > 0.5
    assert _sigmoid(-1.5) < 0.5


def test_onnx_model_loads_mocked_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    onnx_path = tmp_path / "router.onnx"
    metadata_path = tmp_path / "router_metadata.json"
    onnx_path.write_bytes(b"onnx")
    _write_metadata(
        metadata_path,
        tokenizer={"type": "hashed-crc32", "vocab_size": 128, "max_length": 16},
    )

    monkeypatch.setattr(
        "onnxruntime.InferenceSession",
        lambda *_args, **_kwargs: _FakeSession(logit=-2.0),
    )
    model = OnnxRouterModel(
        onnx_path,
        metadata_path,
        threshold_override=0.5,
        model_version_override="override-v2",
    )
    assert model.ready is True
    assert model.model_version == "override-v2"
    result = model.score_text("Prove the theorem")
    assert result.tier is Tier.FRONTIER
    assert result.p_escalate > 0.5
    monkeypatch.setattr(
        "onnxruntime.InferenceSession",
        lambda *_args, **_kwargs: _FakeSession(logit=3.0),
    )
    local = OnnxRouterModel(onnx_path)
    scored = local.score_text("hello")
    assert scored.tier is Tier.LOCAL


def test_onnx_model_rejects_missing_or_invalid_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(FileNotFoundError, match="ONNX model"):
        OnnxRouterModel(tmp_path / "missing.onnx")
    onnx_path = tmp_path / "router.onnx"
    onnx_path.write_bytes(b"onnx")
    with pytest.raises(FileNotFoundError, match="metadata"):
        OnnxRouterModel(onnx_path)
    metadata_path = tmp_path / "router_metadata.json"
    metadata_path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        OnnxRouterModel(onnx_path, metadata_path)
    _write_metadata(metadata_path)
    monkeypatch.setattr(
        "onnxruntime.InferenceSession",
        lambda *_args, **_kwargs: _FakeSession(inputs=("wrong",)),
    )
    with pytest.raises(ValueError, match="input_ids"):
        OnnxRouterModel(onnx_path, metadata_path)


def test_router_service_unready_score_and_error_paths(tmp_path: Path) -> None:
    settings = RouterServiceSettings(router_model_dir=tmp_path, router_auto_bootstrap=False)
    with TestClient(create_app(settings)) as client:
        scored = client.post("/score", json={"prompt": "hello"})
        ready = client.get("/readyz")
    assert scored.status_code == 503
    assert ready.status_code == 503

    class _Boom:
        ready = True
        model_version = "boom"

        def score_text(self, text: str) -> None:
            raise RuntimeError(f"bad score for {text}")

    with TestClient(create_app(settings, model=_Boom())) as client:  # type: ignore[arg-type]
        failed = client.post("/score", json={"system_prompt": "sys only"})
    assert failed.status_code == 500


def test_score_request_system_prompt_only_and_empty_message() -> None:
    payload = ScoreRequest(system_prompt="Only system")
    assert conversation_text(payload) == "Only system"
    empty = ScoreRequest(messages=[ChatMessage(role="user", content=None)])
    assert conversation_text(empty) == ""
    multimodal = ScoreRequest(
        messages=[ChatMessage(role="user", content=[{"type": "text"}, {"text": "kept"}])]
    )
    assert "kept" in conversation_text(multimodal)


def test_tokenizer_edge_cases() -> None:
    with pytest.raises(ValueError, match="vocab_size"):
        hash_token("hello", 2)
    with pytest.raises(ValueError, match="max_length"):
        encode_texts(["hello"], max_length=0)
    ids, mask = encode_texts(["!!!"], max_length=4)
    assert int(ids[0][0]) == 1
    assert int(mask[0].sum()) == 1
    long_ids, _mask = encode_texts(["one two three four five"], max_length=2)
    assert long_ids.shape[1] == 2


def test_cli_main_delegates_to_run(monkeypatch: pytest.MonkeyPatch) -> None:
    called = {"run": False}

    def fake_run() -> None:
        called["run"] = True

    monkeypatch.setattr("llm_router.router_service.cli.run", fake_run)
    scorer_main()
    assert called["run"] is True


def test_app_run_invokes_uvicorn(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_run(*_args: object, **kwargs: object) -> None:
        captured.update(kwargs)

    monkeypatch.setattr("uvicorn.run", fake_run)
    from llm_router.router_service.app import run

    run()
    assert captured["factory"] is True
    assert captured["port"] == 8001


class _SyncRouter:
    def score(self, messages: Sequence[ChatMessage]) -> RoutingDecision:
        return HeuristicRouter().score(messages)


class _AsyncCloser:
    def __init__(self) -> None:
        self.closed = False

    def score(self, messages: Sequence[ChatMessage]) -> RoutingDecision:
        return HeuristicRouter().score(messages)

    async def ascore(self, messages: Sequence[ChatMessage], **_kwargs: object) -> RoutingDecision:
        return self.score(messages)

    async def aclose(self) -> None:
        self.closed = True


class _BadAsync:
    def score(self, messages: Sequence[ChatMessage]) -> RoutingDecision:
        return HeuristicRouter().score(messages)

    async def ascore(self, messages: Sequence[ChatMessage], **_kwargs: object) -> str:
        return "nope"


@pytest.mark.asyncio
async def test_score_messages_and_close_router_paths() -> None:
    sync_decision = await score_messages(_SyncRouter(), MESSAGES)
    assert sync_decision.router_version == "heuristic-v0"
    closer = _AsyncCloser()
    await close_router(closer)  # type: ignore[arg-type]
    assert closer.closed is True
    await close_router(_SyncRouter())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="RoutingDecision"):
        await score_messages(_BadAsync(), MESSAGES)  # type: ignore[arg-type]


def test_canary_sync_score_random_split_and_identity() -> None:
    with pytest.raises(ValueError, match="canary_weight"):
        CanaryShadowRouter(primary=_SyncRouter(), canary_weight=1.5)
    assert conversation_identity(MESSAGES, request_id="abc") == "abc"
    assert conversation_identity(MESSAGES)
    rng = __import__("random").Random(0)
    picks = {
        select_canary_variant(identity="x", weight=0.5, use_hash=False, rng=rng) for _ in range(20)
    }
    assert picks <= {"v1", "v2"}
    router = CanaryShadowRouter(primary=_SyncRouter(), candidate=_SyncRouter(), canary_weight=0.0)
    decision = router.score(MESSAGES)
    assert decision.variant in {"heuristic", "v1"}
    no_candidate = CanaryShadowRouter(primary=_SyncRouter())
    assert no_candidate.score(MESSAGES).selected_tier in {Tier.LOCAL, Tier.FRONTIER}


@pytest.mark.asyncio
async def test_canary_aclose_and_shadow_exception() -> None:
    class _Exploding:
        def score(self, messages: Sequence[ChatMessage]) -> RoutingDecision:
            return HeuristicRouter().score(messages)

        async def ascore(
            self, messages: Sequence[ChatMessage], **_kwargs: object
        ) -> RoutingDecision:
            raise RuntimeError("shadow down")

        async def aclose(self) -> None:
            return None

    primary = _AsyncCloser()
    router = CanaryShadowRouter(
        primary=primary,
        candidate=_Exploding(),
        shadow_enabled=True,
        metrics=None,
    )
    decision = await router.ascore(MESSAGES, request_id="req-9")
    assert decision.selected_tier in {Tier.LOCAL, Tier.FRONTIER}
    await router.aclose()
    assert primary.closed is True
