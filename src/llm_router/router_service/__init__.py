"""Dedicated ONNX router scoring microservice."""

from llm_router.router_service.app import create_app
from llm_router.router_service.model import OnnxRouterModel

__all__ = ["OnnxRouterModel", "create_app"]
