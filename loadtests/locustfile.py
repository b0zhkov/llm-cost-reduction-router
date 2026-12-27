"""Locust mixed EN+BG workload for the OpenAI-compatible gateway.

Run against Compose or a port-forwarded kind gateway::

    locust -f loadtests/locustfile.py --host http://127.0.0.1:8000
"""

from __future__ import annotations

import random
from typing import Any

from locust import HttpUser, between, task

PROMPTS: tuple[dict[str, str], ...] = (
    {
        "name": "en-easy-sanitizer",
        "content": (
            "Polish this short paragraph and fix grammar: "
            "The team are going to the office tomorrow."
        ),
    },
    {
        "name": "en-hard-sanitizer",
        "content": (
            "Rewrite this dense academic paragraph for a journal, preserving citations, "
            "hedging, technical terms, and the author's argument structure. "
            "Flag every claim that lacks a source."
        ),
    },
    {
        "name": "bg-easy-sanitizer",
        "content": "Редактирай този кратък абзац и поправи граматиката: Екипа отиват в офиса утре.",
    },
    {
        "name": "bg-hard-rag",
        "content": (
            "Сравни две противоречащи си правни становища за правото на жалба, "
            "цитирай конкретни членове и отбележи къде практиката е неясна. "
            "Не измисляй източници."
        ),
    },
    {
        "name": "en-easy-rag",
        "content": "What documents do I need to renew a residence permit? Answer in two sentences.",
    },
    {
        "name": "en-hard-rag",
        "content": (
            "Analyze conflicting statutory interpretations of appeal deadlines across two "
            "jurisdictions, quote the controlling articles, and state which reading a "
            "first-instance clerk should apply."
        ),
    },
)


class GatewayUser(HttpUser):
    """POST /v1/chat/completions with a bilingual easy/hard mix."""

    wait_time = between(0.1, 0.4)

    @task
    def chat_completions(self) -> None:
        prompt = random.choice(PROMPTS)
        stream = random.random() < 0.35
        payload: dict[str, Any] = {
            "model": "local-llama",
            "messages": [{"role": "user", "content": prompt["content"]}],
            "temperature": 0,
            "stream": stream,
        }
        with self.client.post(
            "/v1/chat/completions",
            json=payload,
            name=f"/v1/chat/completions [{prompt['name']}]",
            catch_response=True,
            timeout=30,
        ) as response:
            if response.status_code != 200:
                response.failure(f"unexpected status {response.status_code}")
                return
            tier = response.headers.get("X-Router-Tier")
            variant = response.headers.get("X-Router-Variant")
            if tier not in {"local", "frontier"}:
                response.failure(f"missing or invalid X-Router-Tier: {tier!r}")
                return
            if not variant:
                response.failure("missing X-Router-Variant")
                return
            if stream and "data: [DONE]" not in response.text:
                response.failure("streaming response missing data: [DONE]")
                return
            response.success()
