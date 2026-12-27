"""Drop-in Chat Completions client matching ai_sanitizator-main local llama.cpp calls.

The sanitizer rewrite path talks to an OpenAI-compatible server and sends extra
llama.cpp fields (``chat_template_kwargs``, ``min_p``, ``n``) with a long timeout.
Point ``LLM_BASE_URL`` at this gateway and keep the same payload.
"""

from __future__ import annotations

import os
from typing import Any

import httpx

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8000/v1")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "unused-in-mock-mode")
LLM_MODEL = os.environ.get("LLM_MODEL", "local-llama")
LLM_TIMEOUT_SECONDS = float(os.environ.get("LLM_TIMEOUT_SECONDS", "900"))

REWRITE_PROMPT = (
    "Rewrite the following paragraph so it sounds natural and human, "
    "preserving the original meaning:\n\n"
    "The implementation leverages a robust framework to facilitate seamless integration."
)


def rewrite_payload(text: str = REWRITE_PROMPT) -> dict[str, Any]:
    """Payload shape used by ``text-rewriting/local_model.py``."""

    return {
        "model": LLM_MODEL,
        "messages": [
            {
                "role": "system",
                "content": "You rewrite AI-sounding text into a natural human voice.",
            },
            {"role": "user", "content": text},
        ],
        "temperature": 0.7,
        "min_p": 0.05,
        "n": 1,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def rewrite(text: str = REWRITE_PROMPT) -> dict[str, Any]:
    url = LLM_BASE_URL.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json",
    }
    with httpx.Client(timeout=LLM_TIMEOUT_SECONDS) as client:
        response = client.post(url, headers=headers, json=rewrite_payload(text))
        response.raise_for_status()
        body: dict[str, Any] = response.json()
        body["_router_headers"] = {
            "tier": response.headers.get("X-Router-Tier"),
            "score": response.headers.get("X-Router-Score"),
            "variant": response.headers.get("X-Router-Variant"),
            "fallback": response.headers.get("X-Router-Fallback"),
        }
        return body


def main() -> None:
    result = rewrite()
    content = result["choices"][0]["message"]["content"]
    print(content)
    print(result["_router_headers"])


if __name__ == "__main__":
    main()
