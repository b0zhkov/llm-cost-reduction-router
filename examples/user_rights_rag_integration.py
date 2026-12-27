"""Drop-in Chat Completions client matching user-rights-rag-system.

The RAG generator posts to ``{LLM_API_BASE}/chat/completions`` with a system
prompt, ``temperature=0``, and ``response_format={"type": "json_object"}``.
Point ``LLM_API_BASE`` at ``http://localhost:8000/v1``.
"""

from __future__ import annotations

import json
import os
from typing import Any

import httpx

LLM_API_BASE = os.environ.get("LLM_API_BASE", "http://localhost:8000/v1")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "unused-in-mock-mode")
LLM_MODEL = os.environ.get("LLM_MODEL", "local-llama")
LLM_TIMEOUT_SECONDS = float(os.environ.get("LLM_TIMEOUT_SECONDS", "45"))

SYSTEM_PROMPT = (
    "You are a bilingual legal-information assistant for Bulgarian and EU citizens. "
    "Answer ONLY from the supplied official provisions. "
    "This is general legal information, not legal advice."
)

PROMPTS = {
    "en_local": (
        "Language: en\n"
        "Domain: consumer\n"
        "Original question: How long do I have to return goods after withdrawing "
        "from an online purchase?\n"
        "Provisions:\n"
        "ID: consumer-rights|art.9\n"
        "Text: The consumer has 14 days to withdraw from a distance contract."
    ),
    "bg_local": (
        "Language: bg\n"
        "Domain: consumer\n"
        "Original question: В какъв срок трябва да върна стоката, ако се откажа?\n"
        "Provisions:\n"
        "ID: consumer-rights|art.9\n"
        "Text: Потребителят има право да се откаже от договора в 14-дневен срок."
    ),
    "en_frontier": (
        "Language: en\n"
        "Domain: labour\n"
        "Original question: Prove step by step how the statutory notice period "
        "and unused-leave compensation interact if I resign during probation, "
        "citing every obligation, deadline, and jurisdiction conflict.\n"
        "Provisions:\n"
        "ID: labour-code|art.326\n"
        "Text: Notice periods depend on contract type and tenure."
    ),
    "bg_frontier": (
        "Language: bg\n"
        "Domain: personal_data\n"
        "Original question: Анализирай стъпка по стъпка колизията между правото "
        "на изтриване и задължението за съхранение по данъчното законодателство, "
        "като цитираш всеки срок, санкция и компетентен орган.\n"
        "Provisions:\n"
        "ID: gdpr|art.17\n"
        "Text: Субектът на данни има право да поиска изтриване при условия."
    ),
}


def ask(prompt_key: str) -> dict[str, Any]:
    url = LLM_API_BASE.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": LLM_MODEL,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": PROMPTS[prompt_key]},
        ],
    }
    with httpx.Client(timeout=LLM_TIMEOUT_SECONDS) as client:
        response = client.post(url, headers=headers, json=payload)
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
    for key in PROMPTS:
        result = ask(key)
        print(f"=== {key} ===")
        print(json.dumps(result["_router_headers"], ensure_ascii=False))
        print(result["choices"][0]["message"]["content"][:240])


if __name__ == "__main__":
    main()
