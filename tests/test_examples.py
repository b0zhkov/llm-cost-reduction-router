"""Drop-in example payloads stay compatible with the two target apps."""

from __future__ import annotations

from examples.ai_sanitizator_integration import rewrite_payload
from examples.user_rights_rag_integration import PROMPTS


def test_sanitizer_payload_keeps_llamacpp_fields() -> None:
    payload = rewrite_payload()
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert payload["min_p"] == 0.05
    assert payload["n"] == 1
    assert payload["messages"]


def test_rag_prompts_cover_english_and_bulgarian() -> None:
    assert "en_local" in PROMPTS
    assert "bg_local" in PROMPTS
    assert "en_frontier" in PROMPTS
    assert "bg_frontier" in PROMPTS
    assert "Какъв" in PROMPTS["bg_local"] or "срок" in PROMPTS["bg_local"]
