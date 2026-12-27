# Drop-in integration examples

These scripts speak the same OpenAI Chat Completions dialect as the two target apps. Start the gateway first (`BACKEND_MODE=mock` is enough to inspect routing headers).

```bash
uvicorn llm_router.gateway.app:app --host 0.0.0.0 --port 8000
# or: docker compose up --build
```

## `ai_sanitizator-main`

The rewrite path in `text-rewriting/local_model.py` posts to a local OpenAI-compatible server with llama.cpp extras and a long timeout.

```bash
export LLM_BASE_URL=http://127.0.0.1:8000/v1
export LLM_API_KEY=unused-in-mock-mode
export LLM_MODEL=local-llama
export LLM_TIMEOUT_SECONDS=900
python examples/ai_sanitizator_integration.py
```

The example sends `chat_template_kwargs`, `min_p`, and `n`. The gateway preserves those fields (`extra="allow"`). Raise the gateway's `UPSTREAM_TIMEOUT_SECONDS` to `900` when `BACKEND_MODE=http` and rewrites can run for minutes.

## `user-rights-rag-system`

The RAG generator uses `LLM_API_BASE`, `LLM_API_KEY`, and `LLM_MODEL`. Keep the `/v1` suffix.

```bash
export LLM_API_BASE=http://localhost:8000/v1
export LLM_API_KEY=unused-in-mock-mode
export LLM_MODEL=local-llama
export LLM_TIMEOUT_SECONDS=45
python examples/user_rights_rag_integration.py
```

The script issues four citizen-rights prompts (EN/BG). Short grounded questions tend to stay on the local tier; long citation / conflict-analysis prompts escalate. Inspect `X-Router-Tier`, `X-Router-Score`, `X-Router-Variant`, and `X-Router-Fallback` on each response.

Equivalent app `.env` snippet:

```env
LLM_API_BASE=http://localhost:8000/v1
LLM_API_KEY=unused-in-mock-mode
LLM_MODEL=local-llama
LLM_TIMEOUT_SECONDS=45
```
