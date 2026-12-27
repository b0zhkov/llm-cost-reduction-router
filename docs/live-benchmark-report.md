# Live empirical benchmark report

This file is a placeholder for a **live** run of `llm-router-live-eval`.

It is intentionally **not** populated with quality, latency, TTFT, or cost numbers.
Those values must come from real calls to a cheap endpoint, a strong endpoint,
and optionally a judge endpoint. CI only runs `--dry-run`, which validates the
80-prompt EN+BG dataset and prints a cost *estimate*.

## How to populate this report

```bash
pip install -e ".[dev]"

# Validate dataset, config, and estimated spend without calling models
llm-router-live-eval --dry-run

# Smoke test against local OpenAI-compatible servers
llm-router-live-eval --limit 4 --stream \
  --cheap-base-url http://127.0.0.1:8080/v1 --cheap-model local-llama \
  --strong-base-url http://127.0.0.1:8081/v1 --strong-model frontier-model \
  --judge-base-url http://127.0.0.1:8081/v1 --judge-model frontier-model \
  --router-url http://127.0.0.1:8001

# Full 80-prompt run (writes eval/live/results.jsonl and this report)
python scripts/run-live-benchmark.py --stream \
  --cheap-base-url "$CHEAP_BASE_URL" --cheap-api-key "$CHEAP_API_KEY" \
  --strong-base-url "$STRONG_BASE_URL" --strong-api-key "$STRONG_API_KEY" \
  --judge-base-url "$JUDGE_BASE_URL" --judge-api-key "$JUDGE_API_KEY" \
  --router-url http://127.0.0.1:8001
```

Dataset: [`data/real_world_prompts_en_bg.jsonl`](../data/real_world_prompts_en_bg.jsonl)
(40 English, 40 Bulgarian, balanced easy/hard). Prompts cover extraction,
classification, FAQ, sanitizer-style rewrites, coding, SQL, and EU/Bulgarian
citizen-rights questions representative of `ai_sanitizator-main` and
`user-rights-rag-system`.
