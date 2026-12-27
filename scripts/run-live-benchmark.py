#!/usr/bin/env python3
"""Thin wrapper around ``llm-router-live-eval``.

Examples:

    python scripts/run-live-benchmark.py --dry-run
    python scripts/run-live-benchmark.py --limit 4 --cheap-base-url http://127.0.0.1:8080/v1 \\
        --strong-base-url https://api.openai.com/v1 --strong-api-key "$FRONTIER_API_KEY" \\
        --judge-base-url https://api.openai.com/v1 --judge-api-key "$FRONTIER_API_KEY" \\
        --router-url http://127.0.0.1:8001 --stream
"""

from __future__ import annotations

from llm_router.live_eval import main

if __name__ == "__main__":
    main()
