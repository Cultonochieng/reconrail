#!/usr/bin/env python3
"""Push live v1 buggy, contract_probe, and v2 patched Conversations straight to Sentry."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.benchmark import run_full_benchmark


def main() -> None:
    load_dotenv(ROOT / ".env")
    dsn = os.getenv("SENTRY_DSN", "").strip()
    if not dsn or dsn.startswith("https://local@localhost"):
        print("ERROR: Set a real SENTRY_DSN in .env or environment before running this script.")
        sys.exit(1)

    result = asyncio.run(run_full_benchmark(dry_run=False))
    runs = result["runs"]
    print("\nSent live Sentry Agent Tracing Conversations successfully:")
    for key in ("buggy", "contract_probe", "patched"):
        run = runs[key]
        m = run["metrics"]
        print(
            f"  - {key:14s} | conversation_id={run['conversation_id']} | "
            f"spans={m['span_count']} | tokens={m['total_tokens']:,} | "
            f"latency={m['total_latency_ms']:.0f}ms"
        )
    print("\nOpen Sentry -> Explore -> Agents (Spans & Conversations) to inspect and screenshot.")


if __name__ == "__main__":
    main()
