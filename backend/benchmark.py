"""Live open-weight benchmark runner for ReconRail (v1 buggy vs contract_probe vs v2 patched)."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
from pathlib import Path
from typing import Any

import httpx

from backend.agents import run_investigation_session
from backend.app import app
from backend.config import BENCHMARK_JSON_PATH, ROOT_DIR, load_settings
from backend.ledger_db import BATCH_ID, init_and_seed_ledger
from backend.telemetry import RECORDER, flush_telemetry, init_telemetry

WEB_TRACES_PATH = ROOT_DIR / "web" / "src" / "data" / "verifiedTraces.json"


async def run_full_benchmark(*, dry_run: bool = False) -> dict[str, Any]:
    live_sentry = init_telemetry(force=True)
    RECORDER.clear()
    summary = init_and_seed_ledger(force_reset=True)
    settings = load_settings()

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://reconrail.local") as client:
        buggy = await run_investigation_session(
            client=client,
            mode="buggy",
            batch_id=BATCH_ID,
            conversation_id=f"conv_reconrail_v1_buggy_{stamp}",
            dry_run=dry_run,
        )
        # Brief pause to respect free-tier open-weight TPM windows cleanly.
        if not dry_run:
            await asyncio.sleep(2.0)

        probe = await run_investigation_session(
            client=client,
            mode="contract_probe",
            batch_id=BATCH_ID,
            conversation_id=f"conv_reconrail_probe_{stamp}",
            dry_run=dry_run,
        )

        patched = await run_investigation_session(
            client=client,
            mode="patched",
            batch_id=BATCH_ID,
            conversation_id=f"conv_reconrail_v2_patched_{stamp}",
            dry_run=dry_run,
        )

    flush_telemetry(timeout=5.0)

    b_tok = max(1, buggy["metrics"]["total_tokens"])
    p_tok = patched["metrics"]["total_tokens"]
    b_lat = max(1.0, buggy["metrics"]["total_latency_ms"])
    p_lat = patched["metrics"]["total_latency_ms"]
    b_cost = max(1e-9, buggy["metrics"]["cost_usd"])
    p_cost = patched["metrics"]["cost_usd"]

    payload: dict[str, Any] = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "live_sentry_dsn_sent": live_sentry,
        "dry_run": dry_run,
        "batch": {
            "batch_id": summary.batch_id,
            "total_rows": summary.total_rows,
            "expected_usd_cents": summary.expected_usd_cents,
            "settled_usd_cents": summary.settled_usd_cents,
            "shortfall_usd_cents": summary.shortfall_usd_cents,
        },
        "models": {
            "primary": settings.primary_model,
            "specialist": settings.specialist_model,
        },
        "deltas": {
            "token_reduction_pct": round(((b_tok - p_tok) / b_tok) * 100.0, 1),
            "latency_reduction_pct": round(((b_lat - p_lat) / b_lat) * 100.0, 1),
            "cost_reduction_pct": round(((b_cost - p_cost) / b_cost) * 100.0, 1),
            "tokens_saved_per_run": b_tok - p_tok,
            "cost_saved_per_1000_runs_usd": round((b_cost - p_cost) * 1000.0, 2),
        },
        "runs": {
            "buggy": buggy,
            "contract_probe": probe,
            "patched": patched,
        },
    }

    BENCHMARK_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    BENCHMARK_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    WEB_TRACES_PATH.parent.mkdir(parents=True, exist_ok=True)
    WEB_TRACES_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    result = asyncio.run(run_full_benchmark(dry_run=False))
    b = result["runs"]["buggy"]["metrics"]
    p = result["runs"]["patched"]["metrics"]
    d = result["deltas"]
    print("Benchmark written to:", BENCHMARK_JSON_PATH)
    print(f"Live Sentry DSN active: {result['live_sentry_dsn_sent']}")
    print(
        f"v1 Buggy   -> tokens={b['total_tokens']:,}, latency={b['total_latency_ms']:.0f}ms, "
        f"cost=${b['cost_usd']:.5f}, accuracy={b['accuracy_pct']}%, spans={b['span_count']}"
    )
    print(
        f"v2 Patched -> tokens={p['total_tokens']:,}, latency={p['total_latency_ms']:.0f}ms, "
        f"cost=${p['cost_usd']:.5f}, accuracy={p['accuracy_pct']}%, spans={p['span_count']}"
    )
    print(
        f"Deltas     -> token_reduction={d['token_reduction_pct']}%, "
        f"latency_reduction={d['latency_reduction_pct']}%, "
        f"cost_reduction={d['cost_reduction_pct']}%"
    )


if __name__ == "__main__":
    main()
