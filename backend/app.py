"""FastAPI application serving ReconRail internal gateway, live investigations, and traces."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.agents import DEFAULT_TURNS, run_investigation_session
from backend.config import BENCHMARK_JSON_PATH
from backend.gateway_mock import router as gateway_router
from backend.ledger_db import BATCH_ID, init_and_seed_ledger
from backend.telemetry import RECORDER, init_telemetry


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_telemetry()
    init_and_seed_ledger()
    yield


app = FastAPI(
    title="ReconRail API",
    version="0.2.0",
    description="Multi-agent cross-border settlement reconciliation instrumented with Sentry Agent Tracing.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:4173"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def security_headers_middleware(request: Request, call_next: Any) -> Response:
    response: Response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'self'"
    )
    return response


app.include_router(gateway_router)


class InvestigateRequest(BaseModel):
    batch_id: str = Field(default=BATCH_ID, min_length=3, max_length=64)
    mode: Literal["buggy", "patched", "contract_probe"] = "patched"
    dry_run: bool = False


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "reconrail",
        "version": "0.2.0",
        "batch_id": BATCH_ID,
    }


@app.get("/api/scenarios")
def list_scenarios() -> dict[str, Any]:
    return {
        "batch_id": BATCH_ID,
        "nostro_shortfall_usd": "14,820.50",
        "total_rows": 184,
        "turns": DEFAULT_TURNS,
        "modes": [
            {
                "id": "buggy",
                "label": "v1 Naive Agent (HTTP-200 Blind)",
                "description": "Silently drops cursor pages past row 50, dumps raw base64 webhooks, and ignores FX scale=100.",
            },
            {
                "id": "patched",
                "label": "v2 Sentry-Hardened Agent",
                "description": "Auto-drains cursors under Semantic Tool Contract Guard, prunes webhooks, normalizes ISO-4217 Decimal FX.",
            },
            {
                "id": "contract_probe",
                "label": "Semantic Contract Error Probe",
                "description": "Demonstrates Sentry promoting a silent HTTP 200 pagination drop into a red gen_ai.execute_tool error span.",
            },
        ],
    }


@app.post("/api/investigate")
async def investigate(req: InvestigateRequest) -> dict[str, Any]:
    init_telemetry()
    init_and_seed_ledger()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://reconrail.local") as client:
        return await run_investigation_session(
            client=client,
            mode=req.mode,
            batch_id=req.batch_id,
            dry_run=req.dry_run,
        )


@app.get("/api/benchmark")
def get_verified_benchmark() -> dict[str, Any]:
    if not BENCHMARK_JSON_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Verified benchmark has not been generated yet. Run python -m backend.benchmark.",
        )
    return json.loads(BENCHMARK_JSON_PATH.read_text(encoding="utf-8"))


@app.get("/api/traces")
def get_recorded_traces(conversation_id: str | None = None) -> dict[str, Any]:
    if conversation_id:
        spans = RECORDER.spans_for_conversation(conversation_id)
        events = RECORDER.events_for_conversation(conversation_id)
    else:
        spans = list(RECORDER.spans[-200:])
        events = list(RECORDER.events[-50:])
    return {"span_count": len(spans), "spans": spans, "events": events}
