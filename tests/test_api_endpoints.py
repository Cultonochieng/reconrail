"""Verify FastAPI endpoints, Pydantic validation, and hardened HTTP security headers."""

from __future__ import annotations

import httpx
import pytest

from backend.app import app
from backend.ledger_db import BATCH_ID, init_and_seed_ledger
from backend.telemetry import init_telemetry


@pytest.mark.asyncio
async def test_api_health_scenarios_and_security_headers() -> None:
    init_telemetry(force=True, dsn_override="", persist_path=None)
    init_and_seed_ledger(force_reset=True)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://reconrail.local") as client:
        r_health = await client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["batch_id"] == BATCH_ID
        assert r_health.headers["x-content-type-options"] == "nosniff"
        assert r_health.headers["x-frame-options"] == "DENY"
        assert "frame-ancestors 'none'" in r_health.headers["content-security-policy"]

        r_scen = await client.get("/api/scenarios")
        assert r_scen.status_code == 200
        assert len(r_scen.json()["turns"]) == 3

        r_inv = await client.post(
            "/api/investigate",
            json={"batch_id": BATCH_ID, "mode": "patched", "dry_run": True},
        )
        assert r_inv.status_code == 200
        body = r_inv.json()
        assert body["metrics"]["accuracy_pct"] == 100.0
        assert body["journal"]["balanced"] is True

        r_bad = await client.post(
            "/api/investigate",
            json={"batch_id": BATCH_ID, "mode": "invalid_mode"},
        )
        assert r_bad.status_code == 422
