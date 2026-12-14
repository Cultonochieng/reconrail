"""Verify v1 silent HTTP-200 bugs vs v2 Semantic Tool Contract Guard and Decimal FX math."""

from __future__ import annotations

import httpx
import pytest

from backend.app import app
from backend.ledger_db import BATCH_ID, init_and_seed_ledger
from backend.telemetry import RECORDER, init_telemetry, set_conversation_context
from backend.tools import (
    ToolSemanticContractError,
    tool_build_balanced_journal,
    tool_compute_fx_variance_v1,
    tool_compute_fx_variance_v2,
    tool_fetch_gateway_settlements_v1,
    tool_fetch_gateway_settlements_v2,
    tool_fetch_webhooks_v1,
    tool_fetch_webhooks_v2,
)


@pytest.mark.asyncio
async def test_v1_drops_pagination_and_bloats_webhooks() -> None:
    init_telemetry(force=True, dsn_override="", persist_path=None)
    init_and_seed_ledger(force_reset=True)
    set_conversation_context("conv_test_v1", turn_index=1)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://reconrail.local") as client:
        stl_v1 = await tool_fetch_gateway_settlements_v1(client, "LedgerInvestigator", BATCH_ID)
        assert stl_v1.payload["http_status"] == 200
        assert stl_v1.payload["returned"] == 50
        assert stl_v1.payload["batch_total_rows"] == 184
        assert stl_v1.payload["has_more"] is True
        assert stl_v1.payload["anomalies_found_in_page"] == []

        wh_v1 = await tool_fetch_webhooks_v1(client, "LedgerInvestigator", BATCH_ID)
        wh_v2 = await tool_fetch_webhooks_v2(client, "FXAuditSpecialist", BATCH_ID)
        assert wh_v1.est_tokens > wh_v2.est_tokens * 10

        fx_v1 = await tool_compute_fx_variance_v1(client, "FXAuditSpecialist", "FX-WIN-02", "10707008.00")
        assert fx_v1.payload["scale_applied"] is False
        assert fx_v1.payload["computed_variance_usd"] == "49.21"


@pytest.mark.asyncio
async def test_v2_semantic_contract_guard_and_exact_reconciliation() -> None:
    init_telemetry(force=True, dsn_override="", persist_path=None)
    RECORDER.clear()
    init_and_seed_ledger(force_reset=True)
    set_conversation_context("conv_test_v2", turn_index=1)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://reconrail.local") as client:
        with pytest.raises(ToolSemanticContractError) as exc_info:
            await tool_fetch_gateway_settlements_v2(
                client, "LedgerInvestigator", BATCH_ID, strict_contract_probe=True
            )
        assert exc_info.value.contract_code == "SILENT_HTTP200_PAGINATION_DROP"

        drained = await tool_fetch_gateway_settlements_v2(
            client, "TriageCoordinator", BATCH_ID, strict_contract_probe=False
        )
        assert drained.payload["pages_drained"] == 4
        assert drained.payload["rows_scanned"] == 184
        assert drained.payload["anomaly_count"] == 3
        assert drained.payload["reconciled_shortfall_usd"] == "14,820.50"

        fx_v2 = await tool_compute_fx_variance_v2(
            client, "FXAuditSpecialist", "FX-WIN-02", 1_070_700_800
        )
        assert fx_v2.payload["scale_applied"] is True
        assert fx_v2.payload["locked_usd"] == "83,648.50"
        assert fx_v2.payload["settled_usd"] == "78,728.00"
        assert fx_v2.payload["variance_usd"] == "4,920.50"

        jrn = tool_build_balanced_journal(
            "JournalVerifier", BATCH_ID, 1_482_050, drained.payload["anomalies"]
        )
        assert jrn.success is True
        assert jrn.payload["balanced"] is True
        assert jrn.payload["residual_variance_usd"] == "0.00"
        assert len(jrn.payload["payout_holds"]) == 1
        assert jrn.payload["payout_holds"][0]["payout_id"] == "PO-9914"
