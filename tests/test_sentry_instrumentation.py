"""Verify Sentry SDK 3.1.0 GenAI spans, sibling ordering, Conversations IDs, and error promotion."""

from __future__ import annotations

import httpx
import pytest

from backend.agents import run_investigation_session
from backend.app import app
from backend.ledger_db import init_and_seed_ledger
from backend.telemetry import RECORDER, init_telemetry


@pytest.mark.asyncio
async def test_sentry_genai_span_topology_and_conversations() -> None:
    init_telemetry(force=True, dsn_override="", persist_path=None)
    RECORDER.clear()
    init_and_seed_ledger(force_reset=True)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://reconrail.local") as client:
        buggy = await run_investigation_session(
            client=client, mode="buggy", conversation_id="conv_ci_buggy", dry_run=True
        )
        probe = await run_investigation_session(
            client=client, mode="contract_probe", conversation_id="conv_ci_probe", dry_run=True
        )
        patched = await run_investigation_session(
            client=client, mode="patched", conversation_id="conv_ci_patched", dry_run=True
        )

    # Assert exact metrics direction: patched uses dramatically fewer tokens and hits 100% accuracy.
    assert buggy["metrics"]["accuracy_pct"] == 0.0
    assert patched["metrics"]["accuracy_pct"] == 100.0
    assert patched["metrics"]["total_tokens"] < buggy["metrics"]["total_tokens"] * 0.35

    # Inspect captured Sentry spans on patched run.
    spans = patched["spans"]
    ops = {s["op"] for s in spans}
    assert "http.server" in ops
    assert "gen_ai.invoke_agent" in ops
    assert "gen_ai.chat" in ops
    assert "gen_ai.execute_tool" in ops
    assert "gen_ai.handoff" in ops
    assert "http.client" in ops
    assert "db.sql.query" in ops

    # Verify gen_ai.conversation.id attached across all GenAI spans.
    genai_spans = [s for s in spans if s["op"].startswith("gen_ai.")]
    assert len(genai_spans) >= 8
    for sp in genai_spans:
        assert sp["attributes"].get("gen_ai.conversation.id") == "conv_ci_patched"

    # Verify sibling rule: gen_ai.chat spans are NOT parents of gen_ai.execute_tool spans.
    chat_span_ids = {s["span_id"] for s in spans if s["op"] == "gen_ai.chat"}
    tool_spans = [s for s in spans if s["op"] == "gen_ai.execute_tool"]
    assert len(tool_spans) >= 5
    for ts in tool_spans:
        assert ts.get("parent_span_id") not in chat_span_ids
        assert "gen_ai.tool.call.arguments" in ts["attributes"]
        assert "gen_ai.tool.call.result" in ts["attributes"]

    # Verify token attributes exist on every gen_ai.chat span.
    for cs in [s for s in spans if s["op"] == "gen_ai.chat"]:
        assert cs["attributes"].get("gen_ai.usage.input_tokens", 0) > 0
        assert cs["attributes"].get("gen_ai.usage.output_tokens", 0) > 0
        assert cs["attributes"].get("gen_ai.usage.total_tokens", 0) > 0

    # Verify semantic contract probe promoted HTTP 200 silent truncation into an error span + event.
    probe_tools = [s for s in probe["spans"] if s["op"] == "gen_ai.execute_tool"]
    assert len(probe_tools) == 1
    assert probe_tools[0]["status"] == "error"
    assert probe_tools[0]["attributes"].get("tool.success") is False
    assert probe_tools[0]["attributes"].get("error.type") == "ToolSemanticContractError"
    assert len(probe["events"]) >= 1
