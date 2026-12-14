"""Open-source multi-agent reconciliation harness instrumented with Sentry Agent Tracing."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass
from typing import Any

import httpx
from openai import AsyncOpenAI

from backend.config import estimate_cost_usd, load_settings
from backend.ledger_db import BATCH_ID, EXPECTED_SHORTFALL_USD_CENTS, cents_to_usd_str
from backend.telemetry import (
    RECORDER,
    chat_span,
    finalize_chat_span,
    flush_telemetry,
    http_turn_span,
    invoke_agent_span,
    record_handoff_span,
    set_conversation_context,
)
from backend.tools import (
    ToolSemanticContractError,
    tool_build_balanced_journal,
    tool_compute_fx_variance_v1,
    tool_compute_fx_variance_v2,
    tool_fetch_gateway_settlements_v1,
    tool_fetch_gateway_settlements_v2,
    tool_fetch_nostro_summary,
    tool_fetch_webhooks_v1,
    tool_fetch_webhooks_v2,
)

DEFAULT_TURNS = [
    (
        "Reconcile batch STL-2026-1214-KE. Why is our USD Nostro sweep short by "
        "$14,820.50 against captured M-Pesa and card settlements?"
    ),
    (
        "Inspect the mismatched high-value merchant payouts, verify FX lock windows, "
        "and isolate duplicate retry or chargeback reserve anomalies."
    ),
    (
        "Draft the balanced ledger adjustment journal entries summing to $14,820.50 "
        "and place holds on any duplicate payout IDs."
    ),
]


@dataclass
class LLMCallResult:
    content: str
    model: str
    provider: str
    input_tokens: int
    output_tokens: int
    cost_usd: float


class OpenWeightLLMClient:
    """
    Open-weight LLM caller targeting Groq primary (llama-3.3-70b-versatile / qwen/qwen3-32b)
    with automatic OpenRouter fallback and optional deterministic dry-run mode for CI tests.
    """

    def __init__(self, *, dry_run: bool = False) -> None:
        self.settings = load_settings()
        self.dry_run = dry_run
        self._groq = (
            AsyncOpenAI(
                api_key=self.settings.groq_api_key,
                base_url="https://api.groq.com/openai/v1",
                timeout=45.0,
            )
            if self.settings.groq_api_key and not dry_run
            else None
        )
        self._openrouter = (
            AsyncOpenAI(
                api_key=self.settings.openrouter_api_key,
                base_url="https://openrouter.ai/api/v1",
                timeout=45.0,
            )
            if self.settings.openrouter_api_key and not dry_run
            else None
        )

    async def complete(
        self,
        *,
        agent_name: str,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int = 380,
        tool_definitions: list[dict[str, Any]] | None = None,
    ) -> LLMCallResult:
        if self.dry_run or (self._groq is None and self._openrouter is None):
            return await self._dry_run_complete(
                agent_name=agent_name,
                model=model,
                messages=messages,
                tool_definitions=tool_definitions,
            )

        candidates: list[tuple[str, AsyncOpenAI, str]] = []
        if self._groq is not None:
            candidates.append(("groq", self._groq, model))
        if self._openrouter is not None:
            or_model = self.settings.openrouter_model
            candidates.append(("openrouter", self._openrouter, or_model))

        last_err: Exception | None = None
        for provider, client, target_model in candidates:
            with chat_span(
                agent_name=agent_name,
                model=target_model,
                provider=provider,
                messages=messages,
                tool_definitions=tool_definitions,
            ) as span:
                try:
                    # Bound reasoning verbosity on open-weight reasoning models so replies stay crisp.
                    extra_body: dict[str, Any] = {}
                    if "gpt-oss" in target_model and provider == "groq":
                        extra_body["reasoning_effort"] = "low"

                    resp = await client.chat.completions.create(
                        model=target_model,
                        messages=messages,  # type: ignore[arg-type]
                        temperature=0.1,
                        max_tokens=max(max_tokens, 420),
                        extra_body=extra_body or None,
                    )
                    choice = resp.choices[0]
                    content = (choice.message.content or "").strip()
                    usage = resp.usage
                    in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                    out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                    resp_model = getattr(resp, "model", None) or target_model
                    cost = finalize_chat_span(
                        span,
                        response_model=resp_model,
                        output_text=content,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        finish_reason=choice.finish_reason or "stop",
                    )
                    return LLMCallResult(
                        content=content,
                        model=resp_model,
                        provider=provider,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        cost_usd=cost,
                    )
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    span.set_attribute("error.type", type(exc).__name__)
                    span.set_attribute("error.message", str(exc)[:300])
                    # Pace briefly before falling back to secondary open-weight provider.
                    await asyncio.sleep(0.5)

        raise RuntimeError(f"All open-weight LLM providers failed: {last_err}")

    async def _dry_run_complete(
        self,
        *,
        agent_name: str,
        model: str,
        messages: list[dict[str, str]],
        tool_definitions: list[dict[str, Any]] | None = None,
    ) -> LLMCallResult:
        with chat_span(
            agent_name=agent_name,
            model=model,
            provider="groq-dry-run",
            messages=messages,
            tool_definitions=tool_definitions,
        ) as span:
            await asyncio.sleep(0.015)
            joined = "\n".join(m.get("content", "") for m in messages)
            in_tok = max(80, len(joined) // 4)
            if "DUPLICATE_RETRY_PAYOUT" in joined and "4,920.50" in joined:
                content = (
                    "Reconciled all 3 root causes totaling $14,820.50: "
                    "PO-9914 ($8,400.00 duplicate retry payout, hold placed), "
                    "PO-9882 ($4,920.50 expired FX-WIN-02 lock drift at 136.00 vs 128.00 KES/USD), "
                    "and CB-4410 ($1,500.00 unposted T+1 chargeback reserve)."
                )
            elif "scale_applied\": false" in joined or "49.21" in joined:
                content = (
                    "FX tool reports only $49.21 variance on FX-WIN-02 while Nostro is short $14,820.50. "
                    "Handing back to LedgerInvestigator to re-scan webhook archives for missing rows."
                )
            else:
                content = (
                    "Page 1 gateway settlements returned 50 clean rows with zero discrepancies. "
                    "Pulling raw webhook archive to locate the $14,820.50 Nostro gap."
                )
            out_tok = max(35, len(content) // 4)
            cost = finalize_chat_span(
                span,
                response_model=model,
                output_text=content,
                input_tokens=in_tok,
                output_tokens=out_tok,
            )
            return LLMCallResult(
                content=content,
                model=model,
                provider="groq-dry-run",
                input_tokens=in_tok,
                output_tokens=out_tok,
                cost_usd=cost,
            )


def _compact_raw_webhook_for_v1_context(raw_payload: dict[str, Any], max_events: int = 5) -> str:
    """
    Serialize unpruned webhook payloads for v1's naive context window.
    Includes headers, diagnostics, and raw base64 receipt slices (~3,400 tokens per dump)
    so real open-weight providers accept the prompt while still exhibiting massive token waste.
    """
    events = list(raw_payload.get("events", []))[:max_events]
    return json.dumps(
        {"batch_id": raw_payload.get("batch_id"), "count": len(events), "events": events}
    )


async def run_investigation_session(
    *,
    client: httpx.AsyncClient,
    mode: str,
    batch_id: str = BATCH_ID,
    turns: list[str] | None = None,
    conversation_id: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """
    Run a full 3-turn multi-agent settlement investigation in one of:
      - 'buggy'          (v1: silent HTTP-200 pagination drop, raw webhook context bomb, unscaled FX ping-pong)
      - 'patched'        (v2: Semantic Tool Contract Guard, cursor draining, pruned webhooks, Decimal FX, bounded handoffs)
      - 'contract_probe' (1-turn demonstration proving Sentry promotes silent HTTP-200 truncation into a red tool error span)
    """
    if mode not in {"buggy", "patched", "contract_probe"}:
        raise ValueError(f"Unsupported mode: {mode}")

    settings = load_settings()
    llm = OpenWeightLLMClient(dry_run=dry_run)
    conv_id = conversation_id or f"conv_{mode}_{uuid.uuid4().hex[:8]}"
    prompt_turns = list(turns or DEFAULT_TURNS)

    started_wall = time.perf_counter()
    turn_summaries: list[dict[str, Any]] = []
    total_input_tokens = 0
    total_output_tokens = 0
    total_cost_usd = 0.0
    llm_call_count = 0
    tool_call_count = 0
    handoff_count = 0
    contract_errors_caught = 0
    reconciled_journal: dict[str, Any] | None = None
    discrepancies_found = 0
    reconciled_usd_cents = 0

    if mode == "contract_probe":
        set_conversation_context(conv_id, turn_index=1)
        t0 = time.perf_counter()
        caught_error = ""
        with http_turn_span("POST /api/investigate [contract_probe]", batch_id, mode, 1):
            with invoke_agent_span(
                "LedgerInvestigator",
                settings.primary_model,
                "Audit settlement gateway tool contract before invoking LLM synthesis.",
                prompt_turns[0],
                mode,
            ) as ag_span:
                try:
                    tool_call_count += 1
                    await tool_fetch_gateway_settlements_v2(
                        client, "LedgerInvestigator", batch_id, strict_contract_probe=True
                    )
                except ToolSemanticContractError as exc:
                    contract_errors_caught += 1
                    caught_error = str(exc)
                    ag_span.set_attribute("reconrail.contract_guard_tripped", True)
                    ag_span.set_attribute("reconrail.contract_code", exc.contract_code)
        turn_summaries.append(
            {
                "turn": 1,
                "user_message": prompt_turns[0],
                "agent_reply": (
                    f"Semantic Tool Contract Guard halted bad data propagation: {caught_error}"
                ),
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "contract_errors_caught": 1,
            }
        )
    elif mode == "buggy":
        # v1 Buggy multi-turn harness: carries unpruned raw webhook JSON across turns and ping-pongs agents.
        bloated_history: list[dict[str, str]] = []
        raw_webhook_blob = ""
        fx_v1_payload: dict[str, Any] = {}

        # --- TURN 1 ---
        set_conversation_context(conv_id, turn_index=1)
        t1_start = time.perf_counter()
        t1_in = 0
        t1_out = 0
        with http_turn_span("POST /api/investigate [v1-turn-1]", batch_id, mode, 1):
            with invoke_agent_span(
                "TriageCoordinator",
                settings.primary_model,
                "Triage Nostro settlement shortfalls and delegate to LedgerInvestigator.",
                prompt_turns[0],
                mode,
            ):
                nostro = await tool_fetch_nostro_summary(client, "TriageCoordinator", batch_id)
                tool_call_count += 1
                res_triage = await llm.complete(
                    agent_name="TriageCoordinator",
                    model=settings.primary_model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a treasury triage agent. Summarize the Nostro shortfall concisely in 2 sentences.",
                        },
                        {
                            "role": "user",
                            "content": f"{prompt_turns[0]}\nNostro Summary: {json.dumps(nostro.payload)}",
                        },
                    ],
                    max_tokens=160,
                )
                llm_call_count += 1
                t1_in += res_triage.input_tokens
                t1_out += res_triage.output_tokens
                total_cost_usd += res_triage.cost_usd

            record_handoff_span(
                "TriageCoordinator",
                "LedgerInvestigator",
                "Check settlement gateway rows for $14,820.50 shortfall.",
            )
            handoff_count += 1

            with invoke_agent_span(
                "LedgerInvestigator",
                settings.primary_model,
                "Inspect gateway settlement rows and fallback webhook logs.",
                prompt_turns[0],
                mode,
            ):
                # Bug #1: silently drops rows 51-184 while HTTP 200 stays green!
                stl_v1 = await tool_fetch_gateway_settlements_v1(
                    client, "LedgerInvestigator", batch_id
                )
                tool_call_count += 1
                # Bug #2: because page 1 had 0 anomalies, dumps raw bloated webhooks into context!
                wh_v1 = await tool_fetch_webhooks_v1(client, "LedgerInvestigator", batch_id)
                tool_call_count += 1
                raw_webhook_blob = _compact_raw_webhook_for_v1_context(wh_v1.payload, max_events=2)

                bloated_history.append({"role": "user", "content": prompt_turns[0]})
                bloated_history.append(
                    {
                        "role": "user",
                        "content": (
                            f"Gateway settlements page 1: {json.dumps(stl_v1.payload)}\n"
                            f"Raw webhook archive dump: {raw_webhook_blob}"
                        ),
                    }
                )
                res_inv1 = await llm.complete(
                    agent_name="LedgerInvestigator",
                    model=settings.primary_model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are LedgerInvestigator. Report what the settlement page and raw webhooks show in 3 short sentences.",
                        },
                        *bloated_history,
                    ],
                    max_tokens=200,
                )
                llm_call_count += 1
                t1_in += res_inv1.input_tokens
                t1_out += res_inv1.output_tokens
                total_cost_usd += res_inv1.cost_usd
                bloated_history.append({"role": "assistant", "content": res_inv1.content})

        total_input_tokens += t1_in
        total_output_tokens += t1_out
        turn_summaries.append(
            {
                "turn": 1,
                "user_message": prompt_turns[0],
                "agent_reply": res_inv1.content,
                "input_tokens": t1_in,
                "output_tokens": t1_out,
                "total_tokens": t1_in + t1_out,
                "latency_ms": round((time.perf_counter() - t1_start) * 1000.0, 2),
                "contract_errors_caught": 0,
            }
        )

        # --- TURN 2 (FX 100x scale bug + ping-pong handoff loop!) ---
        set_conversation_context(conv_id, turn_index=2)
        t2_start = time.perf_counter()
        t2_in = 0
        t2_out = 0
        with http_turn_span("POST /api/investigate [v1-turn-2]", batch_id, mode, 2):
            record_handoff_span(
                "LedgerInvestigator",
                "FXAuditSpecialist",
                "Verify FX-WIN-02 rate variance for missing Nostro gap.",
            )
            handoff_count += 1

            with invoke_agent_span(
                "FXAuditSpecialist",
                settings.specialist_model,
                "Audit FX window drift using gateway rate quotes.",
                prompt_turns[1],
                mode,
            ):
                fx_res = await tool_compute_fx_variance_v1(
                    client, "FXAuditSpecialist", "FX-WIN-02", "10707008.00"
                )
                tool_call_count += 1
                fx_v1_payload = fx_res.payload
                bloated_history.append(
                    {
                        "role": "user",
                        "content": f"{prompt_turns[1]}\nFX tool output: {json.dumps(fx_v1_payload)}",
                    }
                )
                res_fx1 = await llm.complete(
                    agent_name="FXAuditSpecialist",
                    model=settings.specialist_model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are FXAuditSpecialist. State the computed FX variance and whether it explains the $14,820.50 gap in 2 sentences.",
                        },
                        *bloated_history,
                    ],
                    max_tokens=180,
                )
                llm_call_count += 1
                t2_in += res_fx1.input_tokens
                t2_out += res_fx1.output_tokens
                total_cost_usd += res_fx1.cost_usd
                bloated_history.append({"role": "assistant", "content": res_fx1.content})

            # Ping-pong loop: FX shows $49.21 instead of $4,920.50, so it bounces back to LedgerInvestigator!
            record_handoff_span(
                "FXAuditSpecialist",
                "LedgerInvestigator",
                "FX variance ($49.21) is 100x too small; re-check gateway settlements and webhooks.",
            )
            handoff_count += 1

            with invoke_agent_span(
                "LedgerInvestigator",
                settings.primary_model,
                "Re-query gateway settlements and webhook logs after FX mismatch.",
                "Re-scan batch for missing rows.",
                mode,
            ):
                # Redundant retry of the exact same truncated page 1 & bloated webhook dump!
                await tool_fetch_gateway_settlements_v1(client, "LedgerInvestigator", batch_id)
                tool_call_count += 1
                await tool_fetch_webhooks_v1(client, "LedgerInvestigator", batch_id)
                tool_call_count += 1
                res_inv2 = await llm.complete(
                    agent_name="LedgerInvestigator",
                    model=settings.primary_model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are LedgerInvestigator. Report retry findings in 2 concise sentences.",
                        },
                        *bloated_history,
                        {
                            "role": "user",
                            "content": "Retry complete: page 1 still returned 50 clean rows. Re-evaluate discrepancy.",
                        },
                    ],
                    max_tokens=180,
                )
                llm_call_count += 1
                t2_in += res_inv2.input_tokens
                t2_out += res_inv2.output_tokens
                total_cost_usd += res_inv2.cost_usd
                bloated_history.append({"role": "assistant", "content": res_inv2.content})

            # Ping-pong bounce #2 back to FXAuditSpecialist!
            record_handoff_span(
                "LedgerInvestigator",
                "FXAuditSpecialist",
                "Re-verify FX window after redundant gateway retry returned 0 anomalies.",
            )
            handoff_count += 1

            with invoke_agent_span(
                "FXAuditSpecialist",
                settings.specialist_model,
                "Second FX verification pass after ping-pong handoff.",
                "Confirm FX figure.",
                mode,
            ):
                await tool_compute_fx_variance_v1(
                    client, "FXAuditSpecialist", "FX-WIN-02", "10707008.00"
                )
                tool_call_count += 1
                res_fx2 = await llm.complete(
                    agent_name="FXAuditSpecialist",
                    model=settings.specialist_model,
                    messages=[
                        {
                            "role": "system",
                            "content": "Confirm your FX finding in 2 short sentences.",
                        },
                        *bloated_history,
                    ],
                    max_tokens=150,
                )
                llm_call_count += 1
                t2_in += res_fx2.input_tokens
                t2_out += res_fx2.output_tokens
                total_cost_usd += res_fx2.cost_usd
                bloated_history.append({"role": "assistant", "content": res_fx2.content})

        total_input_tokens += t2_in
        total_output_tokens += t2_out
        turn_summaries.append(
            {
                "turn": 2,
                "user_message": prompt_turns[1],
                "agent_reply": res_fx2.content,
                "input_tokens": t2_in,
                "output_tokens": t2_out,
                "total_tokens": t2_in + t2_out,
                "latency_ms": round((time.perf_counter() - t2_start) * 1000.0, 2),
                "contract_errors_caught": 0,
            }
        )

        # --- TURN 3 (Unbalanced journal attempt carrying full bloated history!) ---
        set_conversation_context(conv_id, turn_index=3)
        t3_start = time.perf_counter()
        t3_in = 0
        t3_out = 0
        with http_turn_span("POST /api/investigate [v1-turn-3]", batch_id, mode, 3):
            record_handoff_span(
                "FXAuditSpecialist",
                "JournalVerifier",
                "Attempt closing journal with incomplete settlement view.",
            )
            handoff_count += 1

            with invoke_agent_span(
                "JournalVerifier",
                settings.primary_model,
                "Draft adjustment journal entries from available reconciliation evidence.",
                prompt_turns[2],
                mode,
            ):
                # v1 has 0 gateway anomalies (rows 51-184 were silently dropped!) -> unbalanced journal!
                jrn_v1 = tool_build_balanced_journal(
                    "JournalVerifier", batch_id, EXPECTED_SHORTFALL_USD_CENTS, []
                )
                tool_call_count += 1
                reconciled_journal = jrn_v1.payload
                res_jrn1 = await llm.complete(
                    agent_name="JournalVerifier",
                    model=settings.primary_model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are JournalVerifier. Explain clearly why the ledger cannot balance to $14,820.50 in 3 sentences.",
                        },
                        *bloated_history,
                        {
                            "role": "user",
                            "content": f"{prompt_turns[2]}\nJournal check result: {json.dumps(jrn_v1.payload)}",
                        },
                    ],
                    max_tokens=200,
                )
                llm_call_count += 1
                t3_in += res_jrn1.input_tokens
                t3_out += res_jrn1.output_tokens
                total_cost_usd += res_jrn1.cost_usd

        total_input_tokens += t3_in
        total_output_tokens += t3_out
        turn_summaries.append(
            {
                "turn": 3,
                "user_message": prompt_turns[2],
                "agent_reply": res_jrn1.content,
                "input_tokens": t3_in,
                "output_tokens": t3_out,
                "total_tokens": t3_in + t3_out,
                "latency_ms": round((time.perf_counter() - t3_start) * 1000.0, 2),
                "contract_errors_caught": 0,
            }
        )
    else:
        # --- v2 PATCHED (Sentry-Hardened, Bounded Context, Semantic Tool Contract Guard) ---
        artifact_summary: dict[str, Any] = {}
        anomalies: list[dict[str, Any]] = []

        # --- TURN 1 ---
        set_conversation_context(conv_id, turn_index=1)
        t1_start = time.perf_counter()
        t1_in = 0
        t1_out = 0
        with http_turn_span("POST /api/investigate [v2-turn-1]", batch_id, mode, 1):
            with invoke_agent_span(
                "TriageCoordinator",
                settings.primary_model,
                "Reconcile Nostro shortfall using cursor-drained settlement anomalies.",
                prompt_turns[0],
                mode,
            ):
                nostro = await tool_fetch_nostro_summary(client, "TriageCoordinator", batch_id)
                tool_call_count += 1
                drained = await tool_fetch_gateway_settlements_v2(
                    client, "TriageCoordinator", batch_id
                )
                tool_call_count += 1
                anomalies = list(drained.payload["anomalies"])
                discrepancies_found = len(anomalies)
                reconciled_usd_cents = int(drained.payload["reconciled_shortfall_usd_cents"])
                artifact_summary = {
                    "artifact_ref": drained.payload["artifact_ref"],
                    "rows_scanned": drained.payload["rows_scanned"],
                    "pages_drained": drained.payload["pages_drained"],
                    "shortfall_usd": drained.payload["reconciled_shortfall_usd"],
                    "anomaly_ids": [a["payout_id"] for a in anomalies],
                }

                res_t1 = await llm.complete(
                    agent_name="TriageCoordinator",
                    model=settings.primary_model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are TriageCoordinator. Summarize the 3 exact root causes of the $14,820.50 Nostro shortfall cleanly in 3 bullet points.",
                        },
                        {
                            "role": "user",
                            "content": (
                                f"{prompt_turns[0]}\nNostro: {json.dumps(nostro.payload)}\n"
                                f"Drained Anomalies: {json.dumps(drained.payload)}"
                            ),
                        },
                    ],
                    max_tokens=220,
                )
                llm_call_count += 1
                t1_in += res_t1.input_tokens
                t1_out += res_t1.output_tokens
                total_cost_usd += res_t1.cost_usd

        total_input_tokens += t1_in
        total_output_tokens += t1_out
        turn_summaries.append(
            {
                "turn": 1,
                "user_message": prompt_turns[0],
                "agent_reply": res_t1.content,
                "input_tokens": t1_in,
                "output_tokens": t1_out,
                "total_tokens": t1_in + t1_out,
                "latency_ms": round((time.perf_counter() - t1_start) * 1000.0, 2),
                "contract_errors_caught": 0,
            }
        )

        # --- TURN 2 (Artifact Ref Passing + Pruned Webhooks + ISO-4217 Decimal FX Math) ---
        set_conversation_context(conv_id, turn_index=2)
        t2_start = time.perf_counter()
        t2_in = 0
        t2_out = 0
        with http_turn_span("POST /api/investigate [v2-turn-2]", batch_id, mode, 2):
            record_handoff_span(
                "TriageCoordinator",
                "FXAuditSpecialist",
                f"Pass {artifact_summary['artifact_ref']} for pruned webhook & ISO-4217 FX audit.",
            )
            handoff_count += 1

            with invoke_agent_span(
                "FXAuditSpecialist",
                settings.specialist_model,
                "Audit pruned anomalous webhooks and normalized Decimal FX rate locks.",
                prompt_turns[1],
                mode,
            ):
                wh_v2 = await tool_fetch_webhooks_v2(client, "FXAuditSpecialist", batch_id)
                tool_call_count += 1
                fx_row = next(a for a in anomalies if a["payout_id"] == "PO-9882")
                fx_v2 = await tool_compute_fx_variance_v2(
                    client, "FXAuditSpecialist", "FX-WIN-02", int(fx_row["local_amount_minor"])
                )
                tool_call_count += 1

                res_t2 = await llm.complete(
                    agent_name="FXAuditSpecialist",
                    model=settings.specialist_model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are FXAuditSpecialist. Confirm the normalized KES/USD FX variance, duplicate retry evidence, and chargeback reserve in 3 concise sentences.",
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Artifact Ref: {json.dumps(artifact_summary)}\n"
                                f"Pruned Webhooks: {json.dumps(wh_v2.payload)}\n"
                                f"Normalized FX Variance: {json.dumps(fx_v2.payload)}"
                            ),
                        },
                    ],
                    max_tokens=200,
                )
                llm_call_count += 1
                t2_in += res_t2.input_tokens
                t2_out += res_t2.output_tokens
                total_cost_usd += res_t2.cost_usd

        total_input_tokens += t2_in
        total_output_tokens += t2_out
        turn_summaries.append(
            {
                "turn": 2,
                "user_message": prompt_turns[1],
                "agent_reply": res_t2.content,
                "input_tokens": t2_in,
                "output_tokens": t2_out,
                "total_tokens": t2_in + t2_out,
                "latency_ms": round((time.perf_counter() - t2_start) * 1000.0, 2),
                "contract_errors_caught": 0,
            }
        )

        # --- TURN 3 (Deterministic Balanced Double-Entry Journal + Payout Hold) ---
        set_conversation_context(conv_id, turn_index=3)
        t3_start = time.perf_counter()
        t3_in = 0
        t3_out = 0
        with http_turn_span("POST /api/investigate [v2-turn-3]", batch_id, mode, 3):
            record_handoff_span(
                "FXAuditSpecialist",
                "JournalVerifier",
                "Generate balanced ledger adjustment entries and hold PO-9914.",
            )
            handoff_count += 1

            with invoke_agent_span(
                "JournalVerifier",
                settings.primary_model,
                "Validate zero residual variance and finalize ledger adjustment entries.",
                prompt_turns[2],
                mode,
            ):
                jrn_v2 = tool_build_balanced_journal(
                    "JournalVerifier", batch_id, EXPECTED_SHORTFALL_USD_CENTS, anomalies
                )
                tool_call_count += 1
                reconciled_journal = jrn_v2.payload

                res_t3 = await llm.complete(
                    agent_name="JournalVerifier",
                    model=settings.primary_model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are JournalVerifier. Provide a crisp executive sign-off confirming the balanced $14,820.50 journal entries and the PO-9914 payout hold.",
                        },
                        {
                            "role": "user",
                            "content": f"{prompt_turns[2]}\nBalanced Journal: {json.dumps(jrn_v2.payload)}",
                        },
                    ],
                    max_tokens=200,
                )
                llm_call_count += 1
                t3_in += res_t3.input_tokens
                t3_out += res_t3.output_tokens
                total_cost_usd += res_t3.cost_usd

        total_input_tokens += t3_in
        total_output_tokens += t3_out
        turn_summaries.append(
            {
                "turn": 3,
                "user_message": prompt_turns[2],
                "agent_reply": res_t3.content,
                "input_tokens": t3_in,
                "output_tokens": t3_out,
                "total_tokens": t3_in + t3_out,
                "latency_ms": round((time.perf_counter() - t3_start) * 1000.0, 2),
                "contract_errors_caught": 0,
            }
        )

    flush_telemetry(timeout=2.0)
    total_latency_ms = round((time.perf_counter() - started_wall) * 1000.0, 2)
    spans = RECORDER.spans_for_conversation(conv_id)
    events = RECORDER.events_for_conversation(conv_id)

    total_tokens = total_input_tokens + total_output_tokens
    return {
        "mode": mode,
        "batch_id": batch_id,
        "conversation_id": conv_id,
        "models_used": [settings.primary_model, settings.specialist_model],
        "metrics": {
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "total_tokens": total_tokens,
            "total_latency_ms": total_latency_ms,
            "cost_usd": round(total_cost_usd, 6),
            "cost_per_1000_runs_usd": round(total_cost_usd * 1000.0, 2),
            "llm_calls": llm_call_count,
            "tool_calls": tool_call_count,
            "handoffs": handoff_count,
            "contract_errors_caught": contract_errors_caught,
            "discrepancies_found": discrepancies_found,
            "discrepancies_total": 3,
            "reconciled_usd": cents_to_usd_str(reconciled_usd_cents),
            "reconciled_usd_cents": reconciled_usd_cents,
            "accuracy_pct": round((discrepancies_found / 3.0) * 100.0, 1),
            "span_count": len(spans),
        },
        "turns": turn_summaries,
        "journal": reconciled_journal,
        "spans": spans,
        "events": events,
    }
