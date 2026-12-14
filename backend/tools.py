"""Settlement reconciliation tools: v1 (HTTP-200 blind) vs v2 (Sentry-hardened contract guards)."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

import httpx
import sentry_sdk

from backend.ledger_db import cents_to_usd_str
from backend.telemetry import SPAN_ORIGIN, execute_tool_span, record_tool_result


class ToolSemanticContractError(RuntimeError):
    """Raised when an HTTP 200 tool response violates a required semantic contract."""

    def __init__(self, message: str, *, contract_code: str, metadata: dict[str, Any]) -> None:
        super().__init__(message)
        self.contract_code = contract_code
        self.metadata = metadata


@dataclass
class ToolInvocationResult:
    tool_name: str
    payload: dict[str, Any]
    raw_bytes: int
    est_tokens: int
    success: bool = True
    error_code: str | None = None


async def _gateway_get(
    client: httpx.AsyncClient,
    path: str,
    params: dict[str, Any],
) -> tuple[int, dict[str, Any]]:
    """Perform an internal gateway HTTP GET wrapped in an explicit http.client span."""
    query_preview = "&".join(f"{k}={v}" for k, v in params.items())
    with sentry_sdk.start_span(
        name=f"GET {path}?{query_preview}",
        attributes={
            "sentry.op": "http.client",
            "sentry.origin": SPAN_ORIGIN,
            "http.method": "GET",
            "http.url": f"{str(client.base_url).rstrip('/')}{path}",
        },
    ) as span:
        resp = await client.get(path, params=params)
        span.set_attribute("http.status_code", resp.status_code)
        resp.raise_for_status()
        return resp.status_code, resp.json()


async def tool_fetch_nostro_summary(
    client: httpx.AsyncClient,
    agent_name: str,
    batch_id: str,
) -> ToolInvocationResult:
    args = {"batch_id": batch_id}
    with execute_tool_span(
        "fetch_nostro_summary",
        "Fetch Nostro sweep expected vs settled totals for a settlement batch.",
        agent_name,
        args,
    ) as span:
        status_code, data = await _gateway_get(
            client, "/internal/v1/nostro-summary", {"batch_id": batch_id}
        )
        raw_bytes, est_tokens = record_tool_result(
            span,
            data,
            success=True,
            extra_attrs={"http.status_code": status_code, "reconrail.contract_checked": True},
        )
        return ToolInvocationResult(
            tool_name="fetch_nostro_summary",
            payload=data,
            raw_bytes=raw_bytes,
            est_tokens=est_tokens,
        )


async def tool_fetch_gateway_settlements_v1(
    client: httpx.AsyncClient,
    agent_name: str,
    batch_id: str,
) -> ToolInvocationResult:
    """
    Buggy v1 tool: fetches page 1 (HTTP 200, limit=50) and silently ignores has_more=true.
    All 3 discrepancies live on rows 114, 139, and 167, so the agent misses them completely.
    """
    args = {"batch_id": batch_id, "limit": 50}
    with execute_tool_span(
        "fetch_gateway_settlements",
        "Fetch settlement rows for a batch from the internal gateway.",
        agent_name,
        args,
    ) as span:
        status_code, data = await _gateway_get(
            client,
            "/internal/v1/settlements",
            {"batch_id": batch_id, "cursor": 0, "limit": 50},
        )
        items = data.get("items", [])
        anomalies = [row for row in items if row.get("shortfall_usd_cents", 0) > 0]
        # Naive tool returns only page 1 items and drops cursor state, while Sentry captures raw output.
        tool_output = {
            "http_status": status_code,
            "batch_id": batch_id,
            "returned": data.get("returned", len(items)),
            "batch_total_rows": data.get("batch_total_rows"),
            "has_more": data.get("has_more"),
            "next_cursor": data.get("next_cursor"),
            "anomalies_found_in_page": anomalies,
            "sample_rows": items[:8],
            "note": "Returned page 1 rows without checking has_more cursor.",
        }
        raw_bytes, est_tokens = record_tool_result(
            span,
            tool_output,
            success=True,  # Bug: HTTP 200 looks green even though 134 rows were silently dropped!
            extra_attrs={
                "http.status_code": status_code,
                "reconrail.has_more_ignored": bool(data.get("has_more")),
                "reconrail.rows_returned": len(items),
                "reconrail.batch_total_rows": int(data.get("batch_total_rows") or 0),
            },
        )
        return ToolInvocationResult(
            tool_name="fetch_gateway_settlements",
            payload=tool_output,
            raw_bytes=raw_bytes,
            est_tokens=est_tokens,
        )


async def tool_fetch_gateway_settlements_v2(
    client: httpx.AsyncClient,
    agent_name: str,
    batch_id: str,
    *,
    strict_contract_probe: bool = False,
) -> ToolInvocationResult:
    """
    Hardened v2 tool: Semantic Tool Contract Guard checks has_more on HTTP 200 responses.
    In strict_contract_probe mode, raises ToolSemanticContractError to demonstrate Sentry error promotion.
    In standard v2 mode, deterministically drains all cursor pages and projects only anomalous rows.
    """
    args = {
        "batch_id": batch_id,
        "auto_drain_cursors": not strict_contract_probe,
        "contract_guard": "enabled",
    }
    with execute_tool_span(
        "fetch_gateway_settlements",
        "Fetch and cursor-drain all settlement rows with HTTP-200 semantic contract validation.",
        agent_name,
        args,
    ) as span:
        cursor = 0
        pages_drained = 0
        rows_scanned = 0
        expected_total = 0
        anomalies: list[dict[str, Any]] = []

        while True:
            status_code, data = await _gateway_get(
                client,
                "/internal/v1/settlements",
                {"batch_id": batch_id, "cursor": cursor, "limit": 50},
            )
            pages_drained += 1
            expected_total = int(data.get("batch_total_rows") or 0)
            items = data.get("items", [])
            rows_scanned += len(items)

            if strict_contract_probe and data.get("has_more"):
                err = ToolSemanticContractError(
                    f"Silent HTTP {status_code} pagination drop on {batch_id}: "
                    f"returned {len(items)} of {expected_total} rows with has_more=true.",
                    contract_code="SILENT_HTTP200_PAGINATION_DROP",
                    metadata={
                        "http_status": status_code,
                        "returned": len(items),
                        "batch_total_rows": expected_total,
                        "next_cursor": data.get("next_cursor"),
                    },
                )
                sentry_sdk.capture_exception(err)
                record_tool_result(
                    span,
                    {
                        "error": str(err),
                        "contract_code": err.contract_code,
                        **err.metadata,
                    },
                    success=False,
                    error_type="ToolSemanticContractError",
                    error_message=str(err),
                    extra_attrs={
                        "http.status_code": status_code,
                        "reconrail.contract_violation": err.contract_code,
                    },
                )
                raise err

            for row in items:
                if int(row.get("shortfall_usd_cents", 0)) > 0:
                    anomalies.append(
                        {
                            "row_num": row["row_num"],
                            "payout_id": row["payout_id"],
                            "merchant_name": row["merchant_name"],
                            "rail": row["rail"],
                            "local_currency": row["local_currency"],
                            "local_amount_minor": row["local_amount_minor"],
                            "fx_window_id": row["fx_window_id"],
                            "expected_usd": cents_to_usd_str(row["expected_usd_cents"]),
                            "settled_usd": cents_to_usd_str(row["settled_usd_cents"]),
                            "shortfall_usd": cents_to_usd_str(row["shortfall_usd_cents"]),
                            "shortfall_usd_cents": row["shortfall_usd_cents"],
                            "attempt_count": row["attempt_count"],
                            "anomaly_code": row["anomaly_code"],
                            "notes": row["notes"],
                        }
                    )

            if not data.get("has_more"):
                break
            next_cursor = data.get("next_cursor")
            if next_cursor is None or next_cursor <= cursor:
                err = ToolSemanticContractError(
                    f"Stalled pagination cursor on {batch_id} at row {cursor}",
                    contract_code="STALLED_PAGINATION_CURSOR",
                    metadata={"cursor": cursor, "next_cursor": next_cursor},
                )
                sentry_sdk.capture_exception(err)
                record_tool_result(
                    span,
                    {"error": str(err)},
                    success=False,
                    error_type="ToolSemanticContractError",
                    error_message=str(err),
                )
                raise err
            cursor = int(next_cursor)

        if rows_scanned != expected_total:
            err = ToolSemanticContractError(
                f"Row count mismatch after drain: scanned {rows_scanned}, expected {expected_total}",
                contract_code="INCOMPLETE_BATCH_SCAN",
                metadata={"rows_scanned": rows_scanned, "expected_total": expected_total},
            )
            sentry_sdk.capture_exception(err)
            record_tool_result(
                span,
                {"error": str(err)},
                success=False,
                error_type="ToolSemanticContractError",
                error_message=str(err),
            )
            raise err

        total_shortfall_cents = sum(a["shortfall_usd_cents"] for a in anomalies)
        compact_result = {
            "status": "ok",
            "batch_id": batch_id,
            "artifact_ref": f"ref://batch/{batch_id}/anomalies",
            "pages_drained": pages_drained,
            "rows_scanned": rows_scanned,
            "batch_total_rows": expected_total,
            "anomaly_count": len(anomalies),
            "reconciled_shortfall_usd": cents_to_usd_str(total_shortfall_cents),
            "reconciled_shortfall_usd_cents": total_shortfall_cents,
            "anomalies": anomalies,
        }
        raw_bytes, est_tokens = record_tool_result(
            span,
            compact_result,
            success=True,
            extra_attrs={
                "reconrail.pages_drained": pages_drained,
                "reconrail.rows_scanned": rows_scanned,
                "reconrail.anomalies_found": len(anomalies),
                "reconrail.contract_checked": True,
            },
        )
        return ToolInvocationResult(
            tool_name="fetch_gateway_settlements",
            payload=compact_result,
            raw_bytes=raw_bytes,
            est_tokens=est_tokens,
        )


async def tool_fetch_webhooks_v1(
    client: httpx.AsyncClient,
    agent_name: str,
    batch_id: str,
) -> ToolInvocationResult:
    """Buggy v1 tool: dumps unpruned webhook archive including base64 PDF receipts and headers."""
    args = {"batch_id": batch_id, "pruned": False}
    with execute_tool_span(
        "fetch_raw_webhook_events",
        "Fetch raw gateway webhook events from the settlement archive.",
        agent_name,
        args,
    ) as span:
        status_code, data = await _gateway_get(
            client,
            "/internal/v1/webhooks",
            {"batch_id": batch_id, "pruned": "false", "anomalies_only": "false"},
        )
        raw_bytes, est_tokens = record_tool_result(
            span,
            data,
            success=True,
            extra_attrs={
                "http.status_code": status_code,
                "reconrail.webhook_events_count": data.get("count", 0),
                "reconrail.payload_pruned": False,
            },
        )
        return ToolInvocationResult(
            tool_name="fetch_raw_webhook_events",
            payload=data,
            raw_bytes=raw_bytes,
            est_tokens=est_tokens,
        )


async def tool_fetch_webhooks_v2(
    client: httpx.AsyncClient,
    agent_name: str,
    batch_id: str,
) -> ToolInvocationResult:
    """Hardened v2 tool: projects only anomalous webhook fields and replaces base64 blobs with SHA-256."""
    args = {"batch_id": batch_id, "pruned": True, "anomalies_only": True}
    with execute_tool_span(
        "fetch_pruned_webhook_events",
        "Fetch projection-pruned anomalous webhook events with SHA-256 receipt digests.",
        agent_name,
        args,
    ) as span:
        status_code, data = await _gateway_get(
            client,
            "/internal/v1/webhooks",
            {"batch_id": batch_id, "pruned": "true", "anomalies_only": "true"},
        )
        raw_bytes, est_tokens = record_tool_result(
            span,
            data,
            success=True,
            extra_attrs={
                "http.status_code": status_code,
                "reconrail.webhook_events_count": data.get("count", 0),
                "reconrail.payload_pruned": True,
            },
        )
        return ToolInvocationResult(
            tool_name="fetch_pruned_webhook_events",
            payload=data,
            raw_bytes=raw_bytes,
            est_tokens=est_tokens,
        )


async def tool_compute_fx_variance_v1(
    client: httpx.AsyncClient,
    agent_name: str,
    window_id: str,
    local_amount_major: str,
) -> ToolInvocationResult:
    """
    Buggy v1 tool: divides major KES amount by unscaled integer rate (12800 instead of 128.00),
    producing a silent 100x currency variance ($49.21 instead of $4,920.50).
    """
    args = {"window_id": window_id, "local_amount_major": local_amount_major}
    with execute_tool_span(
        "compute_fx_variance",
        "Compute USD variance between locked and settled FX rates for a batch slice.",
        agent_name,
        args,
    ) as span:
        status_code, data = await _gateway_get(
            client, "/internal/v1/fx-rates", {"window_id": window_id}
        )
        win = data["windows"][0]
        amt = Decimal(local_amount_major)
        # Bug: ignores win["scale"] == 100 and divides by raw scaled integer 12800 / 13600!
        locked_raw = Decimal(win["locked_rate_scaled"])
        settled_raw = Decimal(win["settled_rate_scaled"])
        locked_usd = (amt / locked_raw).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        settled_usd = (amt / settled_raw).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        variance_usd = (locked_usd - settled_usd).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        result = {
            "window_id": window_id,
            "pair": win["pair"],
            "locked_rate_raw": win["locked_rate_scaled"],
            "settled_rate_raw": win["settled_rate_scaled"],
            "scale_field_present": win["scale"],
            "scale_applied": False,
            "computed_locked_usd": str(locked_usd),
            "computed_settled_usd": str(settled_usd),
            "computed_variance_usd": str(variance_usd),
            "expired": bool(win["expired"]),
        }
        raw_bytes, est_tokens = record_tool_result(
            span,
            result,
            success=True,  # Bug: looks healthy while off by 100x!
            extra_attrs={
                "http.status_code": status_code,
                "reconrail.fx_scale_ignored": True,
                "reconrail.fx_scale_factor": win["scale"],
            },
        )
        return ToolInvocationResult(
            tool_name="compute_fx_variance",
            payload=result,
            raw_bytes=raw_bytes,
            est_tokens=est_tokens,
        )


async def tool_compute_fx_variance_v2(
    client: httpx.AsyncClient,
    agent_name: str,
    window_id: str,
    local_amount_minor: int,
) -> ToolInvocationResult:
    """
    Hardened v2 tool: validates integer scale > 0 and computes exact ISO-4217 minor-unit
    Decimal variance ($83,648.50 - $78,728.00 = $4,920.50 exact).
    """
    args = {"window_id": window_id, "local_amount_minor": local_amount_minor}
    with execute_tool_span(
        "compute_fx_variance",
        "Compute ISO-4217 minor-unit normalized USD variance for an FX settlement window.",
        agent_name,
        args,
    ) as span:
        status_code, data = await _gateway_get(
            client, "/internal/v1/fx-rates", {"window_id": window_id}
        )
        win = data["windows"][0]
        scale = int(win.get("scale") or 0)
        if scale <= 0:
            err = ToolSemanticContractError(
                f"Invalid FX scale factor ({scale}) for window {window_id}",
                contract_code="INVALID_FX_SCALE",
                metadata={"window_id": window_id, "scale": scale},
            )
            sentry_sdk.capture_exception(err)
            record_tool_result(
                span,
                {"error": str(err)},
                success=False,
                error_type="ToolSemanticContractError",
                error_message=str(err),
            )
            raise err

        major_kes = Decimal(local_amount_minor) / Decimal(100)
        locked_rate = Decimal(win["locked_rate_scaled"]) / Decimal(scale)
        settled_rate = Decimal(win["settled_rate_scaled"]) / Decimal(scale)
        locked_usd = (major_kes / locked_rate).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        settled_usd = (major_kes / settled_rate).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        variance_usd = (locked_usd - settled_usd).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

        result = {
            "window_id": window_id,
            "pair": win["pair"],
            "local_amount_major": f"{major_kes:,.2f}",
            "locked_rate": f"{locked_rate:.2f}",
            "settled_rate": f"{settled_rate:.2f}",
            "scale_applied": True,
            "locked_usd": f"{locked_usd:,.2f}",
            "settled_usd": f"{settled_usd:,.2f}",
            "variance_usd": f"{variance_usd:,.2f}",
            "variance_usd_cents": int((variance_usd * 100).to_integral_value()),
            "expired": bool(win["expired"]),
            "lock_expires_utc": win["lock_expires_utc"],
            "settled_at_utc": win["settled_at_utc"],
        }
        raw_bytes, est_tokens = record_tool_result(
            span,
            result,
            success=True,
            extra_attrs={
                "http.status_code": status_code,
                "reconrail.fx_scale_applied": scale,
                "reconrail.variance_usd_cents": result["variance_usd_cents"],
            },
        )
        return ToolInvocationResult(
            tool_name="compute_fx_variance",
            payload=result,
            raw_bytes=raw_bytes,
            est_tokens=est_tokens,
        )


def tool_build_balanced_journal(
    agent_name: str,
    batch_id: str,
    expected_shortfall_cents: int,
    anomalies: list[dict[str, Any]],
) -> ToolInvocationResult:
    """Deterministically build balanced debit/credit journal adjustment entries and payout holds."""
    args = {
        "batch_id": batch_id,
        "expected_shortfall_cents": expected_shortfall_cents,
        "anomaly_ids": [a["payout_id"] for a in anomalies],
    }
    with execute_tool_span(
        "build_balanced_journal_entries",
        "Verify cent-exact balance against Nostro shortfall and emit double-entry journal lines.",
        agent_name,
        args,
    ) as span:
        entries: list[dict[str, Any]] = []
        holds: list[dict[str, Any]] = []
        total_cents = 0

        for item in anomalies:
            cents = int(item["shortfall_usd_cents"])
            total_cents += cents
            code = item["anomaly_code"]
            if code == "DUPLICATE_RETRY_PAYOUT":
                debit_acct = "1140-Receivable-Merchant-Recovery"
                credit_acct = "1010-Nostro-USD-NBO-0041"
                action = "PLACE_PAYOUT_HOLD_AND_CLAWBACK"
                holds.append(
                    {
                        "payout_id": item["payout_id"],
                        "merchant": item["merchant_name"],
                        "hold_usd": cents_to_usd_str(cents),
                        "reason": "Duplicate M-Pesa B2C retry payout MPB2C-88412-R2",
                    }
                )
            elif code == "EXPIRED_FX_LOCK_DRIFT":
                debit_acct = "5310-FX-Settlement-Slippage-Expense"
                credit_acct = "1010-Nostro-USD-NBO-0041"
                action = "BOOK_FX_RATE_LOCK_VARIANCE"
            else:
                debit_acct = "1185-Acquirer-Chargeback-Reserve-Asset"
                credit_acct = "1010-Nostro-USD-NBO-0041"
                action = "POST_T1_CHARGEBACK_RESERVE"

            entries.append(
                {
                    "journal_id": f"JRN-{item['payout_id']}",
                    "payout_id": item["payout_id"],
                    "merchant": item["merchant_name"],
                    "anomaly_code": code,
                    "debit_account": debit_acct,
                    "credit_account": credit_acct,
                    "amount_usd": cents_to_usd_str(cents),
                    "amount_usd_cents": cents,
                    "action": action,
                }
            )

        balanced = total_cents == expected_shortfall_cents
        result = {
            "batch_id": batch_id,
            "balanced": balanced,
            "expected_shortfall_usd": cents_to_usd_str(expected_shortfall_cents),
            "reconciled_total_usd": cents_to_usd_str(total_cents),
            "residual_variance_usd": cents_to_usd_str(expected_shortfall_cents - total_cents),
            "entries": entries,
            "payout_holds": holds,
        }
        raw_bytes, est_tokens = record_tool_result(
            span,
            result,
            success=balanced,
            error_type=None if balanced else "UnbalancedJournalError",
            error_message=None if balanced else "Journal sum does not match Nostro shortfall.",
            extra_attrs={
                "reconrail.journal_balanced": balanced,
                "reconrail.reconciled_cents": total_cents,
            },
        )
        return ToolInvocationResult(
            tool_name="build_balanced_journal_entries",
            payload=result,
            raw_bytes=raw_bytes,
            est_tokens=est_tokens,
            success=balanced,
        )
