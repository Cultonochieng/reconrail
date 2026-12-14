"""Internal Settlement Gateway and FX Rate HTTP endpoints for ReconRail."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query

from backend.config import LEDGER_DB_PATH
from backend.ledger_db import cents_to_usd_str
from backend.telemetry import sqlite_span

router = APIRouter(prefix="/internal/v1", tags=["internal-gateway"])


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    target = Path(db_path) if db_path is not None else LEDGER_DB_PATH
    conn = sqlite3.connect(str(target))
    conn.row_factory = sqlite3.Row
    return conn


@router.get("/nostro-summary")
def get_nostro_summary(
    batch_id: str = Query(..., min_length=3, max_length=64),
) -> dict[str, Any]:
    conn = _connect()
    try:
        with sqlite_span("SELECT batch_headers WHERE batch_id = ?"):
            row = conn.execute(
                """
                SELECT batch_id, settlement_date, nostro_account,
                       expected_usd_cents, settled_usd_cents, shortfall_usd_cents, total_rows
                FROM batch_headers WHERE batch_id = ?
                """,
                (batch_id,),
            ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Batch {batch_id} not found")
        return {
            "status": "ok",
            "batch_id": row["batch_id"],
            "settlement_date": row["settlement_date"],
            "nostro_account": row["nostro_account"],
            "expected_usd": cents_to_usd_str(row["expected_usd_cents"]),
            "expected_usd_cents": row["expected_usd_cents"],
            "settled_usd": cents_to_usd_str(row["settled_usd_cents"]),
            "settled_usd_cents": row["settled_usd_cents"],
            "shortfall_usd": cents_to_usd_str(row["shortfall_usd_cents"]),
            "shortfall_usd_cents": row["shortfall_usd_cents"],
            "batch_total_rows": row["total_rows"],
        }
    finally:
        conn.close()


@router.get("/settlements")
def list_settlements(
    batch_id: str = Query(..., min_length=3, max_length=64),
    cursor: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=50),
    anomalies_only: bool = Query(False),
) -> dict[str, Any]:
    """
    Simulated internal settlement gateway endpoint.
    Always caps page size at 50 rows and returns HTTP 200 OK with cursor metadata.
    """
    conn = _connect()
    try:
        with sqlite_span("SELECT COUNT(*) FROM settlements WHERE batch_id = ?"):
            total_rows = conn.execute(
                "SELECT COUNT(*) FROM settlements WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()[0]
        if total_rows == 0:
            raise HTTPException(status_code=404, detail=f"Batch {batch_id} not found")

        if anomalies_only:
            with sqlite_span("SELECT settlements WHERE batch_id = ? AND shortfall_usd_cents > 0"):
                rows = conn.execute(
                    """
                    SELECT row_num, payout_id, merchant_name, corridor, rail,
                           local_currency, local_amount_minor, fx_window_id,
                           expected_usd_cents, settled_usd_cents, shortfall_usd_cents,
                           attempt_count, gateway_status, anomaly_code, notes
                    FROM settlements
                    WHERE batch_id = ? AND shortfall_usd_cents > 0 AND row_num > ?
                    ORDER BY row_num ASC LIMIT ?
                    """,
                    (batch_id, cursor, limit),
                ).fetchall()
            filtered_total = conn.execute(
                "SELECT COUNT(*) FROM settlements WHERE batch_id = ? AND shortfall_usd_cents > 0",
                (batch_id,),
            ).fetchone()[0]
            last_row = rows[-1]["row_num"] if rows else cursor
            remaining = conn.execute(
                "SELECT COUNT(*) FROM settlements WHERE batch_id = ? AND shortfall_usd_cents > 0 AND row_num > ?",
                (batch_id, last_row),
            ).fetchone()[0]
        else:
            with sqlite_span("SELECT settlements WHERE batch_id = ? AND row_num > ? LIMIT ?"):
                rows = conn.execute(
                    """
                    SELECT row_num, payout_id, merchant_name, corridor, rail,
                           local_currency, local_amount_minor, fx_window_id,
                           expected_usd_cents, settled_usd_cents, shortfall_usd_cents,
                           attempt_count, gateway_status, anomaly_code, notes
                    FROM settlements
                    WHERE batch_id = ? AND row_num > ?
                    ORDER BY row_num ASC LIMIT ?
                    """,
                    (batch_id, cursor, limit),
                ).fetchall()
            filtered_total = total_rows
            last_row = rows[-1]["row_num"] if rows else cursor
            remaining = max(0, total_rows - last_row)

        items = [dict(r) for r in rows]
        has_more = remaining > 0
        return {
            "status": "ok",
            "batch_id": batch_id,
            "returned": len(items),
            "batch_total_rows": filtered_total,
            "has_more": has_more,
            "truncated": has_more,
            "next_cursor": last_row if has_more else None,
            "items": items,
        }
    finally:
        conn.close()


@router.get("/fx-rates")
def get_fx_rates(
    window_id: str | None = Query(None, max_length=32),
) -> dict[str, Any]:
    """
    Returns FX rate windows with integer minor-unit scaled rates (scale=100).
    For example, locked_rate_scaled=12800 with scale=100 represents 128.00 KES per USD.
    """
    conn = _connect()
    try:
        with sqlite_span("SELECT fx_rate_windows"):
            if window_id:
                rows = conn.execute(
                    "SELECT * FROM fx_rate_windows WHERE window_id = ?", (window_id,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM fx_rate_windows ORDER BY window_id ASC").fetchall()
        windows = [dict(r) for r in rows]
        return {
            "status": "ok",
            "unit_convention": "scaled_integer",
            "windows": windows,
        }
    finally:
        conn.close()


@router.get("/webhooks")
def list_webhooks(
    batch_id: str = Query(..., min_length=3, max_length=64),
    pruned: bool = Query(False),
    anomalies_only: bool = Query(False),
) -> dict[str, Any]:
    """
    Returns raw carrier webhook payloads (bloated base64 PDFs and signature headers)
    or projection-pruned reconciliation summaries with SHA-256 receipt digests.
    """
    conn = _connect()
    try:
        with sqlite_span("SELECT webhook_archive WHERE batch_id = ?"):
            rows = conn.execute(
                """
                SELECT event_id, payout_id, event_type, received_at_utc, http_status, raw_payload_json
                FROM webhook_archive
                WHERE batch_id = ?
                ORDER BY received_at_utc ASC
                """,
                (batch_id,),
            ).fetchall()

        events: list[dict[str, Any]] = []
        for row in rows:
            if anomalies_only and row["event_type"] == "settlement.confirmed":
                continue
            payload = json.loads(row["raw_payload_json"])
            if pruned:
                receipt_b64 = payload.get("raw_pdf_receipt_base64", "")
                receipt_sha256 = hashlib.sha256(receipt_b64.encode("ascii")).hexdigest()[:16]
                events.append(
                    {
                        "event_id": row["event_id"],
                        "payout_id": row["payout_id"],
                        "event_type": row["event_type"],
                        "received_at_utc": row["received_at_utc"],
                        "http_status": row["http_status"],
                        "body": payload.get("body", {}),
                        "receipt_sha256_prefix": receipt_sha256,
                        "headers_pruned": len(payload.get("headers", {})),
                    }
                )
            else:
                events.append(payload)

        return {
            "status": "ok",
            "batch_id": batch_id,
            "pruned": pruned,
            "count": len(events),
            "events": events,
        }
    finally:
        conn.close()
