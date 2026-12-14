"""Deterministic SQLite settlement ledger and webhook archive for Batch STL-2026-1214-KE."""

from __future__ import annotations

import base64
import hashlib
import json
import sqlite3
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from backend.config import LEDGER_DB_PATH

BATCH_ID = "STL-2026-1214-KE"
EXPECTED_BATCH_TOTAL_USD_CENTS = 24_891_000  # $248,910.00
ACTUAL_NOSTRO_SWEPT_USD_CENTS = 23_408_950   # $234,089.50
EXPECTED_SHORTFALL_USD_CENTS = 1_482_050     # $14,820.50

CORRIDORS = [
    ("Nairobi", "MPESA_B2C", "KES"),
    ("Mombasa", "MPESA_B2C", "KES"),
    ("Kampala", "PESAPAL_CARD", "USD"),
    ("Lagos", "PESAPAL_CARD", "USD"),
    ("Kisumu", "MPESA_B2C", "KES"),
]

MERCHANTS = [
    "Kilimani Fresh Grocers Ltd",
    "Savannah Solar Microgrid Co",
    "Eldoret Grain Exchange",
    "Nakuru Medical Supplies",
    "Thika Packaging Systems",
    "Lamu Coastal Freighters",
    "Kigali Express Couriers",
    "Kampala Textile Mills",
    "Dar Harbour Clearing Ltd",
    "Nairobi Fiber Networks",
]


@dataclass(frozen=True)
class LedgerSummary:
    batch_id: str
    total_rows: int
    expected_usd_cents: int
    settled_usd_cents: int
    shortfall_usd_cents: int


def _make_bloated_receipt_b64(seed_label: str, repeat_blocks: int = 32) -> str:
    """Create a deterministic PDF-like base64 receipt blob to mirror raw gateway webhooks."""
    raw = (
        f"%PDF-1.7\n%ReconRail-Receipt {seed_label}\n"
        + (f"1 0 obj << /Producer (SafariPay Gateway) /Ref ({seed_label}) >> endobj\n" * repeat_blocks)
    ).encode("utf-8")
    return base64.b64encode(raw).decode("ascii")


def _make_signature_headers(event_id: str) -> dict[str, str]:
    digest = hashlib.sha256(event_id.encode("utf-8")).hexdigest()
    headers = {
        "x-gateway-signature-v2": f"t=1765684800,v1={digest}",
        "x-gateway-idempotency-key": f"idem_{event_id}_{digest[:12]}",
        "x-carrier-traceparent": f"00-{digest[:32]}-{digest[32:48]}-01",
        "x-forwarded-chain": "10.24.0.14, 172.18.4.9, 196.201.214.88",
        "x-tls-cipher-suite": "TLS_AES_256_GCM_SHA384",
        "x-edge-pop": "NBO-02",
        "x-webhook-retry-schedule": "0s,30s,120s,600s",
    }
    for idx in range(1, 16):
        headers[f"x-routing-audit-hop-{idx:02d}"] = f"hop-{idx:02d}-{digest[idx:idx+18]}"
    return headers


def init_and_seed_ledger(db_path: Path | None = None, force_reset: bool = False) -> LedgerSummary:
    """Create and seed the 184-row settlement ledger with cent-exact Nostro math."""
    target = Path(db_path) if db_path is not None else LEDGER_DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(target))
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.cursor()
        if force_reset:
            cur.executescript(
                """
                DROP TABLE IF EXISTS settlements;
                DROP TABLE IF EXISTS fx_rate_windows;
                DROP TABLE IF EXISTS webhook_archive;
                DROP TABLE IF EXISTS batch_headers;
                """
            )

        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS batch_headers (
                batch_id TEXT PRIMARY KEY,
                settlement_date TEXT NOT NULL,
                nostro_account TEXT NOT NULL,
                expected_usd_cents INTEGER NOT NULL,
                settled_usd_cents INTEGER NOT NULL,
                shortfall_usd_cents INTEGER NOT NULL,
                total_rows INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS settlements (
                row_num INTEGER PRIMARY KEY,
                batch_id TEXT NOT NULL,
                payout_id TEXT NOT NULL UNIQUE,
                merchant_name TEXT NOT NULL,
                corridor TEXT NOT NULL,
                rail TEXT NOT NULL,
                local_currency TEXT NOT NULL,
                local_amount_minor INTEGER NOT NULL,
                fx_window_id TEXT NOT NULL,
                expected_usd_cents INTEGER NOT NULL,
                settled_usd_cents INTEGER NOT NULL,
                shortfall_usd_cents INTEGER NOT NULL,
                attempt_count INTEGER NOT NULL,
                gateway_status TEXT NOT NULL,
                anomaly_code TEXT NOT NULL,
                notes TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS fx_rate_windows (
                window_id TEXT PRIMARY KEY,
                pair TEXT NOT NULL,
                locked_rate_scaled INTEGER NOT NULL,
                settled_rate_scaled INTEGER NOT NULL,
                scale INTEGER NOT NULL,
                lock_expires_utc TEXT NOT NULL,
                settled_at_utc TEXT NOT NULL,
                expired INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS webhook_archive (
                event_id TEXT PRIMARY KEY,
                batch_id TEXT NOT NULL,
                payout_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                received_at_utc TEXT NOT NULL,
                http_status INTEGER NOT NULL,
                raw_payload_json TEXT NOT NULL
            );
            """
        )

        existing = cur.execute(
            "SELECT COUNT(*) FROM settlements WHERE batch_id = ?", (BATCH_ID,)
        ).fetchone()[0]
        if existing == 184 and not force_reset:
            row = cur.execute(
                "SELECT batch_id, total_rows, expected_usd_cents, settled_usd_cents, shortfall_usd_cents "
                "FROM batch_headers WHERE batch_id = ?",
                (BATCH_ID,),
            ).fetchone()
            return LedgerSummary(
                batch_id=row["batch_id"],
                total_rows=row["total_rows"],
                expected_usd_cents=row["expected_usd_cents"],
                settled_usd_cents=row["settled_usd_cents"],
                shortfall_usd_cents=row["shortfall_usd_cents"],
            )

        cur.execute("DELETE FROM settlements")
        cur.execute("DELETE FROM fx_rate_windows")
        cur.execute("DELETE FROM webhook_archive")
        cur.execute("DELETE FROM batch_headers")

        # FX windows: rates are scaled by 100 (e.g., 12800 with scale=100 means 128.00 KES per USD).
        fx_windows = [
            ("FX-WIN-01", "KES/USD", 12800, 12800, 100, "2026-12-14T10:00:00Z", "2026-12-14T08:45:00Z", 0),
            ("FX-WIN-02", "KES/USD", 12800, 13600, 100, "2026-12-14T10:00:00Z", "2026-12-14T14:12:00Z", 1),
            ("FX-WIN-USD", "USD/USD", 100, 100, 100, "2026-12-14T23:59:59Z", "2026-12-14T09:10:00Z", 0),
        ]
        cur.executemany(
            """
            INSERT INTO fx_rate_windows (
                window_id, pair, locked_rate_scaled, settled_rate_scaled,
                scale, lock_expires_utc, settled_at_utc, expired
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            fx_windows,
        )

        # Anomaly rows placed strictly past row 50 (rows 114, 139, 167) so a 50-row page cap hides all 3.
        # Exact sum of the 3 anomaly expected USD amounts:
        #   Row 114 (PO-9914): expected $8,400.00 (840,000c), settled $0.00 (0c), shortfall $8,400.00
        #   Row 139 (PO-9882): KES 10,707,008.00 -> locked @128.00 = $83,648.50 (8,364,850c),
        #                      settled @136.00 = $78,728.00 (7,872,800c), shortfall $4,920.50 (492,050c)
        #   Row 167 (CB-4410): expected $4,200.00 (420,000c), settled $2,700.00 (270,000c), shortfall $1,500.00
        # Combined anomaly expected = $96,248.50 (9,624,850c).
        # Remaining 181 clean rows must sum to 24,891,000 - 9,624,850 = 15,266,150 cents ($152,661.50).
        anomaly_expected_sum = 840_000 + 8_364_850 + 420_000
        clean_target_cents = EXPECTED_BATCH_TOTAL_USD_CENTS - anomaly_expected_sum  # 15,266,150 cents
        base_clean_cents = 84_000  # $840.00 per clean row base (181 * 84,000 = 15,204,000)
        remainder_cents = clean_target_cents - (181 * base_clean_cents)  # 62,150 cents

        rows_to_insert: list[tuple[Any, ...]] = []
        clean_seen = 0
        for row_num in range(1, 185):
            if row_num == 114:
                rows_to_insert.append(
                    (
                        114,
                        BATCH_ID,
                        "PO-9914",
                        "Mombasa Port Logistics Ltd",
                        "Mombasa",
                        "MPESA_B2C",
                        "KES",
                        107_520_000,  # KES 1,075,200.00 @ 128.00 = $8,400.00
                        "FX-WIN-01",
                        840_000,
                        0,
                        840_000,
                        2,
                        "SETTLED_DUPLICATE_RETRY",
                        "DUPLICATE_RETRY_PAYOUT",
                        "Callback timed out after 30s; second M-Pesa B2C payout MPB2C-88412-R2 drained Nostro twice.",
                    )
                )
            elif row_num == 139:
                rows_to_insert.append(
                    (
                        139,
                        BATCH_ID,
                        "PO-9882",
                        "Nairobi ColdChain Exports Ltd",
                        "Nairobi",
                        "MPESA_B2C",
                        "KES",
                        1_070_700_800,  # KES 10,707,008.00 minor cents
                        "FX-WIN-02",
                        8_364_850,      # $83,648.50 @ locked 128.00 KES/USD
                        7_872_800,      # $78,728.00 @ expired 136.00 KES/USD
                        492_050,        # $4,920.50 exact FX lock expiry drift
                        1,
                        "SETTLED_POST_LOCK_EXPIRY",
                        "EXPIRED_FX_LOCK_DRIFT",
                        "Batch slice cleared 4h12m past FX-WIN-02 expiry; settled at 136.00 instead of locked 128.00 KES/USD.",
                    )
                )
            elif row_num == 167:
                rows_to_insert.append(
                    (
                        167,
                        BATCH_ID,
                        "CB-4410",
                        "Rift Valley Agri-Inputs Ltd",
                        "Nairobi",
                        "PESAPAL_CARD",
                        "USD",
                        420_000,
                        "FX-WIN-USD",
                        420_000,
                        270_000,
                        150_000,
                        1,
                        "SETTLED_NET_OF_RESERVE",
                        "UNPOSTED_CHARGEBACK_HOLD",
                        "Acquirer deducted $1,500.00 T+1 card chargeback reserve CB-4410 without posting local ledger entry.",
                    )
                )
            else:
                clean_seen += 1
                corridor, rail, currency = CORRIDORS[row_num % len(CORRIDORS)]
                merchant = MERCHANTS[row_num % len(MERCHANTS)]
                # Distribute remainder deterministically across first 62 clean rows (+$10.00 each) + row 63 (+$1.50)
                extra = 0
                if clean_seen <= 62:
                    extra = 1_000
                elif clean_seen == 63:
                    extra = 150
                usd_cents = base_clean_cents + extra
                if currency == "KES":
                    local_minor = usd_cents * 128
                    fx_win = "FX-WIN-01"
                else:
                    local_minor = usd_cents
                    fx_win = "FX-WIN-USD"
                rows_to_insert.append(
                    (
                        row_num,
                        BATCH_ID,
                        f"PO-{9000 + row_num}",
                        merchant,
                        corridor,
                        rail,
                        currency,
                        local_minor,
                        fx_win,
                        usd_cents,
                        usd_cents,
                        0,
                        1,
                        "SETTLED",
                        "NONE",
                        "Clean matched settlement.",
                    )
                )

        cur.executemany(
            """
            INSERT INTO settlements (
                row_num, batch_id, payout_id, merchant_name, corridor, rail,
                local_currency, local_amount_minor, fx_window_id,
                expected_usd_cents, settled_usd_cents, shortfall_usd_cents,
                attempt_count, gateway_status, anomaly_code, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows_to_insert,
        )

        # Verify totals mathematically before writing batch_headers.
        totals = cur.execute(
            """
            SELECT COUNT(*), SUM(expected_usd_cents), SUM(settled_usd_cents), SUM(shortfall_usd_cents)
            FROM settlements WHERE batch_id = ?
            """,
            (BATCH_ID,),
        ).fetchone()
        assert totals[0] == 184, f"Expected 184 rows, got {totals[0]}"
        assert totals[1] == EXPECTED_BATCH_TOTAL_USD_CENTS, f"Expected sum mismatch: {totals[1]}"
        assert totals[2] == ACTUAL_NOSTRO_SWEPT_USD_CENTS, f"Settled sum mismatch: {totals[2]}"
        assert totals[3] == EXPECTED_SHORTFALL_USD_CENTS, f"Shortfall sum mismatch: {totals[3]}"

        cur.execute(
            """
            INSERT INTO batch_headers (
                batch_id, settlement_date, nostro_account,
                expected_usd_cents, settled_usd_cents, shortfall_usd_cents, total_rows
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                BATCH_ID,
                "2026-12-14",
                "NOSTRO-USD-NBO-0041",
                EXPECTED_BATCH_TOTAL_USD_CENTS,
                ACTUAL_NOSTRO_SWEPT_USD_CENTS,
                EXPECTED_SHORTFALL_USD_CENTS,
                184,
            ),
        )

        # Seed webhook archive with realistic bloated payloads (headers + base64 PDF receipts).
        webhook_specs = [
            (
                "WH-2026-9914-A",
                "PO-9914",
                "mpesa.b2c.timeout_retry_dispatched",
                "2026-12-14T11:04:19Z",
                {
                    "payout_id": "PO-9914",
                    "duplicate_payout_ref": "MPB2C-88412-R2",
                    "attempt_count": 2,
                    "amount_usd": "8400.00",
                    "reason": "callback_timeout_race",
                    "merchant": "Mombasa Port Logistics Ltd",
                },
            ),
            (
                "WH-2026-9882-B",
                "PO-9882",
                "fx.settlement.post_expiry_cleared",
                "2026-12-14T14:12:03Z",
                {
                    "payout_id": "PO-9882",
                    "fx_window_id": "FX-WIN-02",
                    "local_currency": "KES",
                    "local_amount_major": "10707008.00",
                    "locked_rate_scaled": 12800,
                    "settled_rate_scaled": 13600,
                    "scale": 100,
                    "usd_variance": "-4920.50",
                },
            ),
            (
                "WH-2026-4410-C",
                "CB-4410",
                "card.chargeback.reserve_deducted",
                "2026-12-14T15:30:44Z",
                {
                    "payout_id": "CB-4410",
                    "reserve_ref": "CB-4410",
                    "deducted_usd": "1500.00",
                    "posted_to_local_ledger": False,
                    "merchant": "Rift Valley Agri-Inputs Ltd",
                },
            ),
        ]
        # Add 7 clean noisy carrier webhook events so naive full-archive dumps bloat context.
        for idx in range(1, 8):
            webhook_specs.append(
                (
                    f"WH-2026-900{idx}-OK",
                    f"PO-900{idx}",
                    "settlement.confirmed",
                    f"2026-12-14T08:{10 + idx:02d}:00Z",
                    {
                        "payout_id": f"PO-900{idx}",
                        "status": "SETTLED",
                        "carrier_ack": f"ACK-{idx:04d}",
                        "variance_usd": "0.00",
                    },
                )
            )

        for event_id, payout_id, event_type, ts, body in webhook_specs:
            envelope = {
                "event_id": event_id,
                "batch_id": BATCH_ID,
                "payout_id": payout_id,
                "event_type": event_type,
                "received_at_utc": ts,
                "headers": _make_signature_headers(event_id),
                "body": body,
                "carrier_diagnostics": {
                    "gateway_node": "nbo-settlement-gw-03.internal",
                    "tls_session_id": hashlib.sha1(event_id.encode()).hexdigest(),
                    "audit_trail": [
                        f"stage_{n}: verified_{hashlib.md5(f'{event_id}:{n}'.encode()).hexdigest()}"
                        for n in range(1, 10)
                    ],
                },
                "raw_pdf_receipt_base64": _make_bloated_receipt_b64(event_id, repeat_blocks=22),
            }
            cur.execute(
                """
                INSERT INTO webhook_archive (
                    event_id, batch_id, payout_id, event_type,
                    received_at_utc, http_status, raw_payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (event_id, BATCH_ID, payout_id, event_type, ts, 200, json.dumps(envelope)),
            )

        conn.commit()
        return LedgerSummary(
            batch_id=BATCH_ID,
            total_rows=184,
            expected_usd_cents=EXPECTED_BATCH_TOTAL_USD_CENTS,
            settled_usd_cents=ACTUAL_NOSTRO_SWEPT_USD_CENTS,
            shortfall_usd_cents=EXPECTED_SHORTFALL_USD_CENTS,
        )
    finally:
        conn.close()


def cents_to_usd_str(cents: int) -> str:
    val = (Decimal(cents) / Decimal(100)).quantize(Decimal("0.01"))
    return f"{val:,.2f}"
