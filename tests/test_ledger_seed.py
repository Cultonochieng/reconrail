"""Verify cent-exact settlement ledger seed math for Batch STL-2026-1214-KE."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from backend.ledger_db import (
    ACTUAL_NOSTRO_SWEPT_USD_CENTS,
    BATCH_ID,
    EXPECTED_BATCH_TOTAL_USD_CENTS,
    EXPECTED_SHORTFALL_USD_CENTS,
    init_and_seed_ledger,
)


def test_ledger_seed_cent_exact_shortfall(tmp_path: Path) -> None:
    db_path = tmp_path / "ledger.sqlite"
    summary = init_and_seed_ledger(db_path=db_path, force_reset=True)

    assert summary.batch_id == BATCH_ID
    assert summary.total_rows == 184
    assert summary.expected_usd_cents == EXPECTED_BATCH_TOTAL_USD_CENTS == 24_891_000
    assert summary.settled_usd_cents == ACTUAL_NOSTRO_SWEPT_USD_CENTS == 23_408_950
    assert summary.shortfall_usd_cents == EXPECTED_SHORTFALL_USD_CENTS == 1_482_050

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        page1_anomalies = conn.execute(
            "SELECT COUNT(*) FROM settlements WHERE row_num <= 50 AND shortfall_usd_cents > 0"
        ).fetchone()[0]
        assert page1_anomalies == 0, "All 3 anomalies must sit past page 1 (row 50)"

        anomalies = conn.execute(
            "SELECT row_num, payout_id, shortfall_usd_cents, anomaly_code "
            "FROM settlements WHERE shortfall_usd_cents > 0 ORDER BY row_num ASC"
        ).fetchall()
        assert len(anomalies) == 3
        assert [(a["row_num"], a["payout_id"], a["shortfall_usd_cents"]) for a in anomalies] == [
            (114, "PO-9914", 840_000),
            (139, "PO-9882", 492_050),
            (167, "CB-4410", 150_000),
        ]
        assert sum(a["shortfall_usd_cents"] for a in anomalies) == 1_482_050
    finally:
        conn.close()
