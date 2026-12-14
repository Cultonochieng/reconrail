# ReconRail

ReconRail is a Python FastAPI multi-agent reconciliation service for cross-border M-Pesa B2C (`KES`), card (`Pesapal / Stripe`), and `SWIFT USD` Nostro settlement batches, instrumented with Sentry Python SDK `3.1.0` GenAI tracing and Conversations.

- Interactive trace console: https://cultonochieng.github.io/reconrail/
- Models tested: `openai/gpt-oss-120b` and `openai/gpt-oss-20b` on Groq (OpenRouter fallback)

## Live benchmark results (Batch `STL-2026-1214-KE`, 184 rows, `$14,820.50` shortfall)

Three discrepancies sit past row 50 in the seeded SQLite ledger: row 114 (`PO-9914`, `$8,400.00` duplicate M-Pesa B2C retry), row 139 (`PO-9882`, `$4,920.50` expired `FX-WIN-02` lock drift), and row 167 (`CB-4410`, `$1,500.00` unposted T+1 chargeback reserve).

| Metric | v1 naive | Contract probe | v2 patched | Delta |
| :--- | ---: | ---: | ---: | ---: |
| Total tokens (3 turns) | 35,006 | 0 | 2,991 | -91.5% |
| Wall clock latency (3 turns) | 105.46s | 0.92s | 3.44s | -96.7% |
| Sentry estimated cost per run | $0.00870 | $0.00000 | $0.00070 | -91.9% |
| LLM calls / tool calls | 7 / 8 | 0 / 1 | 3 / 5 | -57% / -38% |
| Discrepancies reconciled | 0 / 3 ($0.00) | Halted pre-LLM | 3 / 3 ($14,820.50) | 0% to 100% |

## Failure modes reproduced and fixed

1. Silent HTTP 200 pagination drop: `/internal/v1/settlements` caps responses at 50 rows with `has_more: true`. The `v1` tool ignored `has_more`, missed rows 114, 139, and 167, and let `JournalVerifier` fabricate a generic reserve plug. `v2` enforces `SemanticToolContractGuard` (promoting unconsumed cursors to `SpanStatus.ERROR` in probe mode and auto-draining all 4 pages in production).
2. Webhook archive payload bloat: `v1` passed 22 routing audit headers and raw base64 PDF receipts across three turns and five agent handoffs. `v2` hashes PDFs to 16-character SHA-256 digests and passes compact `ref://batch/...` handles.
3. Integer-scaled FX mismatch: `/internal/v1/fx-rates` returns scaled integers (`12800` and `13600` at `scale=100`). `v1` divided without scaling (`$49.21` instead of `$4,920.50`). `v2` normalizes minor units with `Decimal` arithmetic.

## Running locally

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

To run a live benchmark and push traces into a Sentry project:

```bash
cp .env.example .env
# Populate GROQ_API_KEY and SENTRY_DSN locally
python scripts/push_live_sentry_traces.py
```

## License

Source-available for technical review, judging, and non-commercial evaluation. See [LICENSE](LICENSE).
