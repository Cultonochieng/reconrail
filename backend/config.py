"""Runtime configuration and open-weight LLM provider routing for ReconRail."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
LEDGER_DB_PATH = DATA_DIR / "reconrail_ledger.sqlite"
TRACES_JSONL_PATH = DATA_DIR / "sentry_traces.jsonl"
BENCHMARK_JSON_PATH = DATA_DIR / "verified_benchmark.json"


# Published per-million token pricing (USD) for transparent cost telemetry.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.10, 0.50),
    "qwen/qwen3.8-27b": (0.25, 0.55),
    "meta-llama/llama-3.3-70b-instruct": (0.59, 0.79),
    "llama-3.3-70b-versatile": (0.59, 0.79),
}


@dataclass(frozen=True)
class Settings:
    sentry_dsn: str
    sentry_environment: str
    sentry_release: str
    groq_api_key: str
    openrouter_api_key: str
    primary_model: str
    specialist_model: str
    openrouter_model: str
    gateway_base_url: str


def load_settings() -> Settings:
    return Settings(
        sentry_dsn=os.getenv("SENTRY_DSN", "").strip(),
        sentry_environment=os.getenv("SENTRY_ENVIRONMENT", "development").strip(),
        sentry_release=os.getenv("SENTRY_RELEASE", "reconrail@0.2.0").strip(),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY", "").strip(),
        primary_model=os.getenv("RECONRAIL_PRIMARY_MODEL", "openai/gpt-oss-120b").strip(),
        specialist_model=os.getenv("RECONRAIL_SPECIALIST_MODEL", "openai/gpt-oss-20b").strip(),
        openrouter_model=os.getenv(
            "RECONRAIL_OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct"
        ).strip(),
        gateway_base_url=os.getenv("RECONRAIL_GATEWAY_URL", "http://127.0.0.1:8000").strip(),
    )


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (0.59, 0.79))
    cost = (max(0, input_tokens) / 1_000_000.0) * in_rate + (
        max(0, output_tokens) / 1_000_000.0
    ) * out_rate
    return round(cost, 6)
