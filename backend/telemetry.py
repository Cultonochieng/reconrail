"""Sentry SDK 3.1.0 Agent Tracing, Conversations, and Dual-Sink Envelope Tap."""

from __future__ import annotations

import contextvars
import json
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import sentry_sdk
import sentry_sdk.ai
from sentry_sdk.consts import OP, SPANDATA
from sentry_sdk.integrations.openai import OpenAIIntegration
from sentry_sdk.traces import Span, SpanStatus
from sentry_sdk.transport import Transport

from backend.config import TRACES_JSONL_PATH, estimate_cost_usd, load_settings

SPAN_ORIGIN = "manual.ai.reconrail"
MAX_SPAN_PAYLOAD_CHARS = 16_000

_conversation_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "reconrail_conversation_id", default=""
)
_turn_index_var: contextvars.ContextVar[int] = contextvars.ContextVar(
    "reconrail_turn_index", default=1
)


class LocalTapTransport(Transport):
    """No-network Sentry transport used when SENTRY_DSN is unset."""

    def capture_envelope(self, envelope: Any) -> None:
        # Spans and events are already tapped via before_send_span / before_send.
        return None

    def flush(self, timeout: float, callback: Any = None) -> None:
        return None


@dataclass
class TelemetryRecorder:
    """Thread-safe in-memory and JSONL recorder for emitted Sentry spans and errors."""

    spans: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    persist_path: Path | None = TRACES_JSONL_PATH

    def record_span(self, span_dict: dict[str, Any]) -> None:
        snapshot = _normalize_span_snapshot(span_dict)
        with self._lock:
            self.spans.append(snapshot)
            if self.persist_path is not None:
                try:
                    self.persist_path.parent.mkdir(parents=True, exist_ok=True)
                    with self.persist_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"kind": "span", **snapshot}) + "\n")
                except OSError:
                    pass

    def record_event(self, event_dict: dict[str, Any]) -> None:
        summary = {
            "event_id": event_dict.get("event_id"),
            "level": event_dict.get("level", "error"),
            "message": event_dict.get("message")
            or _extract_exception_summary(event_dict),
            "tags": dict(event_dict.get("tags") or {}),
            "trace_id": (event_dict.get("contexts") or {})
            .get("trace", {})
            .get("trace_id"),
            "conversation_id": _conversation_id_var.get() or None,
        }
        with self._lock:
            self.events.append(summary)
            if self.persist_path is not None:
                try:
                    self.persist_path.parent.mkdir(parents=True, exist_ok=True)
                    with self.persist_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"kind": "event", **summary}) + "\n")
                except OSError:
                    pass

    def clear(self) -> None:
        with self._lock:
            self.spans.clear()
            self.events.clear()

    def spans_for_conversation(self, conversation_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [
                dict(s)
                for s in self.spans
                if s.get("attributes", {}).get(SPANDATA.GEN_AI_CONVERSATION_ID)
                == conversation_id
                or s.get("conversation_id") == conversation_id
            ]

    def spans_for_trace(self, trace_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(s) for s in self.spans if s.get("trace_id") == trace_id]

    def events_for_conversation(self, conversation_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [
                dict(e)
                for e in self.events
                if e.get("conversation_id") == conversation_id
            ]


RECORDER = TelemetryRecorder()
_INITIALIZED = False
_LIVE_SENTRY_ENABLED = False


def _extract_exception_summary(event_dict: dict[str, Any]) -> str:
    exc = event_dict.get("exception") or {}
    values = exc.get("values") or []
    if values:
        first = values[-1]
        return f"{first.get('type', 'Exception')}: {first.get('value', '')}"
    return "Captured exception"


def _normalize_span_snapshot(span_dict: dict[str, Any]) -> dict[str, Any]:
    attrs = dict(span_dict.get("attributes") or {})
    start_ts = float(span_dict.get("start_timestamp") or 0.0)
    end_ts = float(span_dict.get("end_timestamp") or start_ts)
    duration_ms = round(max(0.0, (end_ts - start_ts) * 1000.0), 2)
    return {
        "trace_id": span_dict.get("trace_id", ""),
        "span_id": span_dict.get("span_id", ""),
        "parent_span_id": span_dict.get("parent_span_id"),
        "name": span_dict.get("name", ""),
        "op": attrs.get("sentry.op", "default"),
        "status": span_dict.get("status", "ok"),
        "is_segment": bool(span_dict.get("is_segment", False)),
        "start_timestamp": start_ts,
        "end_timestamp": end_ts,
        "duration_ms": duration_ms,
        "conversation_id": attrs.get(SPANDATA.GEN_AI_CONVERSATION_ID)
        or _conversation_id_var.get()
        or None,
        "attributes": attrs,
    }


def _before_send_span(span: dict[str, Any], _hint: dict[str, Any]) -> dict[str, Any]:
    conv_id = _conversation_id_var.get()
    if conv_id:
        attrs = span.setdefault("attributes", {})
        attrs.setdefault(SPANDATA.GEN_AI_CONVERSATION_ID, conv_id)
        attrs.setdefault("reconrail.turn_index", _turn_index_var.get())
    RECORDER.record_span(span)
    return span


def _before_send_event(event: dict[str, Any], _hint: dict[str, Any]) -> dict[str, Any]:
    RECORDER.record_event(event)
    return event


def init_telemetry(
    *,
    force: bool = False,
    dsn_override: str | None = None,
    persist_path: Path | None = TRACES_JSONL_PATH,
) -> bool:
    """
    Initialize Sentry SDK 3.1.0 with GenAI data collection and dual-sink envelope tap.
    Returns True if live remote Sentry DSN ingestion is active, False if local tap mode.
    """
    global _INITIALIZED, _LIVE_SENTRY_ENABLED
    if _INITIALIZED and not force:
        return _LIVE_SENTRY_ENABLED

    RECORDER.persist_path = persist_path
    settings = load_settings()
    dsn = (dsn_override if dsn_override is not None else settings.sentry_dsn).strip()
    is_live = bool(dsn and not dsn.startswith("https://local@localhost"))

    init_kwargs: dict[str, Any] = {
        "dsn": dsn if is_live else "https://local@localhost/1",
        "environment": settings.sentry_environment,
        "release": settings.sentry_release,
        "traces_sample_rate": 1.0,
        "before_send_span": _before_send_span,
        "before_send": _before_send_event,
        "data_collection": {"gen_ai": {"inputs": True, "outputs": True}},
        "disabled_integrations": [OpenAIIntegration()],
    }
    if not is_live:
        init_kwargs["transport"] = LocalTapTransport()

    sentry_sdk.init(**init_kwargs)
    _INITIALIZED = True
    _LIVE_SENTRY_ENABLED = is_live
    return is_live


def set_conversation_context(conversation_id: str, turn_index: int = 1) -> None:
    """Bind Sentry Conversations ID and turn index on the active execution scope."""
    _conversation_id_var.set(conversation_id)
    _turn_index_var.set(turn_index)
    sentry_sdk.ai.set_conversation_id(conversation_id)
    scope = sentry_sdk.get_current_scope()
    scope.set_tag("reconrail.conversation_id", conversation_id)
    scope.set_tag("reconrail.turn", str(turn_index))


def get_conversation_id() -> str:
    return _conversation_id_var.get()


def bound_json_payload(payload: Any, max_chars: int = MAX_SPAN_PAYLOAD_CHARS) -> tuple[str, int, int]:
    """Serialize payload cleanly for span attributes while tracking raw size and token estimate."""
    raw_str = payload if isinstance(payload, str) else json.dumps(payload, default=str)
    raw_bytes = len(raw_str.encode("utf-8"))
    est_tokens = max(1, (len(raw_str) + 3) // 4)
    if len(raw_str) > max_chars:
        clipped = raw_str[: max_chars - 64] + f"... [clipped {len(raw_str) - max_chars} chars]"
        return clipped, raw_bytes, est_tokens
    return raw_str, raw_bytes, est_tokens


@contextmanager
def http_turn_span(route_name: str, batch_id: str, mode: str, turn_index: int) -> Iterator[Span]:
    """Top-level distributed trace segment representing an API investigation turn."""
    conv_id = _conversation_id_var.get()
    with sentry_sdk.start_span(
        name=route_name,
        attributes={
            "sentry.op": "http.server",
            "sentry.origin": SPAN_ORIGIN,
            "http.method": "POST",
            "http.route": "/api/investigate",
            "http.status_code": 200,
            "reconrail.batch_id": batch_id,
            "reconrail.mode": mode,
            "reconrail.turn_index": turn_index,
            SPANDATA.GEN_AI_CONVERSATION_ID: conv_id,
        },
    ) as span:
        yield span


@contextmanager
def invoke_agent_span(
    agent_name: str,
    model: str,
    system_instructions: str,
    user_input: str,
    mode: str,
    provider: str = "groq",
) -> Iterator[Span]:
    """Create a Sentry gen_ai.invoke_agent container span."""
    conv_id = _conversation_id_var.get()
    input_messages = [
        {"role": "system", "parts": [{"type": "text", "content": system_instructions}]},
        {"role": "user", "parts": [{"type": "text", "content": user_input}]},
    ]
    bounded_in, _, _ = bound_json_payload(input_messages, max_chars=8_000)
    with sentry_sdk.start_span(
        name=f"invoke_agent {agent_name}",
        attributes={
            "sentry.op": OP.GEN_AI_INVOKE_AGENT,
            "sentry.origin": SPAN_ORIGIN,
            SPANDATA.GEN_AI_OPERATION_NAME: "invoke_agent",
            SPANDATA.GEN_AI_AGENT_NAME: agent_name,
            SPANDATA.GEN_AI_PROVIDER_NAME: provider,
            SPANDATA.GEN_AI_SYSTEM: provider,
            SPANDATA.GEN_AI_REQUEST_MODEL: model,
            SPANDATA.GEN_AI_PIPELINE_NAME: f"reconrail_{mode}",
            SPANDATA.GEN_AI_CONVERSATION_ID: conv_id,
            SPANDATA.GEN_AI_SYSTEM_INSTRUCTIONS: system_instructions[:2000],
            SPANDATA.GEN_AI_INPUT_MESSAGES: bounded_in,
            "reconrail.mode": mode,
            "reconrail.turn_index": _turn_index_var.get(),
        },
    ) as span:
        yield span


@contextmanager
def chat_span(
    agent_name: str,
    model: str,
    provider: str,
    messages: list[dict[str, Any]],
    tool_definitions: list[dict[str, Any]] | None = None,
) -> Iterator[Span]:
    """Create a Sentry gen_ai.chat span that closes before sibling tool execution spans."""
    conv_id = _conversation_id_var.get()
    formatted_inputs = [
        {
            "role": m.get("role", "user"),
            "parts": [{"type": "text", "content": str(m.get("content", ""))}],
        }
        for m in messages
    ]
    bounded_in, raw_bytes, est_prompt_tokens = bound_json_payload(formatted_inputs, max_chars=12_000)
    attrs: dict[str, Any] = {
        "sentry.op": OP.GEN_AI_CHAT,
        "sentry.origin": SPAN_ORIGIN,
        SPANDATA.GEN_AI_OPERATION_NAME: "chat",
        SPANDATA.GEN_AI_AGENT_NAME: agent_name,
        SPANDATA.GEN_AI_PROVIDER_NAME: provider,
        SPANDATA.GEN_AI_SYSTEM: provider,
        SPANDATA.GEN_AI_REQUEST_MODEL: model,
        SPANDATA.GEN_AI_CONVERSATION_ID: conv_id,
        SPANDATA.GEN_AI_INPUT_MESSAGES: bounded_in,
        "reconrail.prompt_bytes": raw_bytes,
        "reconrail.prompt_est_tokens": est_prompt_tokens,
    }
    if tool_definitions:
        tool_json, _, _ = bound_json_payload(tool_definitions, max_chars=4_000)
        attrs[SPANDATA.GEN_AI_TOOL_DEFINITIONS] = tool_json

    with sentry_sdk.start_span(name=f"chat {model}", attributes=attrs) as span:
        yield span


def finalize_chat_span(
    span: Span,
    *,
    response_model: str,
    output_text: str,
    input_tokens: int,
    output_tokens: int,
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str = "stop",
) -> float:
    """Attach token usage, response text, and estimated cost to a gen_ai.chat span."""
    total_tokens = input_tokens + output_tokens
    cost_usd = estimate_cost_usd(response_model, input_tokens, output_tokens)
    output_msgs = [
        {"role": "assistant", "parts": [{"type": "text", "content": output_text[:4000]}]}
    ]
    span.set_attribute(SPANDATA.GEN_AI_RESPONSE_MODEL, response_model)
    span.set_attribute(SPANDATA.GEN_AI_OUTPUT_MESSAGES, json.dumps(output_msgs))
    span.set_attribute(SPANDATA.GEN_AI_RESPONSE_TEXT, output_text[:4000])
    span.set_attribute(SPANDATA.GEN_AI_RESPONSE_FINISH_REASONS, [finish_reason])
    span.set_attribute(SPANDATA.GEN_AI_USAGE_INPUT_TOKENS, int(input_tokens))
    span.set_attribute(SPANDATA.GEN_AI_USAGE_OUTPUT_TOKENS, int(output_tokens))
    span.set_attribute(SPANDATA.GEN_AI_USAGE_TOTAL_TOKENS, int(total_tokens))
    span.set_attribute("reconrail.cost_usd", cost_usd)
    if tool_calls:
        span.set_attribute(SPANDATA.GEN_AI_RESPONSE_TOOL_CALLS, json.dumps(tool_calls))
    return cost_usd


@contextmanager
def execute_tool_span(
    tool_name: str,
    tool_description: str,
    agent_name: str,
    arguments: dict[str, Any],
) -> Iterator[Span]:
    """Create a sibling Sentry gen_ai.execute_tool span under gen_ai.invoke_agent."""
    conv_id = _conversation_id_var.get()
    args_str, _, _ = bound_json_payload(arguments, max_chars=4_000)
    with sentry_sdk.start_span(
        name=f"execute_tool {tool_name}",
        attributes={
            "sentry.op": OP.GEN_AI_EXECUTE_TOOL,
            "sentry.origin": SPAN_ORIGIN,
            SPANDATA.GEN_AI_OPERATION_NAME: "execute_tool",
            SPANDATA.GEN_AI_TOOL_NAME: tool_name,
            "gen_ai.tool.type": "function",
            SPANDATA.GEN_AI_TOOL_DESCRIPTION: tool_description,
            SPANDATA.GEN_AI_AGENT_NAME: agent_name,
            SPANDATA.GEN_AI_CONVERSATION_ID: conv_id,
            SPANDATA.GEN_AI_TOOL_CALL_ARGUMENTS: args_str,
            SPANDATA.GEN_AI_TOOL_INPUT: args_str,
        },
    ) as span:
        yield span


def record_tool_result(
    span: Span,
    result: Any,
    *,
    success: bool = True,
    error_type: str | None = None,
    error_message: str | None = None,
    extra_attrs: dict[str, Any] | None = None,
) -> tuple[int, int]:
    """Record tool call output, byte/token footprint, and optional semantic error state."""
    bounded_out, raw_bytes, est_tokens = bound_json_payload(result, max_chars=MAX_SPAN_PAYLOAD_CHARS)
    span.set_attribute(SPANDATA.GEN_AI_TOOL_CALL_RESULT, bounded_out)
    span.set_attribute(SPANDATA.GEN_AI_TOOL_OUTPUT, bounded_out)
    span.set_attribute("reconrail.tool_output_bytes", raw_bytes)
    span.set_attribute("reconrail.tool_output_tokens_est", est_tokens)
    span.set_attribute("tool.success", success)
    if extra_attrs:
        for k, v in extra_attrs.items():
            span.set_attribute(k, v)
    if not success:
        span.status = SpanStatus.ERROR
        if error_type:
            span.set_attribute("error.type", error_type)
        if error_message:
            span.set_attribute("error.message", error_message)
    return raw_bytes, est_tokens


def record_handoff_span(from_agent: str, to_agent: str, reason: str) -> None:
    """Emit a Sentry gen_ai.handoff span tracking multi-agent transitions."""
    conv_id = _conversation_id_var.get()
    with sentry_sdk.start_span(
        name=f"handoff from {from_agent} to {to_agent}",
        attributes={
            "sentry.op": OP.GEN_AI_HANDOFF,
            "sentry.origin": SPAN_ORIGIN,
            SPANDATA.GEN_AI_OPERATION_NAME: "handoff",
            SPANDATA.GEN_AI_AGENT_NAME: from_agent,
            "gen_ai.handoff.target": to_agent,
            "reconrail.handoff_reason": reason,
            SPANDATA.GEN_AI_CONVERSATION_ID: conv_id,
        },
    ):
        return None


@contextmanager
def sqlite_span(sql_summary: str) -> Iterator[Span]:
    """Record a SQLite query span inside the active distributed trace."""
    with sentry_sdk.start_span(
        name=sql_summary,
        attributes={
            "sentry.op": "db.sql.query",
            "sentry.origin": SPAN_ORIGIN,
            "db.system": "sqlite",
            "db.statement": sql_summary,
        },
    ) as span:
        yield span


def flush_telemetry(timeout: float = 3.0) -> None:
    sentry_sdk.flush(timeout=timeout)
