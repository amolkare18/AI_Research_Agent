"""
helpers/telemetry.py
Lightweight in-process telemetry for token usage and judge output.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone


_run_telemetry: ContextVar[dict | None] = ContextVar("run_telemetry", default=None)


def _blank_telemetry(session_id: int | None = None, topic: str | None = None) -> dict:
    return {
        "session_id": session_id,
        "topic": topic,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "gemini_calls": [],
        "totals": {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
        },
        "judge": None,
    }


@contextmanager
def run_telemetry(session_id: int | None = None, topic: str | None = None):
    telemetry = _blank_telemetry(session_id=session_id, topic=topic)
    token = _run_telemetry.set(telemetry)
    try:
        yield telemetry
    finally:
        _run_telemetry.reset(token)


def get_run_telemetry() -> dict | None:
    return _run_telemetry.get()


def _coerce_int(value):
    try:
        if value is None:
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def record_gemini_usage(
    *,
    model: str,
    structured_output: bool,
    prompt_tokens=None,
    output_tokens=None,
    total_tokens=None,
):
    telemetry = _run_telemetry.get()
    if telemetry is None:
        return

    prompt_tokens = _coerce_int(prompt_tokens)
    output_tokens = _coerce_int(output_tokens)
    total_tokens = _coerce_int(total_tokens)
    if total_tokens is None and prompt_tokens is not None and output_tokens is not None:
        total_tokens = prompt_tokens + output_tokens

    call = {
        "model": model,
        "structured_output": structured_output,
        "input_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }
    telemetry["gemini_calls"].append(call)

    if prompt_tokens is not None:
        telemetry["totals"]["input_tokens"] += prompt_tokens
    if output_tokens is not None:
        telemetry["totals"]["output_tokens"] += output_tokens
    if total_tokens is not None:
        telemetry["totals"]["total_tokens"] += total_tokens


def record_judge_result(result: dict):
    telemetry = _run_telemetry.get()
    if telemetry is not None:
        telemetry["judge"] = result
