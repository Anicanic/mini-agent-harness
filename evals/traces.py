"""Simplified traces for evaluation reports (no full reasoning / huge outputs)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mini_agent.models import AgentState

MAX_CONTENT = 160
MAX_ANSWER = 240


def _clip(text: str | None, limit: int = MAX_CONTENT) -> str:
    raw = text or ""
    if len(raw) <= limit:
        return raw
    return raw[:limit] + "…"


def simplify_state_trace(state: AgentState) -> dict[str, Any]:
    steps = []
    for step in state.steps:
        obs = step.observation
        result = None
        if obs is not None:
            result = {
                "success": obs.success,
                "error_type": obs.error_type,
                "content": _clip(obs.content),
            }
        steps.append(
            {
                "step": step.index,
                "tool": step.action,
                "arguments": _clip(json.dumps(step.arguments or {}, ensure_ascii=False), 120),
                "result": result,
            }
        )
    return {
        "steps": steps,
        "final": _clip(state.final_answer, MAX_ANSWER),
        "status": state.status.value if state.status else None,
    }


def simplify_trace_file(path: str | Path | None) -> dict[str, Any] | None:
    if not path:
        return None
    file_path = Path(path)
    if not file_path.exists():
        return None
    try:
        data = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    steps = []
    for raw in data.get("steps") or []:
        obs = raw.get("observation") or {}
        content = obs.get("content") or obs.get("result") or ""
        steps.append(
            {
                "step": raw.get("index"),
                "tool": raw.get("action"),
                "result": {
                    "success": obs.get("success", obs.get("ok")),
                    "error_type": obs.get("error_type"),
                    "content": _clip(str(content)),
                },
            }
        )
    return {
        "steps": steps,
        "final": _clip(data.get("final_answer"), MAX_ANSWER),
        "status": data.get("status"),
    }


def format_simplified_trace(trace: dict[str, Any] | None, *, failure: str | None = None) -> str:
    if not trace:
        return "(no simplified trace)"
    lines = []
    for step in trace.get("steps") or []:
        result = step.get("result") or {}
        outcome = "ok" if result.get("success") else (result.get("error_type") or "fail")
        lines.append(f"step {step.get('step')} tool={step.get('tool')} result={outcome} {_clip(result.get('content'), 80)}")
    lines.append(f"final = {_clip(trace.get('final'), MAX_ANSWER)}")
    if failure:
        lines.append(f"failure = {failure}")
    return "\n".join(lines)
