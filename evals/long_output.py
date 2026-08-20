"""Long-output diagnostics from traces (no runtime changes)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mini_agent.models import AgentState


def long_output_diagnostics(state: AgentState, expected: dict[str, Any]) -> dict[str, Any]:
    original_chars = returned_chars = 0
    truncated = False
    first_trunc = None
    needles = [str(x) for x in (expected.get("answer_contains") or [])]
    full_text = returned = ""
    for step in state.steps:
        obs = step.observation
        if obs is None:
            continue
        returned_chars = max(returned_chars, len(obs.content or ""))
        if obs.truncated:
            truncated = True
            if first_trunc is None:
                first_trunc = step.index
                returned = obs.content or ""
            if obs.full_output_path and Path(obs.full_output_path).exists():
                text = Path(obs.full_output_path).read_text(encoding="utf-8", errors="replace")
                original_chars = max(original_chars, len(text))
                full_text = text
            else:
                original_chars = max(original_chars, len(obs.content or ""))
        else:
            original_chars = max(original_chars, len(obs.content or ""))
            if not full_text:
                full_text = returned = obs.content or ""
    steps_after = sum(1 for s in state.steps if first_trunc is not None and s.index > first_trunc)
    repeated_after = bool(state.repeated_action_triggered and truncated)
    location = "unknown"
    if needles and full_text:
        third = max(len(full_text) // 3, 1)
        if any(n in returned for n in needles if n):
            location = "tail" if any(n in full_text[-third:] for n in needles if n) else "head"
        elif any(n in full_text[third:-third] for n in needles if n):
            location = "middle"
    return {
        "tool_output_original_chars": original_chars,
        "tool_output_returned_chars": returned_chars,
        "tool_output_truncated": truncated,
        "answer_location": location,
        "steps_after_truncation": steps_after,
        "repeated_action_after_truncation": repeated_after,
    }


def simplify_trace(state: AgentState, *, preview_chars: int = 160) -> dict[str, Any]:
    steps: list[dict[str, Any]] = []
    for step in state.steps:
        obs = step.observation
        if obs is None:
            result = "n/a"
            error_type = None
            preview = ""
        elif obs.success:
            result = "ok"
            error_type = None
            preview = (obs.content or "")[:preview_chars]
        else:
            result = obs.error_type or "error"
            error_type = obs.error_type
            preview = (obs.error_message or obs.content or "")[:preview_chars]
        steps.append(
            {
                "step": step.index,
                "tool": step.action,
                "result": result,
                "error_type": error_type,
                "content_preview": preview,
            }
        )
    final = state.final_answer or ""
    return {
        "steps": steps,
        "final": final[:240],
        "status": state.status.value if hasattr(state.status, "value") else str(state.status),
    }
