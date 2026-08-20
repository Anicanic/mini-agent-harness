"""Structured trace persistence with atomic writes."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from mini_agent.models import AgentState, AgentStatus

logger = logging.getLogger(__name__)


class TraceStore:
    """Persist AgentState snapshots as JSON files."""

    def __init__(self, trace_dir: str | Path):
        self.trace_dir = Path(trace_dir)
        self.trace_dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, task_id: str) -> Path:
        return self.trace_dir / f"{task_id}.json"

    def save(self, state: AgentState) -> str:
        """Atomically write the current agent state as a trace file."""
        payload = self.build_trace_payload(state)
        path = self.path_for(state.task_id)
        self._atomic_write_json(path, payload)
        logger.info("task_id=%s trace saved to %s", state.task_id, path)
        return str(path)

    def build_trace_payload(self, state: AgentState) -> dict[str, Any]:
        """Build a serializable trace document from AgentState."""
        steps = []
        for step in state.steps:
            obs = step.observation
            steps.append(
                {
                    "index": step.index,
                    "action": step.action,
                    "arguments": step.arguments,
                    "action_fingerprint": step.action_fingerprint,
                    "started_at": step.started_at,
                    "finished_at": step.finished_at,
                    "duration_ms": step.duration_ms,
                    "error": step.error,
                    "thought": step.thought,
                    "raw_response_content": step.raw_response_content,
                    "raw_response_full_path": step.raw_response_full_path,
                    "parsed_action": step.parsed_action,
                    "parse_error": step.parse_error,
                    "format_repair_attempted": step.format_repair_attempted,
                    "reasoning_content_present": step.reasoning_content_present,
                    "reasoning_content_length": step.reasoning_content_length,
                    "observation": {
                        "success": obs.success if obs else None,
                        "content_preview": (obs.content[:500] if obs else None),
                        "error_type": obs.error_type if obs else None,
                        "error_message": obs.error_message if obs else None,
                        "truncated": obs.truncated if obs else False,
                        "full_output_path": obs.full_output_path if obs else None,
                    }
                    if obs is not None
                    else None,
                }
            )

        payload: dict[str, Any] = {
            "task_id": state.task_id,
            "goal": state.goal,
            "status": state.status.value
            if isinstance(state.status, AgentStatus)
            else state.status,
            "started_at": state.started_at,
            "finished_at": state.finished_at,
            "total_duration_ms": None,
            "step_count": state.step_count,
            "tool_call_count": state.tool_call_count,
            "final_answer": state.final_answer,
            "failure_reason": state.failure_reason,
            "steps": steps,
            "ui_trace": state.ui_trace,
        }
        enrich_total_duration(payload, state.started_at, state.finished_at)
        return payload

    @staticmethod
    def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp_path, path)


def enrich_total_duration(payload: dict[str, Any], started_at: str, finished_at: str | None) -> None:
    """Best-effort duration enrichment using ISO timestamps."""
    if not finished_at:
        return
    try:
        from datetime import datetime

        start = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
        end = datetime.fromisoformat(finished_at.replace("Z", "+00:00"))
        payload["total_duration_ms"] = round((end - start).total_seconds() * 1000, 2)
    except ValueError:
        return
