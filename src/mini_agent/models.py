"""Structured Agent state and tool result models."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class AgentStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    STOPPED = "stopped"


@dataclass
class ToolResult:
    """Unified tool execution result returned to the agent loop."""

    success: bool
    content: str
    error_type: str | None = None
    error_message: str | None = None
    truncated: bool = False
    full_output_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_observation_dict(self) -> dict[str, Any]:
        """Legacy-compatible observation payload for prompts / Web UI."""
        payload: dict[str, Any] = {
            "ok": self.success,
            "result": self.content,
            "truncated": self.truncated,
        }
        if self.error_type:
            payload["error_type"] = self.error_type
        if self.error_message:
            payload["error"] = self.error_message
        if self.full_output_path:
            payload["full_output_path"] = self.full_output_path
        if self.metadata:
            payload["metadata"] = self.metadata
        return payload

    @classmethod
    def ok(cls, content: str, **metadata: Any) -> ToolResult:
        return cls(success=True, content=content, metadata=dict(metadata))

    @classmethod
    def fail(
        cls,
        error_type: str,
        error_message: str,
        content: str = "",
        **metadata: Any,
    ) -> ToolResult:
        return cls(
            success=False,
            content=content,
            error_type=error_type,
            error_message=error_message,
            metadata=dict(metadata),
        )


@dataclass
class AgentStep:
    """One step in the agent execution loop."""

    index: int
    action: str
    arguments: dict[str, Any]
    observation: ToolResult | None
    started_at: str
    finished_at: str | None
    duration_ms: float | None
    action_fingerprint: str
    error: str | None = None
    raw_llm_output: str | None = None
    thought: str | None = None
    raw_response_content: str | None = None
    raw_response_full_path: str | None = None
    parsed_action: dict[str, Any] | None = None
    parse_error: str | None = None
    format_repair_attempted: bool = False
    reasoning_content_present: bool = False
    reasoning_content_length: int = 0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.observation is not None:
            data["observation"] = self.observation.to_dict()
        return data


@dataclass
class AgentState:
    """Full runtime state for a single agent task."""

    task_id: str
    goal: str
    status: AgentStatus
    messages: list[dict[str, Any]]
    steps: list[AgentStep]
    step_count: int
    tool_call_count: int
    started_at: str
    finished_at: str | None
    final_answer: str | None
    failure_reason: str | None
    parse_error_count: int = 0
    loop_warning_issued: bool = False
    repeated_action_triggered: bool = False
    llm_call_count: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    ui_trace: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "goal": self.goal,
            "status": self.status.value if isinstance(self.status, AgentStatus) else self.status,
            "messages": self.messages,
            "steps": [step.to_dict() for step in self.steps],
            "step_count": self.step_count,
            "tool_call_count": self.tool_call_count,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "final_answer": self.final_answer,
            "failure_reason": self.failure_reason,
            "parse_error_count": self.parse_error_count,
            "loop_warning_issued": self.loop_warning_issued,
            "repeated_action_triggered": self.repeated_action_triggered,
            "llm_call_count": self.llm_call_count,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "ui_trace": self.ui_trace,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AgentState:
        """Rebuild AgentState from a serialized dict (for graders / resume)."""
        steps: list[AgentStep] = []
        for raw_step in data.get("steps") or []:
            obs_raw = raw_step.get("observation")
            observation = None
            if isinstance(obs_raw, dict):
                observation = ToolResult(
                    success=bool(obs_raw.get("success")),
                    content=str(obs_raw.get("content") or ""),
                    error_type=obs_raw.get("error_type"),
                    error_message=obs_raw.get("error_message"),
                    truncated=bool(obs_raw.get("truncated", False)),
                    full_output_path=obs_raw.get("full_output_path"),
                    metadata=dict(obs_raw.get("metadata") or {}),
                )
            steps.append(
                AgentStep(
                    index=int(raw_step.get("index", 0)),
                    action=str(raw_step.get("action") or ""),
                    arguments=dict(raw_step.get("arguments") or {}),
                    observation=observation,
                    started_at=str(raw_step.get("started_at") or ""),
                    finished_at=raw_step.get("finished_at"),
                    duration_ms=raw_step.get("duration_ms"),
                    action_fingerprint=str(raw_step.get("action_fingerprint") or ""),
                    error=raw_step.get("error"),
                    raw_llm_output=raw_step.get("raw_llm_output"),
                    thought=raw_step.get("thought"),
                    raw_response_content=raw_step.get("raw_response_content"),
                    raw_response_full_path=raw_step.get("raw_response_full_path"),
                    parsed_action=raw_step.get("parsed_action"),
                    parse_error=raw_step.get("parse_error"),
                    format_repair_attempted=bool(
                        raw_step.get("format_repair_attempted", False)
                    ),
                    reasoning_content_present=bool(
                        raw_step.get("reasoning_content_present", False)
                    ),
                    reasoning_content_length=int(
                        raw_step.get("reasoning_content_length") or 0
                    ),
                )
            )
        status_raw = data.get("status", AgentStatus.PENDING)
        status = (
            AgentStatus(status_raw)
            if not isinstance(status_raw, AgentStatus)
            else status_raw
        )
        return cls(
            task_id=str(data.get("task_id") or ""),
            goal=str(data.get("goal") or ""),
            status=status,
            messages=list(data.get("messages") or []),
            steps=steps,
            step_count=int(data.get("step_count") or len(steps)),
            tool_call_count=int(data.get("tool_call_count") or 0),
            started_at=str(data.get("started_at") or ""),
            finished_at=data.get("finished_at"),
            final_answer=data.get("final_answer"),
            failure_reason=data.get("failure_reason"),
            parse_error_count=int(data.get("parse_error_count") or 0),
            loop_warning_issued=bool(data.get("loop_warning_issued", False)),
            repeated_action_triggered=bool(data.get("repeated_action_triggered", False)),
            llm_call_count=int(data.get("llm_call_count") or 0),
            prompt_tokens=data.get("prompt_tokens"),
            completion_tokens=data.get("completion_tokens"),
            ui_trace=list(data.get("ui_trace") or []),
        )
