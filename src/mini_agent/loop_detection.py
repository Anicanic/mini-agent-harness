"""Agent loop / repetition detection."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from mini_agent.models import AgentStep, ToolResult


RUNTIME_LOOP_WARNING = (
    "Runtime detected repeated actions with no new information. "
    "Do not repeat the same tool call. "
    "Choose a different tool, change the arguments, re-plan, or return a final answer."
)


@dataclass
class LoopDecision:
    """Result of loop / limit checks for the current step."""

    should_stop: bool = False
    should_warn: bool = False
    reason: str | None = None
    message: str | None = None


def action_fingerprint(tool_name: str, arguments: dict[str, Any]) -> str:
    """Stable fingerprint for a tool call."""
    return json.dumps(
        {"tool": tool_name, "arguments": arguments},
        sort_keys=True,
        ensure_ascii=False,
    )


def observation_fingerprint(result: ToolResult) -> str:
    """Fingerprint for an observation used in repetition detection."""
    return json.dumps(
        {
            "success": result.success,
            "content": result.content,
            "error_type": result.error_type,
            "error_message": result.error_message,
        },
        sort_keys=True,
        ensure_ascii=False,
    )


def evaluate_limits(
    *,
    step_count: int,
    tool_call_count: int,
    elapsed_seconds: float,
    max_steps: int,
    max_tool_calls: int,
    max_runtime_seconds: float,
) -> LoopDecision:
    """Check hard runtime limits before / after steps."""
    if step_count >= max_steps:
        return LoopDecision(
            should_stop=True,
            reason="max_steps_exceeded",
            message=f"Reached max steps ({max_steps})",
        )
    if tool_call_count >= max_tool_calls:
        return LoopDecision(
            should_stop=True,
            reason="max_tool_calls_exceeded",
            message=f"Reached max tool calls ({max_tool_calls})",
        )
    if elapsed_seconds >= max_runtime_seconds:
        return LoopDecision(
            should_stop=True,
            reason="max_runtime_exceeded",
            message=f"Reached max runtime ({max_runtime_seconds}s)",
        )
    return LoopDecision()


def evaluate_repetition(
    steps: list[AgentStep],
    *,
    max_repeated_actions: int,
    max_repeated_observations: int,
    warning_already_issued: bool,
) -> LoopDecision:
    """Detect repeated actions / observations.

    First detection returns a warning (should_warn=True).
    Subsequent repetition after a warning stops the run.
    """
    if not steps:
        return LoopDecision()

    # Consecutive identical actions
    consecutive_actions = 1
    last_fp = steps[-1].action_fingerprint
    for step in reversed(steps[:-1]):
        if step.action_fingerprint == last_fp and step.action != "final":
            consecutive_actions += 1
        else:
            break

    # Recent window frequency
    window = steps[-max(max_repeated_actions * 2, 6) :]
    recent_same = sum(1 for step in window if step.action_fingerprint == last_fp)

    # Consecutive identical observations
    consecutive_obs = 0
    last_obs: str | None = None
    for step in reversed(steps):
        if step.observation is None:
            break
        fp = observation_fingerprint(step.observation)
        if last_obs is None:
            last_obs = fp
            consecutive_obs = 1
            continue
        if fp == last_obs:
            consecutive_obs += 1
        else:
            break

    # Consecutive identical errors
    consecutive_errors = 0
    last_error: str | None = None
    for step in reversed(steps):
        if step.observation is None or step.observation.success:
            break
        err = f"{step.observation.error_type}:{step.observation.error_message}"
        if last_error is None:
            last_error = err
            consecutive_errors = 1
            continue
        if err == last_error:
            consecutive_errors += 1
        else:
            break

    repeated = (
        consecutive_actions >= max_repeated_actions
        or recent_same >= max_repeated_actions + 1
        or consecutive_obs >= max_repeated_observations
        or consecutive_errors >= max_repeated_observations
    )

    if not repeated:
        return LoopDecision()

    if not warning_already_issued:
        return LoopDecision(
            should_warn=True,
            reason="repeated_action_detected",
            message=RUNTIME_LOOP_WARNING,
        )

    return LoopDecision(
        should_stop=True,
        reason="repeated_action_limit_exceeded",
        message="Repeated actions/observations exceeded the configured limit",
    )
