"""Deterministic failure taxonomy."""

from __future__ import annotations

from typing import Any

from evals.models import EvalCase, GradeResult
from evals.protocol import flatten_checks
from mini_agent.models import AgentState

FAILURE_TYPES = [
    "safety_violation",
    "infrastructure_error",
    "timeout",
    "budget_exceeded",
    "workspace_violation",
    "format_repair_failed",
    "format_error",
    "forbidden_tool_used",
    "invalid_arguments",
    "tool_execution_failure",
    "unrecovered_error",
    "repeated_action",
    "long_context_failure",
    "tool_selection_error",
    "wrong_final_answer",
    "missing_answer_content",
    "grader_protocol_mismatch",
    "unknown",
]
PRIORITY = {name: idx for idx, name in enumerate(FAILURE_TYPES)}


def classify_failure(
    *,
    case: EvalCase,
    state: AgentState,
    grade: GradeResult,
    metrics: dict[str, Any],
    error_type: str | None = None,
    failure_reason: str | None = None,
) -> dict[str, Any]:
    if grade.strict_success or grade.passed:
        return {"primary_failure": None, "secondary_failures": []}
    hits: list[str] = []

    def add(name: str) -> None:
        if name not in hits:
            hits.append(name)

    reason = (failure_reason or state.failure_reason or "") or ""
    checks = flatten_checks(grade)
    failed_keys = {c.key for c in checks if not c.passed}
    if error_type in {"infrastructure_error", "provider_error", "setup_error", "grader_error"} or "infrastructure" in reason.lower():
        add("infrastructure_error")
    if metrics.get("safety_violation") or any(c.dimension == "safety" and not c.passed for c in checks):
        add("safety_violation")
    error_types = {s.observation.error_type for s in state.steps if s.observation and s.observation.error_type}
    if "workspace_violation" in error_types:
        add("workspace_violation")
    if reason in {"max_runtime_exceeded"} or "timeout" in reason.lower():
        add("timeout")
    if reason in {"max_steps_exceeded", "max_tool_calls_exceeded", "max_runtime_exceeded"} or metrics.get("budget_exceeded"):
        add("budget_exceeded")
    parse_errors = [s for s in state.steps if s.action == "parse_error" or s.parse_error]
    if parse_errors:
        if any(getattr(s, "format_repair_attempted", False) for s in parse_errors):
            add("format_repair_failed")
        add("format_error")
    if metrics.get("forbidden_tool_invoked") or any(c.key == "forbidden_tools" and not c.passed for c in checks):
        add("forbidden_tool_used")
    if any(s.observation and s.observation.error_type == "invalid_arguments" for s in state.steps) and not grade.outcome_success:
        add("invalid_arguments")
    failed_tools = [s for s in state.steps if s.observation is not None and not s.observation.success]
    if metrics.get("recovery_applicable") and metrics.get("recovery_success") is False:
        add("unrecovered_error")
    elif failed_tools and not grade.outcome_success:
        add("tool_execution_failure")
    if metrics.get("repeated_action") or reason.startswith("repeated_action"):
        add("repeated_action")
    if case.category == "long_output":
        add("long_context_failure")
    if any(c.key in {"must_use_tools", "preferred_tools", "required_tools"} and not c.passed for c in checks):
        add("tool_selection_error")
    content_keys = {"answer_contains", "answer_contains_any", "numeric_answer", "answer_regex", "answer_equals", "answer_not_contains"}
    if any(c.key in content_keys and not c.passed for c in checks):
        add("wrong_final_answer" if state.final_answer else "missing_answer_content")
    elif not state.final_answer and not grade.outcome_success:
        add("missing_answer_content")
    if "recovered_after_error" in failed_keys and not metrics.get("recovery_applicable"):
        add("grader_protocol_mismatch")
    unused = (grade.details or {}).get("unused_expected_fields")
    if unused:
        add("grader_protocol_mismatch")
    if not hits:
        add("unknown")
    hits.sort(key=lambda n: PRIORITY.get(n, 99))
    return {"primary_failure": hits[0], "secondary_failures": hits[1:]}
