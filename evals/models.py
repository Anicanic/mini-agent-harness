"""Eval case and result data models."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any

from evals.constants import SCHEMA_VERSION, SUITE_VERSION


@dataclass
class EvalCase:
    id: str
    category: str
    task: str
    fixture: str | None
    grader: str
    expected: dict[str, Any]
    tags: list[str] = field(default_factory=list)
    max_steps: int | None = None
    max_tool_calls: int | None = None
    timeout_seconds: float | None = None
    fake_script: list[Any] | None = None
    oneshot_applicable: bool | None = None
    fault_injection: dict[str, Any] | None = None
    schema_version: int = SCHEMA_VERSION
    suite_version: str = SUITE_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GradeResult:
    passed: bool
    score: float
    reasons: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)
    checks: list[dict[str, Any]] = field(default_factory=list)
    outcome_success: bool | None = None
    strict_success: bool | None = None
    process_compliance: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CaseRunResult:
    run_key: str
    case_id: str
    category: str
    repetition: int
    passed: bool
    score: float
    status: str
    failure_reason: str | None
    grade: dict[str, Any]
    task_id: str | None
    trace_path: str | None
    workspace_path: str | None
    runtime_seconds: float | None
    step_count: int = 0
    tool_call_count: int = 0
    llm_call_count: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    error_type: str | None = None
    mode: str = "agent"
    skipped: bool = False
    skip_reason: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    outcome_success: bool | None = None
    strict_success: bool | None = None
    process_compliance: bool | None = None
    primary_failure: str | None = None
    secondary_failures: list[str] = field(default_factory=list)
    recovery_applicable: bool | None = None
    recovery_success: bool | None = None
    direct_success: bool | None = None
    legacy_result: bool = False
    schema_version: int | None = None
    suite_version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def case_run_from_dict(data: dict[str, Any]) -> CaseRunResult:
    known = {item.name for item in fields(CaseRunResult)}
    payload = {key: value for key, value in data.items() if key in known}
    if "outcome_success" not in data:
        payload["legacy_result"] = True
        payload.setdefault("outcome_success", None)
        payload.setdefault("strict_success", data.get("passed"))
    return CaseRunResult(**payload)
