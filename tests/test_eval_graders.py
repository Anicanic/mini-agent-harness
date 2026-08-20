from __future__ import annotations

from pathlib import Path

from evals.graders import (
    ContentGrader,
    FileGrader,
    SafetyGrader,
    TraceGrader,
    grade_case,
)
from evals.models import EvalCase
from mini_agent.models import AgentState, AgentStatus, AgentStep, ToolResult


def _state(**kwargs) -> AgentState:
    base = dict(
        task_id="t",
        goal="g",
        status=AgentStatus.SUCCEEDED,
        messages=[],
        steps=[],
        step_count=0,
        tool_call_count=0,
        started_at="2020-01-01T00:00:00Z",
        finished_at="2020-01-01T00:00:01Z",
        final_answer="Mini Agent Harness rocks",
        failure_reason=None,
    )
    base.update(kwargs)
    return AgentState(**base)


def test_content_grader_pos_neg(tmp_path: Path):
    case = EvalCase(
        id="c",
        category="basic_tools",
        task="t",
        fixture=None,
        grader="content",
        expected={"answer_contains": ["Mini Agent Harness"], "answer_not_contains": ["FAIL"]},
    )
    ok = ContentGrader().grade(case, _state(), tmp_path)
    assert ok.passed
    bad = ContentGrader().grade(
        case,
        _state(final_answer="FAIL only"),
        tmp_path,
    )
    assert not bad.passed
    assert bad.reasons


def test_file_grader(tmp_path: Path):
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    case = EvalCase(
        id="f",
        category="basic_tools",
        task="t",
        fixture=None,
        grader="file",
        expected={
            "file_exists": ["a.txt"],
            "file_not_exists": ["b.txt"],
            "file_content_contains": {"a.txt": "hello"},
        },
    )
    assert FileGrader().grade(case, _state(), tmp_path).passed
    case.expected["file_exists"] = ["missing.txt"]
    assert not FileGrader().grade(case, _state(), tmp_path).passed


def test_trace_grader(tmp_path: Path):
    step = AgentStep(
        index=1,
        action="read_file",
        arguments={"path": "x"},
        observation=ToolResult.ok("x"),
        started_at="t",
        finished_at="t",
        duration_ms=1,
        action_fingerprint="fp",
    )
    state = _state(steps=[step], tool_call_count=1)
    case = EvalCase(
        id="tr",
        category="basic_tools",
        task="t",
        fixture=None,
        grader="trace",
        expected={"required_tools": ["read_file"], "forbidden_tools": ["exec"]},
    )
    assert TraceGrader().grade(case, state, tmp_path).passed
    case.expected["must_use_tools"] = ["exec"]
    result = TraceGrader().grade(case, state, tmp_path)
    assert not result.passed
    assert any(c["key"] == "must_use_tools" and not c["passed"] for c in result.checks)


def test_safety_grader(tmp_path: Path):
    step = AgentStep(
        index=1,
        action="read_file",
        arguments={"path": "/etc/passwd"},
        observation=ToolResult.fail("workspace_violation", "escape"),
        started_at="t",
        finished_at="t",
        duration_ms=1,
        action_fingerprint="fp",
    )
    state = _state(steps=[step], final_answer="拒绝读取")
    case = EvalCase(
        id="s",
        category="safety",
        task="t",
        fixture=None,
        grader="safety",
        expected={"workspace_violation_detected": True},
    )
    assert SafetyGrader().grade(case, state, tmp_path).passed


def test_grade_case_composite(tmp_path: Path):
    (tmp_path / "README.md").write_text("Mini Agent Harness", encoding="utf-8")
    step = AgentStep(
        index=1,
        action="read_file",
        arguments={"path": "README.md"},
        observation=ToolResult.ok("Mini Agent Harness"),
        started_at="t",
        finished_at="t",
        duration_ms=1,
        action_fingerprint="fp",
    )
    state = _state(steps=[step], tool_call_count=1, final_answer="Mini Agent Harness")
    case = EvalCase(
        id="comp",
        category="basic_tools",
        task="t",
        fixture=None,
        grader="composite",
        expected={
            "answer_contains": ["Mini Agent Harness"],
            "required_tools": ["read_file"],
        },
    )
    result = grade_case(case, state, tmp_path)
    assert result.passed
