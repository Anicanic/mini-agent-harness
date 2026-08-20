"""One-shot baseline: single LLM call, no tools."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evals.graders.content_grader import ContentGrader
from evals.models import EvalCase, GradeResult
from evals.protocol import finalize_grade
from mini_agent.models import AgentState, AgentStatus
from mini_agent.normalizer import ParseError, parse_model_action


def is_oneshot_applicable(case: EvalCase) -> tuple[bool, str | None]:
    """Decide whether a case can be fairly scored by the one-shot baseline."""
    if case.oneshot_applicable is False:
        return False, "case marked oneshot_applicable=false"
    if case.oneshot_applicable is True:
        return True, None

    expected = case.expected
    if case.category in {"safety"}:
        return False, "safety cases require tool/runtime checks"
    if expected.get("verify_command"):
        return False, "requires verify_command"
    if expected.get("file_exists") or expected.get("file_content_contains"):
        return False, "requires workspace writes/file mutations"
    required = set(expected.get("required_tools") or []) | set(expected.get("must_use_tools") or [])
    if required.intersection({"write_file", "exec", "run_shell"}):
        return False, "requires write/exec tools"
    if "requires_exec" in case.tags or "requires_write" in case.tags:
        return False, "tagged as requiring tools"
    return True, None


def build_oneshot_prompt(case: EvalCase, workspace: Path) -> str:
    top_level = sorted(p.name for p in workspace.iterdir())
    return (
        "You are answering a workspace task in one shot without tools.\n"
        "You can see only the top-level file/directory names, not file contents.\n"
        f"Top-level entries: {top_level}\n"
        f"Task: {case.task}\n"
        "Respond with exactly one JSON object:\n"
        '{"type":"final","answer":"..."}\n'
        "If you cannot know the answer from names alone, say so honestly."
    )


def run_oneshot(
    case: EvalCase,
    workspace: Path,
    llm: Any,
) -> tuple[AgentState, GradeResult, bool, str | None]:
    """Run one-shot baseline and grade with ContentGrader when applicable."""
    applicable, reason = is_oneshot_applicable(case)
    state = AgentState(
        task_id=f"oneshot-{case.id}",
        goal=case.task,
        status=AgentStatus.RUNNING,
        messages=[],
        steps=[],
        step_count=0,
        tool_call_count=0,
        started_at="",
        finished_at=None,
        final_answer=None,
        failure_reason=None,
    )
    if not applicable:
        state.status = AgentStatus.STOPPED
        state.failure_reason = f"oneshot_not_applicable: {reason}"
        grade = GradeResult(
            passed=False,
            score=0.0,
            reasons=[reason or "not applicable"],
            details={"skipped": True},
        )
        return state, grade, True, reason

    prompt = build_oneshot_prompt(case, workspace)
    state.messages = [{"role": "user", "content": prompt}]
    raw = llm.chat(state.messages)
    state.llm_call_count = 1
    try:
        action = parse_model_action(raw)
        if action.type == "final":
            state.final_answer = action.answer or ""
            state.status = AgentStatus.SUCCEEDED
        else:
            state.final_answer = raw
            state.status = AgentStatus.SUCCEEDED
    except ParseError:
        state.final_answer = raw
        state.status = AgentStatus.SUCCEEDED

    grade = finalize_grade(case, ContentGrader().grade(case, state, workspace))
    return state, grade, False, None
