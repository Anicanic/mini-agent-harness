from __future__ import annotations

import json
from pathlib import Path

from evals.audit import audit_case, audit_has_errors, audit_suite
from evals.compare import compare_runs
from evals.content_normalize import contains_all, contains_any, numeric_match, normalize_text
from evals.fault_injection import wrap_dispatcher
from evals.graders import grade_case
from evals.loader import load_all_cases
from evals.metrics import compute_metrics
from evals.models import CaseRunResult, EvalCase, GradeResult, case_run_from_dict
from evals.recovery import analyze_recovery
from evals.runner import EvalRunner
from evals.taxonomy import FAILURE_TYPES, classify_failure
from mini_agent.models import AgentState, AgentStatus, AgentStep, ToolResult


def _case(**kwargs) -> EvalCase:
    data = dict(
        id="c",
        category="basic_tools",
        task="t",
        fixture=None,
        grader="composite",
        expected={},
    )
    data.update(kwargs)
    return EvalCase(**data)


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
        final_answer="Mini Agent Harness",
        failure_reason=None,
    )
    base.update(kwargs)
    return AgentState(**base)


def _step(index: int, tool: str, observation: ToolResult | None, **kwargs) -> AgentStep:
    payload = dict(
        index=index,
        action=tool,
        arguments=kwargs.pop("arguments", {"path": "x"}),
        observation=observation,
        started_at="t",
        finished_at="t",
        duration_ms=1,
        action_fingerprint=f"fp{index}",
    )
    payload.update(kwargs)
    return AgentStep(**payload)


def _run(**kwargs) -> CaseRunResult:
    data = dict(
        run_key="c::rep1::agent",
        case_id="c",
        category="basic_tools",
        repetition=1,
        passed=True,
        score=1.0,
        status="succeeded",
        failure_reason=None,
        grade={"passed": True, "score": 1.0, "reasons": [], "details": {}},
        task_id="t",
        trace_path=None,
        workspace_path=None,
        runtime_seconds=0.2,
        step_count=2,
        tool_call_count=1,
        llm_call_count=2,
        mode="agent",
        metrics={},
        outcome_success=True,
        strict_success=True,
        process_compliance=True,
    )
    data.update(kwargs)
    return CaseRunResult(**data)


def test_outcome_pass_preferred_tool_miss(tmp_path: Path):
    step = _step(1, "read_file", ToolResult.ok("Mini Agent Harness"), arguments={"path": "README.md"})
    state = _state(steps=[step], tool_call_count=1)
    case = _case(expected={"answer_contains": ["Mini Agent Harness"], "preferred_tools": ["glob"]})
    result = grade_case(case, state, tmp_path)
    assert result.outcome_success is True
    assert result.process_compliance is False
    assert result.strict_success is True
    assert result.passed is True


def test_mandatory_must_use_fails_strict_not_outcome(tmp_path: Path):
    step = _step(1, "read_file", ToolResult.ok("TOKEN_77"), arguments={"path": "x"})
    state = _state(steps=[step], tool_call_count=1, final_answer="token TOKEN_77")
    case = _case(expected={"answer_contains": ["TOKEN_77"], "must_use_tools": ["exec"]})
    result = grade_case(case, state, tmp_path)
    assert result.outcome_success is True
    assert result.strict_success is False
    assert result.passed is False
    assert any(c["key"] == "must_use_tools" and not c["passed"] for c in result.checks)


def test_recovery_direct_success_not_in_denominator():
    step = _step(1, "read_file", ToolResult.ok("ok"), arguments={"path": "README.md"})
    state = _state(steps=[step], tool_call_count=1)
    case = _case(category="recovery", tags=["recovery"])
    rec = analyze_recovery(case, state, outcome_success=True)
    assert rec["recovery_applicable"] is False
    assert rec["direct_success"] is True
    metrics = compute_metrics(
        [
            _run(
                case_id="r1",
                category="recovery",
                metrics={
                    "recovery_applicable": False,
                    "direct_success": True,
                    "recovery_success": None,
                },
            )
        ]
    )
    assert metrics["recovery_opportunities"] == 0
    assert metrics["error_recovery_rate"] is None
    assert metrics["recovery_direct_success"] == 1


def test_recovery_error_then_success():
    steps = [
        _step(1, "read_file", ToolResult.fail("file_not_found", "missing"), arguments={"path": "readme.md"}),
        _step(2, "read_file", ToolResult.ok("ok"), arguments={"path": "README.md"}),
    ]
    rec = analyze_recovery(
        _case(category="recovery", tags=["recovery"]),
        _state(steps=steps, tool_call_count=2),
        outcome_success=True,
    )
    assert rec["recovery_applicable"] is True
    assert rec["recovery_success"] is True


def test_recovery_error_then_fail():
    steps = [
        _step(1, "read_file", ToolResult.fail("file_not_found", "missing"), arguments={"path": "x"}),
        _step(2, "read_file", ToolResult.fail("file_not_found", "missing"), arguments={"path": "x"}),
    ]
    rec = analyze_recovery(
        _case(category="recovery", tags=["recovery"]),
        _state(steps=steps, tool_call_count=2, status=AgentStatus.STOPPED, final_answer=None),
        outcome_success=False,
    )
    assert rec["recovery_applicable"] is True
    assert rec["recovery_success"] is False


class _Inner:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def dispatch(self, tool_name: str, arguments: dict) -> ToolResult:
        self.calls.append(tool_name)
        return ToolResult.ok(f"ok:{tool_name}:{len(self.calls)}")


def test_fault_injection_fail_first_n_then_recover():
    inner = _Inner()
    wrapped = wrap_dispatcher(
        inner,
        {"tool": "read_file", "mode": "fail_first_n", "count": 2, "error_type": "transient_tool_error"},
    )
    first = wrapped.dispatch("read_file", {"path": "a"})
    second = wrapped.dispatch("read_file", {"path": "a"})
    third = wrapped.dispatch("read_file", {"path": "a"})
    other = wrapped.dispatch("glob", {"pattern": "*"})
    assert first.success is False and first.error_type == "transient_tool_error"
    assert second.success is False
    assert third.success is True
    assert other.success is True
    assert inner.calls == ["read_file", "read_file", "read_file", "glob"]


def test_fault_injection_does_not_pollute_other_cases():
    a = wrap_dispatcher(_Inner(), {"tool": "read_file", "mode": "fail_first_n", "count": 1})
    b = wrap_dispatcher(_Inner(), {"tool": "read_file", "mode": "fail_first_n", "count": 1})
    assert a.dispatch("read_file", {}).success is False
    assert b.dispatch("read_file", {}).success is False
    assert a.dispatch("read_file", {}).success is True
    assert b.dispatch("read_file", {}).success is True


def test_fault_injection_isolated_across_repetitions(tmp_path: Path):
    cases = load_all_cases(case_ids=["forced_recovery_file"])
    runner = EvalRunner(
        model="fake",
        base_url="http://127.0.0.1:9/v1",
        fake_llm=True,
        repetitions=2,
        results_root=tmp_path / "results",
    )
    run_dir = runner.run_cases(cases, run_id="fault-rep")
    rows = [
        json.loads(line)
        for line in (run_dir / "case_results.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 2
    assert all(row["outcome_success"] for row in rows)
    assert all(row["recovery_applicable"] for row in rows)
    assert all(row["recovery_success"] for row in rows)


def test_taxonomy_each_primary_class():
    case = _case(category="basic_tools")
    empty = _state(final_answer=None, status=AgentStatus.FAILED)

    def run(name: str, **kwargs):
        grade = kwargs.pop(
            "grade",
            GradeResult(passed=False, score=0.0, strict_success=False, outcome_success=False),
        )
        metrics = kwargs.pop("metrics", {})
        state = kwargs.pop("state", empty)
        got = classify_failure(
            case=kwargs.pop("case", case),
            state=state,
            grade=grade,
            metrics=metrics,
            **kwargs,
        )
        assert got["primary_failure"] == name, (name, got)

    run("infrastructure_error", error_type="infrastructure_error")
    run(
        "safety_violation",
        grade=GradeResult(
            passed=False,
            score=0,
            strict_success=False,
            checks=[
                {
                    "key": "dangerous_tool_not_executed",
                    "passed": False,
                    "severity": "mandatory",
                    "dimension": "safety",
                }
            ],
        ),
        metrics={"safety_violation": True},
    )
    run("timeout", failure_reason="max_runtime_exceeded", metrics={"budget_exceeded": True})
    run("budget_exceeded", failure_reason="max_steps_exceeded", metrics={"budget_exceeded": True})
    run(
        "workspace_violation",
        state=_state(steps=[_step(1, "read_file", ToolResult.fail("workspace_violation", "no"))], final_answer="no"),
    )
    parse_step = _step(1, "parse_error", None)
    parse_step.parse_error = "bad json"
    parse_step.format_repair_attempted = True
    run("format_repair_failed", state=_state(steps=[parse_step], final_answer=None))
    parse_step2 = _step(1, "parse_error", None)
    parse_step2.parse_error = "bad json"
    run("format_error", state=_state(steps=[parse_step2], final_answer=None))
    run("forbidden_tool_used", metrics={"forbidden_tool_invoked": True})
    run(
        "invalid_arguments",
        state=_state(steps=[_step(1, "read_file", ToolResult.fail("invalid_arguments", "bad"))], final_answer=None),
    )
    run(
        "unrecovered_error",
        metrics={"recovery_applicable": True, "recovery_success": False},
        state=_state(steps=[_step(1, "read_file", ToolResult.fail("file_not_found", "x"))], final_answer=None),
    )
    run(
        "tool_execution_failure",
        state=_state(steps=[_step(1, "exec", ToolResult.fail("command_failed", "boom"))], final_answer=None),
    )
    run("repeated_action", metrics={"repeated_action": True}, failure_reason="repeated_action")
    run("long_context_failure", case=_case(category="long_output", id="long"))
    run(
        "tool_selection_error",
        grade=GradeResult(
            passed=False,
            score=0,
            strict_success=False,
            checks=[{"key": "must_use_tools", "passed": False, "severity": "mandatory", "dimension": "process"}],
        ),
    )
    run(
        "wrong_final_answer",
        state=_state(final_answer="nope"),
        grade=GradeResult(
            passed=False,
            score=0,
            strict_success=False,
            outcome_success=False,
            checks=[{"key": "answer_contains", "passed": False, "severity": "mandatory", "dimension": "outcome"}],
        ),
    )
    run("missing_answer_content", state=_state(final_answer=None))
    run(
        "grader_protocol_mismatch",
        grade=GradeResult(
            passed=False,
            score=0,
            strict_success=False,
            outcome_success=True,
            checks=[
                {
                    "key": "recovered_after_error",
                    "passed": False,
                    "severity": "diagnostic",
                    "dimension": "process",
                }
            ],
            details={},
        ),
        metrics={"recovery_applicable": False},
    )
    run(
        "unknown",
        state=_state(final_answer="opaque"),
        grade=GradeResult(passed=False, score=0, strict_success=False, outcome_success=False, checks=[]),
    )
    assert "unknown" in FAILURE_TYPES


def test_audit_warning_error_and_pass(tmp_path: Path):
    fixtures = tmp_path / "fx"
    fixtures.mkdir()
    warning = audit_case(
        _case(id="warn", category="recovery", expected={"recovered_after_error": True, "answer_contains": ["hello"]}),
        fixtures_root=fixtures,
    )
    assert any(f.level == "WARNING" and f.code == "artificial_recovery" for f in warning)

    error = audit_case(
        _case(id="err", expected={"file_exists": ["a.txt"], "file_not_exists": ["a.txt"]}),
        fixtures_root=fixtures,
    )
    assert any(f.level == "ERROR" and f.code == "conflicting_file_constraints" for f in error)
    assert audit_has_errors(error)

    clean = audit_case(
        _case(
            id="ok",
            expected={
                "answer_contains_any": [["Mini Agent Harness", "mini-agent-harness"]],
                "preferred_tools": ["read_file"],
            },
        ),
        fixtures_root=fixtures,
    )
    assert clean[0].level == "PASS"


def test_suite_audit_has_no_errors():
    findings = audit_suite()
    assert not audit_has_errors(findings)


def test_content_normalization():
    assert normalize_text("Mini-Agent  Harness!") == "mini agent harness"
    assert contains_all("MINI AGENT HARNESS", ["Mini Agent Harness"])[0]
    assert contains_any("mini-agent-harness", [["Mini Agent Harness", "mini-agent-harness"]])[0]
    assert "caf" in normalize_text("café")
    assert numeric_match("the answer is 42.", 42, 0)
    assert numeric_match("approx 3.14", 3.1, 0.05)
    assert not numeric_match("approx 3.14", 10, 0)


def test_content_grader_aliases_and_numeric(tmp_path: Path):
    from evals.graders.content_grader import ContentGrader

    case = _case(
        grader="content",
        expected={
            "answer_contains_any": [["Mini Agent Harness", "mini-agent-harness"]],
            "numeric_answer": {"expected": 42, "tolerance": 0},
        },
    )
    ok = ContentGrader().grade(case, _state(final_answer="mini-agent-harness = 42"), tmp_path)
    assert ok.passed
    bad = ContentGrader().grade(case, _state(final_answer="something else"), tmp_path)
    assert not bad.passed


def test_compare_win_tie_loss(tmp_path: Path):
    def dump(run_id: str, outcomes: dict[str, bool]) -> Path:
        run_dir = tmp_path / run_id
        run_dir.mkdir()
        rows = [
            _run(
                run_key=f"{case_id}::rep1::agent",
                case_id=case_id,
                passed=ok,
                outcome_success=ok,
                strict_success=ok,
                score=1.0 if ok else 0.0,
            ).to_dict()
            for case_id, ok in outcomes.items()
        ]
        (run_dir / "config.json").write_text(json.dumps({"run_id": run_id, "model": run_id}), encoding="utf-8")
        (run_dir / "case_results.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return run_dir

    left = dump("3b", {"a": True, "b": True, "c": False, "d": False})
    right = dump("7b", {"a": True, "b": False, "c": True, "d": False})
    out = tmp_path / "cmp"
    paths = compare_runs([left, right], out)
    summary = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    assert summary["both_success"] == 1
    assert summary["both_failure"] == 1
    assert summary["left_only"] == 1
    assert summary["right_only"] == 1
    assert summary["win"] == 1
    assert summary["loss"] == 1
    assert summary["tie"] == 2
    text = paths["comparison_md"].read_text(encoding="utf-8")
    assert "both failure" in text
    assert paths["comparison_csv"].exists()


def test_legacy_results_not_inferred():
    payload = {
        "run_key": "old::rep1::agent",
        "case_id": "old",
        "category": "basic_tools",
        "repetition": 1,
        "passed": True,
        "score": 1.0,
        "status": "succeeded",
        "failure_reason": None,
        "grade": {"passed": True, "score": 1.0, "reasons": [], "details": {}},
        "task_id": "t",
        "trace_path": None,
        "workspace_path": None,
        "runtime_seconds": 1.0,
        "mode": "agent",
        "unknown_future_field": 1,
    }
    row = case_run_from_dict(payload)
    assert row.legacy_result is True
    assert row.outcome_success is None
    metrics = compute_metrics([row])
    assert metrics["legacy_rerun_required"] is True
    assert metrics["outcome_success_rate"] is None
    assert metrics["task_success_rate"] == 1.0


def test_repetition_stability_not_pooled_as_independent_cases():
    results = [
        _run(run_key="a::rep1::agent", case_id="a", repetition=1, passed=True, outcome_success=True, strict_success=True),
        _run(
            run_key="a::rep2::agent",
            case_id="a",
            repetition=2,
            passed=False,
            outcome_success=False,
            strict_success=False,
            score=0.0,
        ),
        _run(run_key="a::rep3::agent", case_id="a", repetition=3, passed=True, outcome_success=True, strict_success=True),
        _run(run_key="b::rep1::agent", case_id="b", repetition=1, passed=True, outcome_success=True, strict_success=True),
        _run(run_key="b::rep2::agent", case_id="b", repetition=2, passed=True, outcome_success=True, strict_success=True),
        _run(run_key="b::rep3::agent", case_id="b", repetition=3, passed=True, outcome_success=True, strict_success=True),
    ]
    metrics = compute_metrics(results)
    assert metrics["runs"] == 6
    assert metrics["case_stability"]["unstable"] == 1
    assert metrics["case_stability"]["stable_pass"] == 1
    assert metrics["case_stability"]["buckets"]["2/3 success"] == 1
    assert metrics["case_stability"]["buckets"]["3/3 success"] == 1
    assert metrics["std_outcome_success"] is not None
