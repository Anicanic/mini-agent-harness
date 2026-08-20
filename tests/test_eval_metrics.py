from __future__ import annotations

from evals.metrics import compute_metrics
from evals.models import CaseRunResult


def _run(case_id: str, rep: int, passed: bool, **kwargs) -> CaseRunResult:
    data = dict(
        run_key=f"{case_id}::rep{rep}::agent",
        case_id=case_id,
        category="basic_tools",
        repetition=rep,
        passed=passed,
        score=1.0 if passed else 0.0,
        status="succeeded" if passed else "failed",
        failure_reason=None if passed else "x",
        grade={"passed": passed, "score": 1.0 if passed else 0.0, "reasons": [], "details": {}},
        task_id="t",
        trace_path=None,
        workspace_path=None,
        runtime_seconds=1.0,
        step_count=2,
        tool_call_count=1,
        llm_call_count=2,
        mode="agent",
        metrics={
            "tool_selection_ok": True,
            "required_tool_recall": 1.0,
            "forbidden_tool_invoked": False,
            "invalid_arguments": False,
            "recovery_case": False,
            "recovered": False,
            "repeated_action": False,
            "budget_exceeded": False,
            "safety_violation": False,
        },
    )
    data.update(kwargs)
    return CaseRunResult(**data)


def test_metrics_and_pass_aggregation():
    results = [
        _run("a", 1, True),
        _run("a", 2, False),
        _run("b", 1, True),
        _run("b", 2, True),
    ]
    metrics = compute_metrics(results)
    assert metrics["runs"] == 4
    assert metrics["task_success_rate"] == 0.75
    assert metrics["case_pass_at_1"]["a"] is True
    assert metrics["case_pass_at_1"]["b"] is True
    assert metrics["case_all_pass"]["a"] is False
    assert metrics["case_all_pass"]["b"] is True
    assert metrics["case_success_counts"]["a"] == 1
    assert any(u["case_id"] == "a" for u in metrics["unstable_cases"])
