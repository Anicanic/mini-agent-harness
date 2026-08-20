from __future__ import annotations

from pathlib import Path

from evals.metrics import compute_metrics
from evals.models import CaseRunResult
from evals.report import render_report_md, write_report_bundle


def test_report_generation(tmp_path: Path):
    results = [
        CaseRunResult(
            run_key="c::rep1::agent",
            case_id="c",
            category="basic_tools",
            repetition=1,
            passed=True,
            score=1.0,
            status="succeeded",
            failure_reason=None,
            grade={"passed": True, "score": 1.0, "reasons": ["ok"], "details": {}},
            task_id="t",
            trace_path="trace.json",
            workspace_path=None,
            runtime_seconds=0.5,
            step_count=1,
            tool_call_count=1,
            llm_call_count=1,
            mode="agent",
            metrics={},
        )
    ]
    config = {
        "experiment": "full_runtime",
        "model": "fake",
        "runtime_features": {"normalizer_enabled": True},
    }
    metrics = compute_metrics(results)
    md = render_report_md(config=config, metrics=metrics, results=results)
    assert "Mini Agent Harness Evaluation Report" in md
    assert "Task Success" in md
    paths = write_report_bundle(tmp_path, config=config, metrics=metrics, results=results)
    assert paths["report_md"].exists()
    assert paths["summary_json"].exists()
    assert paths["summary_csv"].exists()
