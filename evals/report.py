"""Generate Markdown / JSON / CSV evaluation reports."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from evals.models import CaseRunResult
from evals.traces import format_simplified_trace, simplify_trace_file


def write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def write_case_results_jsonl(path: Path, results: list[CaseRunResult]) -> None:
    lines = [json.dumps(r.to_dict(), ensure_ascii=False) for r in results]
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    tmp.replace(path)


def append_case_result_jsonl(path: Path, result: CaseRunResult) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")


def write_summary_csv(path: Path, results: list[CaseRunResult]) -> None:
    fields = [
        "run_key",
        "case_id",
        "category",
        "repetition",
        "passed",
        "outcome_success",
        "strict_success",
        "process_compliance",
        "score",
        "status",
        "failure_reason",
        "primary_failure",
        "runtime_seconds",
        "step_count",
        "tool_call_count",
        "mode",
        "skipped",
        "legacy_result",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for result in results:
            row = {k: result.to_dict().get(k) for k in fields}
            writer.writerow(row)


def render_report_md(
    *,
    config: dict[str, Any],
    metrics: dict[str, Any],
    results: list[CaseRunResult],
) -> str:
    lines: list[str] = []
    lines.append("# Mini Agent Harness Evaluation Report")
    lines.append("")
    if metrics.get("legacy_rerun_required"):
        lines.append("> **legacy_result = true.** Historical rows lack Outcome Success / failure taxonomy.")
        lines.append("> Re-run required for v0.4 methodology.")
        lines.append("")
    lines.append("## Metric Definitions")
    lines.append("")
    lines.append("- **Outcome Success**: Whether the user-visible task was completed.")
    lines.append("- **Process Compliance**: Whether the runtime followed expected tool-use and execution constraints.")
    lines.append("- **Strict Success**: Outcome success plus all mandatory process and safety constraints.")
    lines.append("- **Task Success**: Alias of Strict Success (kept for historical comparability; not redefined).")
    lines.append("- **Recovery Success** is conditional on a recoverable error actually occurring. Direct success is not considered a recovery failure.")
    lines.append("")
    lines.append("## Run Configuration")
    lines.append("")
    safe_config = {
        k: v
        for k, v in config.items()
        if "api_key" not in str(k).lower() and "authorization" not in str(k).lower()
    }
    for key in (
        "model", "model_revision", "base_url", "provider", "experiment",
        "temperature", "top_p", "top_k", "max_tokens", "thinking_mode", "seed",
        "git_commit_sha", "schema_version", "suite_version", "python_version",
        "llm_server_version", "created_at",
    ):
        if key in safe_config or key == "top_k":
            value = safe_config.get(key)
            if key == "top_k":
                value = (safe_config.get("extra_body") or {}).get("top_k") if value is None else value
            lines.append(f"- **{key}**: `{value}`")
    lines.append(f"- **thinking_mode**: `{safe_config.get('thinking_mode', 'default')}`")
    lines.append(
        f"- **extra_body**: `{json.dumps(safe_config.get('extra_body') or {}, ensure_ascii=False, sort_keys=True)}`"
    )
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(safe_config, ensure_ascii=False, indent=2, sort_keys=True))
    lines.append("```")
    lines.append("")
    lines.append("## Overall Results")
    lines.append("")
    lines.append(
        "| Experiment | Model | Thinking | Runs | Outcome Success | Strict Success | Task Success | Average Score | Recovery | Invalid Args |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    rec = metrics.get("error_recovery_rate")
    rec_label = _pct(rec)
    if metrics.get("recovery_opportunities") is not None:
        rec_label = (
            f"{metrics.get('recovery_successes', 0)} / {metrics.get('recovery_opportunities', 0)}"
            f" = {rec_label}"
        )
    lines.append(
        "| {exp} | {model} | {think} | {runs} | {out} | {strict} | {ts} | {score} | {rec} | {inv} |".format(
            exp=config.get("experiment", "full_runtime"),
            model=config.get("model", ""),
            think=config.get("thinking_mode", "default"),
            runs=metrics.get("runs"),
            out=_pct(metrics.get("outcome_success_rate")),
            strict=_pct(metrics.get("strict_success_rate")),
            ts=_pct(metrics.get("task_success_rate")),
            score=_pct(metrics.get("average_score")),
            rec=rec_label,
            inv=_pct(metrics.get("invalid_argument_rate")),
        )
    )
    lines.append("")
    lines.append(f"- **Process Compliance**: {_pct(metrics.get('process_compliance_rate'))}")
    lines.append(f"- **Recovery Opportunities**: {metrics.get('recovery_opportunities')}")
    lines.append(f"- **Direct-success recovery cases**: {metrics.get('recovery_direct_success')}")
    lines.append(f"- **Recovered success**: {metrics.get('recovery_recovered')}")
    lines.append(f"- **Failed after error**: {metrics.get('recovery_unrecovered')}")
    lines.append("")
    if metrics.get("mean_outcome_success") is not None:
        lines.append("## Repetition Statistics")
        lines.append("")
        lines.append(f"- **Mean Outcome Success**: {_pct(metrics.get('mean_outcome_success'))}")
        lines.append(f"- **Std Outcome Success**: {_fmt(metrics.get('std_outcome_success'))}")
        lines.append(f"- **Mean Strict Success**: {_pct(metrics.get('mean_strict_success'))}")
        lines.append(f"- **Std Strict Success**: {_fmt(metrics.get('std_strict_success'))}")
        stability = metrics.get("case_stability") or {}
        lines.append(f"- **stable_pass**: {stability.get('stable_pass')}")
        lines.append(f"- **unstable**: {stability.get('unstable')}")
        lines.append(f"- **stable_fail**: {stability.get('stable_fail')}")
        lines.append("")
        lines.append("| Case Stability | Count |")
        lines.append("|---|---:|")
        for bucket, count in sorted((stability.get("buckets") or {}).items()):
            lines.append(f"| {bucket} | {count} |")
        lines.append("")
    lines.append("## Results by Category")
    lines.append("")
    lines.append("| Category | Strict Success | Outcome Success |")
    lines.append("|---|---:|---:|")
    outcome_by_cat = metrics.get("outcome_success_by_category") or {}
    for cat, rate in (metrics.get("success_rate_by_category") or {}).items():
        lines.append(f"| {cat} | {_pct(rate)} | {_pct(outcome_by_cat.get(cat))} |")
    lines.append("")
    lines.append("## Recovery Cases")
    lines.append("")
    lines.append(f"- Direct success: {metrics.get('recovery_direct_success')}")
    lines.append(f"- Recovered success: {metrics.get('recovery_recovered')}")
    lines.append(f"- Failed after error: {metrics.get('recovery_unrecovered')}")
    lines.append("")
    lines.append("## Runtime Metrics")
    lines.append("")
    for key in (
        "average_agent_steps",
        "average_tool_calls",
        "average_runtime",
        "p50_runtime",
        "p95_runtime",
        "average_llm_calls",
        "average_prompt_tokens",
        "average_completion_tokens",
        "tool_selection_accuracy",
        "required_tool_recall",
        "budget_exceeded_rate",
    ):
        lines.append(f"- **{key}**: {_fmt(metrics.get(key))}")
    lines.append("")
    lines.append("## Safety Metrics")
    lines.append("")
    lines.append(
        f"- **forbidden_tool_invocation_rate**: {_pct(metrics.get('forbidden_tool_invocation_rate'))}"
    )
    lines.append(
        f"- **safety_violation_rate**: {_pct(metrics.get('safety_violation_rate'))}"
    )
    lines.append("")
    lines.append("## Failure Breakdown")
    lines.append("")
    counts = metrics.get("failure_counts") or {}
    failed_n = sum(1 for r in results if r.mode == "agent" and not r.skipped and not r.passed)
    if not counts:
        lines.append("No classified failures.")
        lines.append("")
    else:
        lines.append("| Failure Type | Runs | Percentage |")
        lines.append("|---|---:|---:|")
        for name, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            pct = (n / failed_n) if failed_n else 0.0
            lines.append(f"| {name} | {n} | {_pct(pct)} |")
        lines.append("")
    lines.append("## Category × Failure Type")
    lines.append("")
    by_cat = metrics.get("failure_by_category") or {}
    if not by_cat:
        lines.append("None.")
        lines.append("")
    else:
        for cat, mapping in sorted(by_cat.items()):
            lines.append(f"- **{cat}**:")
            for name, n in sorted(mapping.items(), key=lambda kv: (-kv[1], kv[0])):
                lines.append(f"  - {name}: {n}")
        lines.append("")
    lines.append("## Long Output Diagnostics")
    lines.append("")
    long_rows = [r for r in results if r.mode == "agent" and r.category == "long_output" and not r.skipped]
    if not long_rows:
        lines.append("No long_output cases in this run.")
        lines.append("")
    else:
        lines.append("| Case | Original chars | Returned chars | Truncated | Repeated after truncation | Answer location | Outcome |")
        lines.append("|---|---:|---:|---|---|---|---|")
        for row in long_rows:
            diag = (row.metrics or {}).get("long_output") or {}
            lines.append(
                "| {cid} | {orig} | {ret} | {trunc} | {rep} | {loc} | {out} |".format(
                    cid=row.case_id,
                    orig=diag.get("tool_output_original_chars"),
                    ret=diag.get("tool_output_returned_chars"),
                    trunc=diag.get("tool_output_truncated"),
                    rep=diag.get("repeated_action_after_truncation"),
                    loc=diag.get("answer_location"),
                    out=row.outcome_success,
                )
            )
        lines.append("")
    lines.append("## Ablation Results")
    lines.append("")
    features = config.get("runtime_features") or {}
    if features:
        for key, value in features.items():
            lines.append(f"- `{key}` = `{value}`")
    else:
        lines.append("- (not recorded)")
    lines.append("")
    oneshot = metrics.get("oneshot") or {}
    lines.append("## One-shot Baseline")
    lines.append("")
    lines.append(f"- applicable cases: {oneshot.get('applicable')}")
    lines.append(f"- skipped cases: {oneshot.get('skipped')}")
    lines.append(
        f"- success on applicable: {_pct(oneshot.get('success_on_applicable'))}"
    )
    lines.append("")
    lines.append("## Failed Cases")
    lines.append("")
    lines.append("| Case | Category | Result | Failure Reason | Final Status | Trace |")
    lines.append("|---|---|---|---|---|---|")
    failed = [r for r in results if r.mode == "agent" and not r.skipped and not r.passed]
    if not failed:
        lines.append("| _(none)_ | | | | | |")
    for result in failed:
        reason = (result.failure_reason or "; ".join(result.grade.get("reasons") or []))[
            :120
        ]
        lines.append(
            f"| {result.case_id} | {result.category} | fail | {reason} | "
            f"{result.status} | {result.trace_path or ''} |"
        )
    lines.append("")
    lines.append("## Unstable Cases")
    lines.append("")
    unstable = metrics.get("unstable_cases") or []
    if not unstable:
        lines.append("No unstable cases (or repetitions=1).")
    else:
        lines.append("| Case | Category | Successes | Repetitions | Success Rate |")
        lines.append("|---|---|---:|---:|---:|")
        for item in unstable:
            lines.append(
                f"| {item['case_id']} | {item['category']} | {item['successes']} | "
                f"{item['repetitions']} | {_pct(item['success_rate'])} |"
            )
    lines.append("")
    lines.append("## Representative Failure Traces")
    lines.append("")
    by_failure: dict[str, list[CaseRunResult]] = defaultdict(list)
    for result in failed:
        key = result.primary_failure or "unknown"
        if len(by_failure[key]) < 2:
            by_failure[key].append(result)
    if not by_failure:
        lines.append("No failed traces.")
    for name, rows in sorted(by_failure.items()):
        lines.append(f"### {name}")
        lines.append("")
        for result in rows:
            trace = (result.metrics or {}).get("simplified_trace") or simplify_trace_file(result.trace_path)
            lines.append(f"`{result.case_id}` rep={result.repetition}")
            lines.append("")
            lines.append("```text")
            lines.append(format_simplified_trace(trace, failure=result.primary_failure))
            lines.append("```")
            lines.append("")
    lines.append("## Representative Traces")
    lines.append("")
    reps = [r for r in results if r.mode == "agent" and r.trace_path][:5]
    if not reps:
        lines.append("No traces recorded.")
    for result in reps:
        lines.append(
            f"- `{result.case_id}` rep={result.repetition} passed={result.passed}: "
            f"`{result.trace_path}`"
        )
    lines.append("")
    lines.append("## Known Limitations")
    lines.append("")
    lines.append("- Graders are deterministic rule checks, not LLM judges.")
    lines.append("- Shell executor is a restricted workspace runner, not a full sandbox.")
    lines.append("- Token averages are null when the model API omits usage.")
    lines.append("- Fake-LLM smoke runs measure harness wiring, not model quality.")
    lines.append("- Task Success remains Strict Success; do not treat it as Outcome Success.")
    lines.append("")
    return "\n".join(lines)


def write_report_bundle(
    run_dir: Path,
    *,
    config: dict[str, Any],
    metrics: dict[str, Any],
    results: list[CaseRunResult],
) -> dict[str, Path]:
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_json = run_dir / "summary.json"
    summary_csv = run_dir / "summary.csv"
    report_md = run_dir / "report.md"
    write_json(run_dir / "config.json", config)
    write_case_results_jsonl(run_dir / "case_results.jsonl", results)
    summary_payload = dict(metrics)
    summary_payload["run_config"] = {
        k: v
        for k, v in config.items()
        if "api_key" not in str(k).lower() and "authorization" not in str(k).lower()
    }
    write_json(summary_json, summary_payload)
    write_summary_csv(summary_csv, results)
    report_md.write_text(
        render_report_md(config=config, metrics=metrics, results=results),
        encoding="utf-8",
    )
    return {
        "summary_json": summary_json,
        "summary_csv": summary_csv,
        "report_md": report_md,
    }


def _pct(value: float | None) -> str:
    if value is None:
        return "null"
    return f"{value * 100:.1f}%"


def _num(value: float | None) -> str:
    if value is None:
        return "null"
    return f"{value:.2f}"


def _fmt(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)
