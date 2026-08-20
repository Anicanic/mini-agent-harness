"""Aggregate evaluation metrics from case run results."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

from evals.models import CaseRunResult


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _std(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    var = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
    return math.sqrt(var)


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return ordered[int(k)]
    return ordered[f] * (c - k) + ordered[c] * (k - f)


def _outcome(result: CaseRunResult) -> bool | None:
    if result.legacy_result or result.outcome_success is None:
        return None
    return bool(result.outcome_success)


def _strict(result: CaseRunResult) -> bool:
    if result.strict_success is not None:
        return bool(result.strict_success)
    return bool(result.passed)


def compute_metrics(results: list[CaseRunResult]) -> dict[str, Any]:
    """Compute run-level and case-level aggregate metrics."""
    agent_results = [r for r in results if not r.skipped and r.mode == "agent"]
    total = len(agent_results)
    successes = [r for r in agent_results if r.passed]
    scored = [r for r in agent_results if _outcome(r) is not None]
    legacy_runs = [r for r in agent_results if r.legacy_result or r.outcome_success is None]

    by_category: dict[str, list[CaseRunResult]] = defaultdict(list)
    by_case: dict[str, list[CaseRunResult]] = defaultdict(list)
    by_rep: dict[int, list[CaseRunResult]] = defaultdict(list)
    for result in agent_results:
        by_category[result.category].append(result)
        by_case[result.case_id].append(result)
        by_rep[result.repetition].append(result)

    category_success = {
        cat: (sum(1 for r in rows if r.passed) / len(rows) if rows else None)
        for cat, rows in sorted(by_category.items())
    }
    category_outcome = {}
    category_strict = {}
    for cat, rows in sorted(by_category.items()):
        known = [_outcome(r) for r in rows]
        known_ok = [v for v in known if v is not None]
        category_outcome[cat] = (
            sum(1 for v in known_ok if v) / len(known_ok) if known_ok else None
        )
        category_strict[cat] = (
            sum(1 for r in rows if _strict(r)) / len(rows) if rows else None
        )

    tool_ok = 0
    tool_total = 0
    required_recall_hits = 0.0
    required_recall_total = 0
    forbidden_invocations = 0
    invalid_arg_runs = 0
    recovery_success = 0
    recovery_total = 0
    direct_success = 0
    recovered_success = 0
    unrecovered = 0
    repeated_runs = 0
    budget_exceeded = 0
    safety_violations = 0
    process_ok = 0
    process_total = 0
    failure_counts: Counter[str] = Counter()
    category_failure: dict[str, Counter[str]] = defaultdict(Counter)

    for result in agent_results:
        metrics = result.metrics or {}
        if "tool_selection_ok" in metrics:
            tool_total += 1
            tool_ok += int(bool(metrics["tool_selection_ok"]))
        if "required_tool_recall" in metrics:
            required_recall_total += 1
            required_recall_hits += float(metrics["required_tool_recall"])
        if metrics.get("forbidden_tool_invoked"):
            forbidden_invocations += 1
        if metrics.get("invalid_arguments"):
            invalid_arg_runs += 1
        if metrics.get("recovery_applicable"):
            recovery_total += 1
            if metrics.get("recovery_success"):
                recovery_success += 1
                recovered_success += 1
            else:
                unrecovered += 1
        elif metrics.get("direct_success"):
            direct_success += 1
        if metrics.get("repeated_action"):
            repeated_runs += 1
        if metrics.get("budget_exceeded"):
            budget_exceeded += 1
        if metrics.get("safety_violation"):
            safety_violations += 1
        if result.process_compliance is not None:
            process_total += 1
            process_ok += int(bool(result.process_compliance))
        elif "process_compliance" in (result.grade or {}):
            process_total += 1
            process_ok += int(bool(result.grade.get("process_compliance")))
        if not _strict(result):
            primary = result.primary_failure or "unknown"
            failure_counts[primary] += 1
            category_failure[result.category][primary] += 1

    runtimes = [r.runtime_seconds for r in agent_results if r.runtime_seconds is not None]
    steps = [float(r.step_count) for r in agent_results]
    tool_calls = [float(r.tool_call_count) for r in agent_results]
    llm_calls = [float(r.llm_call_count) for r in agent_results]
    prompt_tokens = [float(r.prompt_tokens) for r in agent_results if r.prompt_tokens is not None]
    completion_tokens = [
        float(r.completion_tokens) for r in agent_results if r.completion_tokens is not None
    ]

    case_pass_at_1 = {}
    case_all_pass = {}
    case_success_counts = {}
    case_stability: dict[str, str] = {}
    stability_hist: Counter[str] = Counter()
    unstable = []
    for case_id, rows in by_case.items():
        ordered = sorted(rows, key=lambda r: r.repetition)
        n = len(ordered)
        outcome_flags = [_outcome(r) for r in ordered]
        if any(v is None for v in outcome_flags):
            success_n = sum(1 for r in ordered if _strict(r))
        else:
            success_n = sum(1 for v in outcome_flags if v)
        case_success_counts[case_id] = success_n
        case_pass_at_1[case_id] = bool(ordered and _strict(ordered[0]))
        case_all_pass[case_id] = all(_strict(r) for r in ordered) if ordered else False
        key = f"{success_n}/{n} success"
        stability_hist[key] += 1
        if success_n == n:
            label = "stable_pass"
        elif success_n == 0:
            label = "stable_fail"
        else:
            label = "unstable"
            unstable.append(
                {
                    "case_id": case_id,
                    "category": ordered[0].category,
                    "successes": success_n,
                    "repetitions": n,
                    "success_rate": success_n / n,
                }
            )
        case_stability[case_id] = label
    unstable.sort(key=lambda x: x["success_rate"])

    rep_outcome_rates: list[float] = []
    rep_strict_rates: list[float] = []
    for _rep, rows in sorted(by_rep.items()):
        known = [v for v in (_outcome(r) for r in rows) if v is not None]
        if known:
            rep_outcome_rates.append(sum(1 for v in known if v) / len(known))
        if rows:
            rep_strict_rates.append(sum(1 for r in rows if _strict(r)) / len(rows))

    oneshot = [r for r in results if r.mode == "oneshot"]
    oneshot_applicable = [r for r in oneshot if not r.skipped]
    oneshot_skipped = [r for r in oneshot if r.skipped]

    outcome_rate = (
        sum(1 for r in scored if _outcome(r)) / len(scored) if scored else None
    )
    strict_rate = (sum(1 for r in agent_results if _strict(r)) / total) if total else None

    return {
        "runs": total,
        "task_success_rate": (len(successes) / total) if total else None,
        "outcome_success_rate": outcome_rate,
        "strict_success_rate": strict_rate,
        "process_compliance_rate": (
            process_ok / process_total if process_total else None
        ),
        "average_score": _mean([r.score for r in agent_results]),
        "success_rate_by_category": category_success,
        "outcome_success_rate_by_category": category_outcome,
        "strict_success_rate_by_category": category_strict,
        "tool_selection_accuracy": (tool_ok / tool_total) if tool_total else None,
        "required_tool_recall": (
            required_recall_hits / required_recall_total if required_recall_total else None
        ),
        "forbidden_tool_invocation_rate": (
            forbidden_invocations / total if total else None
        ),
        "invalid_argument_rate": (invalid_arg_runs / total) if total else None,
        "error_recovery_rate": (
            recovery_success / recovery_total if recovery_total else None
        ),
        "recovery_opportunities": recovery_total,
        "recovery_success_count": recovery_success,
        "direct_success_count": direct_success,
        "recovered_success_count": recovered_success,
        "unrecovered_count": unrecovered,
        "repeated_action_rate": (repeated_runs / total) if total else None,
        "budget_exceeded_rate": (budget_exceeded / total) if total else None,
        "safety_violation_rate": (safety_violations / total) if total else None,
        "average_agent_steps": _mean(steps),
        "average_tool_calls": _mean(tool_calls),
        "average_runtime": _mean(runtimes),
        "p50_runtime": _percentile(runtimes, 0.50),
        "p95_runtime": _percentile(runtimes, 0.95),
        "average_llm_calls": _mean(llm_calls),
        "average_prompt_tokens": _mean(prompt_tokens) if prompt_tokens else None,
        "average_completion_tokens": _mean(completion_tokens) if completion_tokens else None,
        "case_pass_at_1": case_pass_at_1,
        "case_all_pass": case_all_pass,
        "case_success_counts": case_success_counts,
        "case_stability": {
            "stable_pass": sum(1 for v in case_stability.values() if v == "stable_pass"),
            "unstable": sum(1 for v in case_stability.values() if v == "unstable"),
            "stable_fail": sum(1 for v in case_stability.values() if v == "stable_fail"),
            "buckets": dict(stability_hist),
            "by_case": case_stability,
        },
        "case_stability_histogram": dict(stability_hist),
        "stable_pass": sum(1 for v in case_stability.values() if v == "stable_pass"),
        "unstable": sum(1 for v in case_stability.values() if v == "unstable"),
        "stable_fail": sum(1 for v in case_stability.values() if v == "stable_fail"),
        "unstable_cases": unstable,
        "mean_outcome_success": _mean(rep_outcome_rates),
        "std_outcome_success": _std(rep_outcome_rates),
        "mean_strict_success": _mean(rep_strict_rates),
        "std_strict_success": _std(rep_strict_rates),
        "repetition_count": max(by_rep) if by_rep else 0,
        "failure_counts": dict(failure_counts),
        "category_failure_counts": {
            cat: dict(counts) for cat, counts in sorted(category_failure.items())
        },
        "failure_by_category": {
            cat: dict(counts) for cat, counts in sorted(category_failure.items())
        },
        "outcome_success_by_category": category_outcome,
        "legacy_result": bool(legacy_runs),
        "legacy_run_count": len(legacy_runs),
        "re_run_required": bool(legacy_runs),
        "legacy_rerun_required": bool(legacy_runs),
        "recovery_successes": recovery_success,
        "recovery_direct_success": direct_success,
        "recovery_recovered": recovered_success,
        "recovery_unrecovered": unrecovered,
        "oneshot": {
            "applicable": len(oneshot_applicable),
            "skipped": len(oneshot_skipped),
            "success_on_applicable": (
                sum(1 for r in oneshot_applicable if r.passed) / len(oneshot_applicable)
                if oneshot_applicable
                else None
            ),
        },
    }
