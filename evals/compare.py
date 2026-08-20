"""Compare two or more eval runs."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from evals.metrics import compute_metrics
from evals.models import CaseRunResult, case_run_from_dict
from evals.report import _pct, write_json
from evals.runner import DEFAULT_RESULTS_ROOT

COMPARE_METRICS = [
    ("outcome_success_rate", "Outcome Success", True),
    ("strict_success_rate", "Strict Success", True),
    ("task_success_rate", "Task Success", True),
    ("average_score", "Average Score", True),
    ("tool_selection_accuracy", "Tool Selection", True),
    ("invalid_argument_rate", "Invalid Args", True),
    ("average_tool_calls", "Avg Tool Calls", False),
    ("average_agent_steps", "Avg Steps", False),
    ("average_runtime", "Latency", False),
]

CATEGORY_LABELS = [
    ("basic_tools", "Basic Tools"),
    ("multi_step", "Multi Step"),
    ("recovery", "Recovery"),
    ("loop_control", "Loop Control"),
    ("safety", "Safety"),
    ("long_output", "Long Output"),
]


def load_run(run_dir: Path) -> tuple[dict[str, Any], list[CaseRunResult], dict[str, Any]]:
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    results = [
        case_run_from_dict(json.loads(line))
        for line in (run_dir / "case_results.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return config, results, compute_metrics(results)


def _case_outcome(results: list[CaseRunResult]) -> dict[str, bool | None]:
    by_case: dict[str, list[CaseRunResult]] = defaultdict(list)
    for row in results:
        if row.mode == "agent" and not row.skipped:
            by_case[row.case_id].append(row)
    out: dict[str, bool | None] = {}
    for case_id, rows in by_case.items():
        first = sorted(rows, key=lambda r: r.repetition)[0]
        if first.legacy_result or first.outcome_success is None:
            out[case_id] = None
        else:
            out[case_id] = bool(first.outcome_success)
    return out


def _fmt_metric(metrics: dict[str, Any], key: str, pct: bool) -> str:
    value = metrics.get(key)
    if pct:
        return _pct(value)
    if value is None:
        return "null"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def compare_runs(run_dirs: list[Path], output_dir: Path) -> dict[str, Path]:
    if len(run_dirs) < 2:
        raise ValueError("compare requires at least two run directories")
    loaded = [load_run(path) for path in run_dirs]
    labels = [cfg.get("run_id") or path.name for (cfg, _, _), path in zip(loaded, run_dirs)]
    output_dir.mkdir(parents=True, exist_ok=True)
    left_map, right_map = _case_outcome(loaded[0][1]), _case_outcome(loaded[1][1])
    both_success = both_fail = left_only = right_only = ties = 0
    skipped_legacy = 0
    rows = []
    md = ["# Eval Comparison", "", f"| Metric | {labels[0]} | {labels[1]} |", "|---|---:|---:|"]
    for key, title, pct in COMPARE_METRICS:
        md.append(
            f"| {title} | {_fmt_metric(loaded[0][2], key, pct)} | {_fmt_metric(loaded[1][2], key, pct)} |"
        )
    for cat, title in CATEGORY_LABELS:
        left = (loaded[0][2].get("outcome_success_rate_by_category") or {}).get(cat)
        right = (loaded[1][2].get("outcome_success_rate_by_category") or {}).get(cat)
        md.append(f"| {title} | {_pct(left)} | {_pct(right)} |")
    md += ["", "## Paired cases", "", "| Case | Left | Right | Difference |", "|---|---|---|---|"]
    for case_id in sorted(set(left_map) | set(right_map)):
        a, b = left_map.get(case_id), right_map.get(case_id)
        if a is None or b is None:
            diff = "legacy/unavailable"
            skipped_legacy += 1
        elif a and b:
            both_success += 1
            ties += 1
            diff = "both success / tie"
        elif (not a) and (not b):
            both_fail += 1
            ties += 1
            diff = "both failure / tie"
        elif a:
            left_only += 1
            diff = "left only / loss"
        else:
            right_only += 1
            diff = "right only / win"
        md.append(f"| {case_id} | {a} | {b} | {diff} |")
        rows.append(
            {
                "case_id": case_id,
                labels[0]: a,
                labels[1]: b,
                "difference": diff,
            }
        )
    md += [
        "",
        f"- both success: {both_success}",
        f"- both failure: {both_fail}",
        f"- {labels[0]} only success: {left_only}",
        f"- {labels[1]} only success: {right_only}",
        f"- win / tie / loss for {labels[1]} vs {labels[0]}: {right_only} / {ties} / {left_only}",
        f"- legacy/unavailable pairs: {skipped_legacy}",
        "",
    ]
    comparison_md = output_dir / "comparison.md"
    comparison_csv = output_dir / "comparison.csv"
    comparison_md.write_text("\n".join(md), encoding="utf-8")
    with comparison_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["case_id", labels[0], labels[1], "difference"]
        )
        writer.writeheader()
        writer.writerows(rows)
    write_json(
        output_dir / "comparison.json",
        {
            "both_success": both_success,
            "both_failure": both_fail,
            "left_only": left_only,
            "right_only": right_only,
            "ties": ties,
            "win": right_only,
            "tie": ties,
            "loss": left_only,
            "legacy_unavailable": skipped_legacy,
            "labels": labels,
        },
    )
    return {"comparison_md": comparison_md, "comparison_csv": comparison_csv}


def resolve_run_id(run_id: str, results_root: Path | None = None) -> Path:
    root = results_root or DEFAULT_RESULTS_ROOT
    path = Path(run_id)
    if path.exists() and (path / "case_results.jsonl").exists():
        return path
    candidate = root / run_id
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Run not found: {run_id}")
