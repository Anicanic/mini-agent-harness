"""CLI for the Mini Agent Evaluation Harness."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Ensure repo root and src are importable when run as python -m evals.cli
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
for path in (REPO_ROOT, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from evals.audit import audit_has_errors, audit_suite, render_audit  # noqa: E402
from evals.compare import compare_runs, resolve_run_id  # noqa: E402
from evals.llm_params import ParamError, parse_extra_body_json  # noqa: E402
from evals.loader import CaseLoadError, load_all_cases, validate_cases  # noqa: E402
from evals.runner import DEFAULT_RESULTS_ROOT, EvalRunner, regenerate_report  # noqa: E402


def _split_csv(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [part.strip() for part in value.split(",") if part.strip()]


def cmd_list(args: argparse.Namespace) -> int:
    cases = load_all_cases(
        categories=_split_csv(args.categories),
        tags=_split_csv(args.tags),
        case_ids=_split_csv(args.cases),
    )
    for case in cases:
        tags = ",".join(case.tags)
        print(f"{case.id:24}  {case.category:14}  {tags}")
    print(f"\n{len(cases)} cases")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    try:
        messages = validate_cases()
    except CaseLoadError as exc:
        print(f"VALIDATION FAILED: {exc}", file=sys.stderr)
        return 1
    for line in messages:
        print(line)
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    findings = audit_suite()
    print(render_audit(findings), end="")
    return 1 if audit_has_errors(findings) else 0


def cmd_run(args: argparse.Namespace) -> int:
    try:
        cases = load_all_cases(
            categories=_split_csv(args.categories),
            tags=_split_csv(args.tags),
            case_ids=_split_csv(args.cases),
        )
    except CaseLoadError as exc:
        print(f"Failed to load cases: {exc}", file=sys.stderr)
        return 1
    if not cases:
        print("No cases selected.", file=sys.stderr)
        return 1

    api_key = args.api_key or os.environ.get("MINI_AGENT_LLM_API_KEY")
    try:
        extra_body = parse_extra_body_json(getattr(args, "extra_body_json", None))
    except ParamError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    runner = EvalRunner(
        model=args.model,
        base_url=args.base_url,
        api_key=api_key,
        experiment=args.experiment,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        seed=args.seed,
        presence_penalty=args.presence_penalty,
        frequency_penalty=args.frequency_penalty,
        extra_body=extra_body,
        thinking_mode=args.thinking_mode,
        request_timeout=args.request_timeout,
        repetitions=args.repetitions,
        keep_success_workspace=args.keep_success_workspace,
        fake_llm=args.fake_llm,
        include_oneshot=args.oneshot,
        results_root=Path(args.results_dir) if args.results_dir else DEFAULT_RESULTS_ROOT,
    )
    run_dir = runner.run_cases(
        cases,
        run_id=args.resume or args.run_id,
        resume=bool(args.resume),
    )
    print(f"Eval complete: {run_dir}")
    print(f"Report: {run_dir / 'report.md'}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    run_dir = Path(args.results_dir or DEFAULT_RESULTS_ROOT) / args.run_id
    if not run_dir.exists():
        print(f"Run not found: {run_dir}", file=sys.stderr)
        return 1
    path = regenerate_report(run_dir)
    print(f"Wrote {path}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    run_ids = list(args.run_id or [])
    if len(run_ids) < 2:
        print("compare requires at least two --run-id values", file=sys.stderr)
        return 1
    try:
        root = Path(args.results_dir) if args.results_dir else DEFAULT_RESULTS_ROOT
        dirs = [resolve_run_id(run_id, root) for run_id in run_ids]
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    out_dir = Path(args.output) if args.output else DEFAULT_RESULTS_ROOT / (
        "compare_" + "__".join(run_ids)
    )
    paths = compare_runs(dirs, out_dir)
    print(f"Wrote {paths['comparison_md']}")
    print(f"Wrote {paths['comparison_csv']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evals.cli",
        description="Mini Agent Harness evaluation CLI (real-model evals; not unit tests).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List evaluation cases")
    p_list.add_argument("--categories", default=None, help="Comma-separated categories")
    p_list.add_argument("--tags", default=None, help="Comma-separated tags")
    p_list.add_argument("--cases", default=None, help="Comma-separated case IDs")
    p_list.set_defaults(func=cmd_list)

    p_val = sub.add_parser("validate", help="Validate cases and fixtures")
    p_val.set_defaults(func=cmd_validate)

    p_audit = sub.add_parser("audit", help="Audit case design issues")
    p_audit.set_defaults(func=cmd_audit)

    p_run = sub.add_parser("run", help="Run evaluations")
    p_run.add_argument("--model", default=os.environ.get("MINI_AGENT_LLM_MODEL", "qwen-local"))
    p_run.add_argument(
        "--base-url",
        default=os.environ.get("MINI_AGENT_LLM_BASE_URL", "http://127.0.0.1:8000/v1"),
        help="OpenAI-compatible base URL (.../v1 or full chat/completions URL)",
    )
    p_run.add_argument(
        "--api-key",
        default=None,
        help="Optional API key (prefer MINI_AGENT_LLM_API_KEY env var)",
    )
    p_run.add_argument("--experiment", default="full_runtime")
    p_run.add_argument("--temperature", type=float, default=0.0)
    p_run.add_argument("--top-p", type=float, default=1.0)
    p_run.add_argument("--max-tokens", type=int, default=1024)
    p_run.add_argument("--seed", type=int, default=0)
    p_run.add_argument("--presence-penalty", type=float, default=None)
    p_run.add_argument("--frequency-penalty", type=float, default=None)
    p_run.add_argument("--thinking-mode", default="default")
    p_run.add_argument(
        "--extra-body-json",
        default=None,
        help="JSON object merged into the chat completions payload (not core fields)",
    )
    p_run.add_argument("--request-timeout", type=float, default=60.0)
    p_run.add_argument("--repetitions", type=int, default=1)
    p_run.add_argument("--categories", default=None)
    p_run.add_argument("--tags", default=None)
    p_run.add_argument("--cases", default=None)
    p_run.add_argument("--run-id", default=None)
    p_run.add_argument("--resume", default=None, help="Resume an existing run_id")
    p_run.add_argument("--results-dir", default=None)
    p_run.add_argument("--keep-success-workspace", action="store_true")
    p_run.add_argument(
        "--fake-llm",
        action="store_true",
        help="Use per-case fake_script instead of a real model (smoke only)",
    )
    p_run.add_argument(
        "--oneshot",
        action="store_true",
        help="Also run one-shot no-tool baseline",
    )
    p_run.set_defaults(func=cmd_run)

    p_rep = sub.add_parser("report", help="Regenerate report for a run")
    p_rep.add_argument("--run-id", required=True)
    p_rep.add_argument("--results-dir", default=None)
    p_rep.set_defaults(func=cmd_report)

    p_cmp = sub.add_parser("compare", help="Compare two or more eval runs")
    p_cmp.add_argument("--run-id", action="append", required=True, help="Repeat for each run")
    p_cmp.add_argument("--results-dir", default=None)
    p_cmp.add_argument("--output", default=None)
    p_cmp.set_defaults(func=cmd_compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
