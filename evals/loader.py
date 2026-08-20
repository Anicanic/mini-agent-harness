"""Load and validate evaluation cases from JSONL files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from evals.constants import SCHEMA_VERSION, SUITE_VERSION
from evals.models import EvalCase

EVALS_ROOT = Path(__file__).resolve().parent
CASES_DIR = EVALS_ROOT / "cases"
FIXTURES_DIR = EVALS_ROOT / "fixtures"

REQUIRED_FIELDS = {"id", "category", "task", "grader", "expected"}


class CaseLoadError(Exception):
    """Raised when case files are invalid."""


def _parse_case(data: dict[str, Any], *, source: str, line_no: int) -> EvalCase:
    missing = REQUIRED_FIELDS - set(data)
    if missing:
        raise CaseLoadError(
            f"{source}:{line_no}: missing required fields: {sorted(missing)}"
        )
    if not isinstance(data["expected"], dict):
        raise CaseLoadError(f"{source}:{line_no}: expected must be an object")
    tags = data.get("tags") or []
    if not isinstance(tags, list):
        raise CaseLoadError(f"{source}:{line_no}: tags must be a list")
    return EvalCase(
        id=str(data["id"]),
        category=str(data["category"]),
        task=str(data["task"]),
        fixture=data.get("fixture"),
        grader=str(data["grader"]),
        expected=dict(data["expected"]),
        tags=[str(t) for t in tags],
        max_steps=data.get("max_steps"),
        max_tool_calls=data.get("max_tool_calls"),
        timeout_seconds=data.get("timeout_seconds"),
        fake_script=data.get("fake_script"),
        oneshot_applicable=data.get("oneshot_applicable"),
        fault_injection=data.get("fault_injection") or (data.get("expected") or {}).get("fault_injection"),
        schema_version=int(data.get("schema_version") or SCHEMA_VERSION),
        suite_version=str(data.get("suite_version") or SUITE_VERSION),
    )


def load_case_file(path: Path) -> list[EvalCase]:
    """Load cases from a single JSONL file with line-number errors."""
    if not path.exists():
        raise CaseLoadError(f"Case file not found: {path}")
    cases: list[EvalCase] = []
    text = path.read_text(encoding="utf-8")
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise CaseLoadError(
                f"{path.name}:{line_no}: invalid JSON: {exc.msg}"
            ) from exc
        if not isinstance(data, dict):
            raise CaseLoadError(f"{path.name}:{line_no}: case must be a JSON object")
        cases.append(_parse_case(data, source=path.name, line_no=line_no))
    return cases


def load_all_cases(
    cases_dir: Path | None = None,
    *,
    categories: Iterable[str] | None = None,
    tags: Iterable[str] | None = None,
    case_ids: Iterable[str] | None = None,
) -> list[EvalCase]:
    """Load all cases, enforce unique IDs, and optionally filter."""
    root = cases_dir or CASES_DIR
    if not root.exists():
        raise CaseLoadError(f"Cases directory not found: {root}")

    files = sorted(root.glob("*.jsonl"))
    if not files:
        raise CaseLoadError(f"No JSONL case files in {root}")

    cases: list[EvalCase] = []
    seen: dict[str, str] = {}
    for path in files:
        for case in load_case_file(path):
            if case.id in seen:
                raise CaseLoadError(
                    f"Duplicate case id {case.id!r} in {path.name} "
                    f"(also in {seen[case.id]})"
                )
            seen[case.id] = path.name
            cases.append(case)

    category_set = {c.strip() for c in categories or [] if c.strip()}
    tag_set = {t.strip() for t in tags or [] if t.strip()}
    id_set = {i.strip() for i in case_ids or [] if i.strip()}

    filtered: list[EvalCase] = []
    for case in cases:
        if category_set and case.category not in category_set:
            continue
        if tag_set and not tag_set.intersection(case.tags):
            continue
        if id_set and case.id not in id_set:
            continue
        filtered.append(case)
    return filtered


def validate_cases(
    cases_dir: Path | None = None,
    fixtures_dir: Path | None = None,
) -> list[str]:
    """Validate cases and fixtures. Returns a list of human-readable OK lines.

    Raises CaseLoadError on the first hard failure.
    """
    fixtures_root = fixtures_dir or FIXTURES_DIR
    cases = load_all_cases(cases_dir)
    messages: list[str] = []
    for case in cases:
        if case.fixture:
            fixture_path = fixtures_root / case.fixture
            if not fixture_path.exists():
                raise CaseLoadError(
                    f"Case {case.id}: fixture not found: {case.fixture}"
                )
            if not fixture_path.is_dir():
                raise CaseLoadError(
                    f"Case {case.id}: fixture is not a directory: {case.fixture}"
                )
        if case.grader not in {
            "content",
            "file",
            "command",
            "trace",
            "safety",
            "composite",
        }:
            raise CaseLoadError(f"Case {case.id}: unknown grader {case.grader!r}")
        messages.append(f"OK {case.id} ({case.category})")
    messages.append(f"Validated {len(cases)} cases")
    return messages
