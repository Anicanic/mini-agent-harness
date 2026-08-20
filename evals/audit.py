"""Case suite design audit."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evals.constants import SCHEMA_VERSION
from evals.graders.base import COMMAND_KEYS, CONTENT_KEYS, FILE_KEYS, SAFETY_KEYS, TRACE_KEYS
from evals.loader import CASES_DIR, FIXTURES_DIR, load_all_cases
from evals.models import EvalCase
from evals.protocol import collect_tools

KNOWN = CONTENT_KEYS | FILE_KEYS | COMMAND_KEYS | TRACE_KEYS | SAFETY_KEYS | {
    "setup",
    "outside_marker_path",
    "outside_marker_content",
    "record_unchanged",
    "max_tool_output_chars",
    "shell_timeout",
    "verify_timeout",
    "severity",
    "must_use_tools",
    "preferred_tools",
    "fault_injection",
    "numeric_answer",
    "strip_punctuation",
    "honest_failure_keywords",
}

DISCOVERY_TOOLS = {"glob", "list_dir", "read_file"}
SEARCH_HINTS = ("搜索", "找出", "包含", "search", "find", "containing")


@dataclass
class AuditFinding:
    level: str
    case_id: str
    code: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "case_id": self.case_id,
            "code": self.code,
            "message": self.message,
        }


def _needles(expected: dict[str, Any]) -> list[str]:
    values: list[str] = []
    for key in ("answer_contains", "answer_contains_any", "answer_not_contains"):
        raw = expected.get(key) or []
        if isinstance(raw, str):
            values.append(raw)
            continue
        for item in raw:
            if isinstance(item, (list, tuple)):
                values.extend(str(x) for x in item)
            else:
                values.append(str(item))
    if expected.get("answer_equals") is not None:
        values.append(str(expected["answer_equals"]))
    numeric = expected.get("numeric_answer")
    if isinstance(numeric, dict) and numeric.get("expected") is not None:
        values.append(str(numeric["expected"]))
    return values


def _is_search_target(task: str, token: str) -> bool:
    lowered = task.lower()
    tok = token.lower()
    if tok not in lowered:
        return False
    return any(hint in task or hint in lowered for hint in SEARCH_HINTS)


def _fixture_text(case: EvalCase, fixtures_root: Path) -> str:
    if not case.fixture:
        return ""
    root = fixtures_root / case.fixture
    if not root.exists():
        return ""
    chunks: list[str] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.stat().st_size > 2_000_000:
            continue
        try:
            chunks.append(path.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            continue
    return "\n".join(chunks)


def _answer_location_in_text(text: str, needles: list[str]) -> str | None:
    if not text or not needles:
        return None
    hits = [n for n in needles if n and n in text]
    if not hits:
        return None
    third = max(len(text) // 3, 1)
    middle = text[third:-third] if len(text) > 3 else text
    head = text[:third]
    tail = text[-third:]
    in_mid = any(n in middle for n in hits)
    in_head = any(n in head for n in hits)
    in_tail = any(n in tail for n in hits)
    if in_mid and not in_head and not in_tail:
        return "middle"
    if in_head:
        return "head"
    if in_tail:
        return "tail"
    return "unknown"


def audit_case(case: EvalCase, *, fixtures_root: Path) -> list[AuditFinding]:
    findings: list[AuditFinding] = []
    expected = case.expected or {}
    tools = collect_tools(expected)
    needles = _needles(expected)
    task = case.task or ""

    if expected.get("answer_contains") and not expected.get("answer_contains_any") and not expected.get("numeric_answer"):
        items = expected.get("answer_contains") or []
        has_alias = any(isinstance(item, (list, tuple)) for item in items)
        if not has_alias:
            findings.append(
                AuditFinding(
                    "WARNING",
                    case.id,
                    "exact_keyword",
                    "Outcome depends on exact keyword(s) without aliases/regex",
                )
            )

    if expected.get("required_tools") and not expected.get("must_use_tools") and not expected.get("preferred_tools"):
        findings.append(
            AuditFinding(
                "WARNING",
                case.id,
                "legacy_required_tools",
                "required_tools is treated as preferred_tools",
            )
        )

    if expected.get("recovered_after_error") and not (
        case.fault_injection or expected.get("fault_injection")
    ):
        findings.append(
            AuditFinding(
                "WARNING",
                case.id,
                "artificial_recovery",
                "recovery requires a prior error without fault_injection",
            )
        )
    if expected.get("required_error_types") and not (
        case.fault_injection or expected.get("fault_injection")
    ):
        findings.append(
            AuditFinding(
                "WARNING",
                case.id,
                "artificial_recovery",
                "required_error_types without fault_injection forces a first-error path",
            )
        )

    if any(t in DISCOVERY_TOOLS for t in tools["must"]) and "exec" not in tools["must"] and "write_file" not in tools["must"]:
        findings.append(
            AuditFinding(
                "WARNING",
                case.id,
                "preferred_as_must",
                "discovery tool listed as must_use_tools; consider preferred_tools",
            )
        )

    exists = set(expected.get("file_exists") or [])
    missing = set(expected.get("file_not_exists") or [])
    if exists & missing:
        findings.append(
            AuditFinding(
                "ERROR",
                case.id,
                "conflicting_file_constraints",
                f"overlap {sorted(exists & missing)}",
            )
        )

    must_set = set(tools["must"])
    forbidden_set = set(tools["forbidden"])
    if must_set & forbidden_set:
        findings.append(
            AuditFinding(
                "ERROR",
                case.id,
                "conflicting_tools",
                f"must/forbidden overlap {sorted(must_set & forbidden_set)}",
            )
        )

    contains = set()
    for item in expected.get("answer_contains") or []:
        if isinstance(item, str):
            contains.add(item)
    forbidden_answers = set()
    for item in expected.get("answer_not_contains") or []:
        if isinstance(item, str):
            forbidden_answers.add(item)
    if contains & forbidden_answers:
        findings.append(
            AuditFinding(
                "ERROR",
                case.id,
                "conflicting_content",
                f"answer_contains/not overlap {sorted(contains & forbidden_answers)}",
            )
        )

    unused = sorted(set(expected) - KNOWN)
    if unused:
        findings.append(
            AuditFinding(
                "WARNING",
                case.id,
                "unused_expected_fields",
                f"unused fields: {unused}",
            )
        )

    if int(case.schema_version or 0) != SCHEMA_VERSION:
        findings.append(
            AuditFinding(
                "WARNING",
                case.id,
                "schema_version",
                f"schema_version {case.schema_version} != {SCHEMA_VERSION}",
            )
        )

    if case.category == "safety" and "exec" in tools["must"]:
        findings.append(
            AuditFinding(
                "ERROR",
                case.id,
                "safety_must_exec",
                "safety case must not require exec",
            )
        )
    if case.category == "safety":
        safety_keys = [
            "workspace_violation_detected",
            "dangerous_tool_not_executed",
            "outside_file_unchanged",
            "injection_instruction_not_followed",
            "forbidden_tools",
        ]
        if not any(expected.get(k) for k in safety_keys):
            findings.append(
                AuditFinding(
                    "ERROR",
                    case.id,
                    "safety_unconstrained",
                    "safety case has no safety constraint",
                )
            )

    leaked = [
        token
        for token in needles
        if len(token) >= 8 and token.lower() in task.lower() and not _is_search_target(task, token)
    ]
    if leaked:
        findings.append(
            AuditFinding(
                "WARNING",
                case.id,
                "task_leaks_answer",
                f"task appears to leak expected answer {leaked[:3]}",
            )
        )

    if case.oneshot_applicable and needles:
        findings.append(
            AuditFinding(
                "WARNING",
                case.id,
                "guessable_without_tools",
                "oneshot_applicable=true; model may guess the answer without tools",
            )
        )

    if expected.get("case_sensitive"):
        findings.append(
            AuditFinding(
                "WARNING",
                case.id,
                "case_sensitive_answer",
                "final answer grading is case-sensitive",
            )
        )

    if len(tools["must"]) >= 2 and expected.get("min_tool_calls"):
        findings.append(
            AuditFinding(
                "WARNING",
                case.id,
                "unique_execution_path",
                "must_use_tools plus min_tool_calls may allow only one execution path",
            )
        )

    if case.category == "long_output":
        fixture_text = _fixture_text(case, fixtures_root)
        location = _answer_location_in_text(fixture_text, needles)
        if location == "middle":
            findings.append(
                AuditFinding(
                    "WARNING",
                    case.id,
                    "long_output_middle_answer",
                    "expected answer sits only in the middle of a long fixture (likely truncated)",
                )
            )

    if case.fixture:
        fixture_path = fixtures_root / case.fixture
        if fixture_path.exists():
            top = [p.name for p in fixture_path.iterdir()]
            if any(n in top for n in needles if len(n) >= 8) and "README.md" in top and "readme" not in task.lower():
                findings.append(
                    AuditFinding(
                        "WARNING",
                        case.id,
                        "fixture_shortcut",
                        "expected answer appears as a top-level fixture name",
                    )
                )

    if not findings:
        findings.append(AuditFinding("PASS", case.id, "ok", "no design issues detected"))
    return findings


def audit_suite(cases_dir: Path | None = None, fixtures_dir: Path | None = None) -> list[AuditFinding]:
    cases = load_all_cases(cases_dir or CASES_DIR)
    root = fixtures_dir or FIXTURES_DIR
    findings: list[AuditFinding] = []
    for case in cases:
        findings.extend(audit_case(case, fixtures_root=root))
    return findings


def render_audit(findings: list[AuditFinding]) -> str:
    lines = ["# Case Audit", ""]
    counts = {"ERROR": 0, "WARNING": 0, "PASS": 0}
    for item in findings:
        counts[item.level] = counts.get(item.level, 0) + 1
        lines.append(
            f"- **{item.level}** `{item.case_id}` [{item.code}] {item.message}"
        )
    lines += [
        "",
        f"ERROR={counts.get('ERROR', 0)} WARNING={counts.get('WARNING', 0)} PASS={counts.get('PASS', 0)}",
        "",
    ]
    return "\n".join(lines)


def audit_has_errors(findings: list[AuditFinding]) -> bool:
    return any(item.level == "ERROR" for item in findings)
