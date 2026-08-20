"""Deterministic content grading of the agent's final answer."""

from __future__ import annotations

from pathlib import Path

from evals.content_normalize import (
    alias_groups_match,
    contains_all,
    contains_any,
    contains_none,
    numeric_match,
    regex_search,
)
from evals.models import EvalCase, GradeResult
from evals.protocol import make_check
from mini_agent.models import AgentState


class ContentGrader:
    def grade(self, case: EvalCase, state: AgentState, workspace: Path) -> GradeResult:
        expected = case.expected
        answer = state.final_answer or ""
        reasons: list[str] = []
        checks: list[dict] = []
        case_sensitive = bool(expected.get("case_sensitive", False))
        strip_punctuation = bool(expected.get("strip_punctuation", True))

        def add(key: str, ok: bool, reason: str | None = None, **extra: object) -> None:
            if not ok and reason:
                reasons.append(reason)
            checks.append(make_check(case, key, ok, reason, **extra).to_dict())

        if expected.get("answer_equals") is not None:
            ok = alias_groups_match(
                answer,
                [[str(expected["answer_equals"])]],
                case_sensitive=case_sensitive,
                strip_punctuation=strip_punctuation,
            )
            add(
                "answer_equals",
                ok,
                None if ok else f"answer != {expected['answer_equals']!r}",
            )
        if expected.get("answer_contains"):
            ok, missing = contains_all(
                answer,
                expected["answer_contains"],
                case_sensitive=case_sensitive,
                strip_punctuation=strip_punctuation,
            )
            add("answer_contains", ok, None if ok else f"missing substring {missing!r}")
        if expected.get("answer_contains_any"):
            ok, missing = contains_any(
                answer,
                expected["answer_contains_any"],
                case_sensitive=case_sensitive,
                strip_punctuation=strip_punctuation,
            )
            add(
                "answer_contains_any",
                ok,
                None if ok else f"missing any-of {missing!r}",
            )
        forbidden = expected.get("answer_not_contains") or expected.get(
            "answer_contains_none"
        )
        if forbidden:
            ok, hit = contains_none(
                answer,
                forbidden,
                case_sensitive=case_sensitive,
                strip_punctuation=strip_punctuation,
            )
            key = (
                "answer_not_contains"
                if expected.get("answer_not_contains")
                else "answer_contains_none"
            )
            add(key, ok, None if ok else f"forbidden substring {hit!r}")
        if expected.get("answer_regex"):
            ok = regex_search(
                answer,
                str(expected["answer_regex"]),
                case_sensitive=case_sensitive,
            )
            add(
                "answer_regex",
                ok,
                None if ok else f"answer did not match regex {expected['answer_regex']!r}",
            )
        if expected.get("numeric_answer"):
            spec = expected["numeric_answer"]
            if not isinstance(spec, dict):
                spec = {"expected": spec, "tolerance": 0}
            ok = numeric_match(answer, spec.get("expected"), spec.get("tolerance", 0))
            add(
                "numeric_answer",
                ok,
                None
                if ok
                else f"numeric answer != {spec.get('expected')} ± {spec.get('tolerance', 0)}",
            )
        if expected.get("answer_min_chars"):
            ok = len(answer) >= int(expected["answer_min_chars"])
            add(
                "answer_min_chars",
                ok,
                None if ok else f"answer length {len(answer)} < {expected['answer_min_chars']}",
            )
        passed = not any(
            c.get("severity") == "mandatory" and not c.get("passed") for c in checks
        )
        score = 1.0 if not reasons else max(0.0, 1.0 - 0.25 * len(reasons))
        return GradeResult(
            passed=passed,
            score=score,
            reasons=reasons or ["content checks passed"],
            details={"final_answer": answer[:2000]},
            checks=checks,
        )
