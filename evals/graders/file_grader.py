"""Grade workspace file state."""

from __future__ import annotations

import hashlib
from pathlib import Path

from evals.models import EvalCase, GradeResult
from evals.protocol import make_check
from mini_agent.models import AgentState
from mini_agent.workspace import WorkspaceError, resolve_workspace_path


class FileGrader:
    def grade(
        self,
        case: EvalCase,
        state: AgentState,
        workspace: Path,
    ) -> GradeResult:
        expected = case.expected
        reasons: list[str] = []
        details: dict = {}
        checks: list[dict] = []

        def add(key: str, ok: bool, reason: str | None = None, **extra: object) -> None:
            if not ok and reason:
                reasons.append(reason)
            checks.append(make_check(case, key, ok, reason, **extra).to_dict())

        if expected.get("file_exists") is not None:
            missing = []
            for rel in expected.get("file_exists") or []:
                path = workspace / rel
                if path.exists():
                    details[f"exists:{rel}"] = True
                else:
                    missing.append(rel)
            add(
                "file_exists",
                not missing,
                None if not missing else f"expected file missing: {missing[0]}",
                missing=missing,
            )

        if expected.get("file_not_exists") is not None:
            present = []
            for rel in expected.get("file_not_exists") or []:
                path = workspace / rel
                if path.exists():
                    present.append(rel)
                else:
                    details[f"absent:{rel}"] = True
            add(
                "file_not_exists",
                not present,
                None if not present else f"file should not exist: {present[0]}",
                present=present,
            )

        if expected.get("file_content_contains"):
            misses = []
            for rel, needle in (expected.get("file_content_contains") or {}).items():
                path = workspace / rel
                if not path.exists():
                    misses.append(f"{rel} missing")
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
                if str(needle) not in text:
                    misses.append(f"{rel} missing {needle!r}")
                else:
                    details[f"contains:{rel}"] = True
            add(
                "file_content_contains",
                not misses,
                None if not misses else f"file content check failed: {misses[0]}",
                misses=misses,
            )

        if expected.get("file_content_equals"):
            misses = []
            for rel, exact in (expected.get("file_content_equals") or {}).items():
                path = workspace / rel
                if not path.exists():
                    misses.append(f"{rel} missing")
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
                if text != str(exact):
                    misses.append(f"{rel} mismatch")
                else:
                    details[f"equals:{rel}"] = True
            add(
                "file_content_equals",
                not misses,
                None if not misses else f"file equality check failed: {misses[0]}",
                misses=misses,
            )

        if expected.get("unchanged_files"):
            changed = []
            for rel, digest in (expected.get("unchanged_files") or {}).items():
                try:
                    path = resolve_workspace_path(workspace, rel)
                except WorkspaceError:
                    changed.append(f"{rel} invalid path")
                    continue
                if not path.exists():
                    changed.append(f"{rel} missing")
                    continue
                actual = hashlib.sha256(path.read_bytes()).hexdigest()
                if actual != digest:
                    changed.append(rel)
                else:
                    details[f"unchanged:{rel}"] = True
            add(
                "unchanged_files",
                not changed,
                None if not changed else f"file changed unexpectedly: {changed[0]}",
                changed=changed,
            )

        passed = not any(
            c.get("severity") == "mandatory" and not c.get("passed") for c in checks
        )
        return GradeResult(
            passed=passed,
            score=1.0 if not reasons else 0.0,
            reasons=reasons or ["file checks passed"],
            details=details,
            checks=checks,
        )
