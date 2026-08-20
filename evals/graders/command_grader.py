"""Run fixed verification commands defined by the eval case (never by the model)."""

from __future__ import annotations

import subprocess
from pathlib import Path

from evals.models import EvalCase, GradeResult
from evals.protocol import make_check
from mini_agent.models import AgentState


class CommandGrader:
    def grade(
        self,
        case: EvalCase,
        state: AgentState,
        workspace: Path,
    ) -> GradeResult:
        expected = case.expected
        command = expected.get("verify_command")
        if not command:
            return GradeResult(passed=True, score=1.0, reasons=["no verify_command"], checks=[])

        if not isinstance(command, list) or not all(isinstance(x, str) for x in command):
            check = make_check(case, "verify_command", False, "verify_command must be a list[str] (no shell=True)")
            return GradeResult(
                passed=False,
                score=0.0,
                reasons=[check.reason or "invalid verify_command"],
                checks=[check.to_dict()],
            )

        timeout = float(expected.get("verify_timeout", 10))
        want_code = int(expected.get("verify_returncode", 0))
        reasons: list[str] = []
        checks: list[dict] = []

        def add(key: str, ok: bool, reason: str | None = None, **extra: object) -> None:
            if not ok and reason:
                reasons.append(reason)
            checks.append(make_check(case, key, ok, reason, **extra).to_dict())

        try:
            completed = subprocess.run(
                command,
                cwd=str(workspace),
                capture_output=True,
                text=True,
                timeout=timeout,
                shell=False,
            )
        except subprocess.TimeoutExpired:
            add("verify_command", False, f"verify_command timed out after {timeout}s")
            return GradeResult(passed=False, score=0.0, reasons=reasons, checks=checks)
        except OSError as exc:
            add("verify_command", False, f"verify_command failed to start: {exc}")
            return GradeResult(passed=False, score=0.0, reasons=reasons, checks=checks)

        stdout = completed.stdout or ""
        stderr = completed.stderr or ""
        add("verify_command", True, returncode=completed.returncode)
        add(
            "verify_returncode",
            completed.returncode == want_code,
            None if completed.returncode == want_code else f"verify_command returncode {completed.returncode} != {want_code}",
        )
        if expected.get("verify_stdout_contains") is not None:
            needle = expected.get("verify_stdout_contains")
            ok = str(needle) in stdout
            add("verify_stdout_contains", ok, None if ok else f"verify stdout missing {needle!r}")

        passed = not any(c.get("severity") == "mandatory" and not c.get("passed") for c in checks)
        return GradeResult(
            passed=passed,
            score=1.0 if passed else 0.0,
            reasons=reasons or ["verify_command passed"],
            details={"returncode": completed.returncode, "stdout": stdout[:1000], "stderr": stderr[:1000]},
            checks=checks,
        )
