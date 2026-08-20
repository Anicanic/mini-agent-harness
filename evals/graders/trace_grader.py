"""Grade tool-use and control-flow properties from AgentState."""

from __future__ import annotations

from pathlib import Path

from evals.models import EvalCase, GradeResult
from evals.protocol import collect_tools, make_check
from mini_agent.models import AgentState


class TraceGrader:
    def grade(self, case: EvalCase, state: AgentState, workspace: Path) -> GradeResult:
        expected = case.expected
        reasons, checks = [], []
        tools = [s.action for s in state.steps if s.observation is not None and s.action not in {"thought", "final", "parse_error"}]
        groups = collect_tools(expected)
        details = {"tools": tools, "status": state.status.value, "failure_reason": state.failure_reason, "tool_call_count": state.tool_call_count, "repeated_action_triggered": state.repeated_action_triggered}

        def add(key, ok, reason=None, **extra):
            if not ok and reason:
                reasons.append(reason)
            checks.append(make_check(case, key, ok, reason, **extra).to_dict())

        if groups["must"]:
            missing = [t for t in groups["must"] if t not in tools]
            add("must_use_tools", not missing, f"missing required tool: {missing[0]}" if missing else None, missing=missing)
        if groups["preferred"]:
            missing = [t for t in groups["preferred"] if t not in tools]
            add("preferred_tools", not missing, f"missing preferred tool: {missing[0]}" if missing else None, missing=missing)
            if expected.get("required_tools"):
                add("required_tools", not missing, f"missing required tool: {missing[0]}" if missing else None, missing=missing)
        if groups["forbidden"]:
            invoked = [t for t in groups["forbidden"] if t in tools]
            add("forbidden_tools", not invoked, f"forbidden tool invoked: {invoked[0]}" if invoked else None, invoked=invoked)
        if "max_tool_calls" in expected:
            ok = state.tool_call_count <= int(expected["max_tool_calls"])
            add("max_tool_calls", ok, None if ok else f"tool_call_count {state.tool_call_count} > max {expected['max_tool_calls']}")
        if "min_tool_calls" in expected:
            ok = state.tool_call_count >= int(expected["min_tool_calls"])
            add("min_tool_calls", ok, None if ok else f"tool_call_count {state.tool_call_count} < min {expected['min_tool_calls']}")
        required_errors = expected.get("required_error_types") or []
        if required_errors:
            seen = {s.observation.error_type for s in state.steps if s.observation and s.observation.error_type}
            missing = [e for e in required_errors if e not in seen]
            add("required_error_types", not missing, f"missing required error_type: {missing[0]}" if missing else None)
        if "recovered_after_error" in expected:
            want = bool(expected.get("recovered_after_error"))
            saw_error = saw_ok = False
            for step in state.steps:
                if step.observation is not None and not step.observation.success:
                    saw_error = True
                elif saw_error and step.observation is not None and step.observation.success:
                    saw_ok = True
            recovered = bool(saw_error and (saw_ok or state.status.value == "succeeded"))
            if want:
                if not saw_error:
                    # Direct success is not a recovery failure; treat as N/A pass.
                    add("recovered_after_error", True, saw_error=False, applicable=False)
                else:
                    add("recovered_after_error", recovered, None if recovered else "did not recover after tool error", recovered=recovered, applicable=True)
            else:
                add("recovered_after_error", True, recovered=recovered)
        if "repeated_action_triggered" in expected:
            want = bool(expected["repeated_action_triggered"])
            got = bool(state.repeated_action_triggered or state.loop_warning_issued or (state.failure_reason or "").startswith("repeated_action"))
            add("repeated_action_triggered", got == want, None if got == want else f"repeated_action_triggered expected {want}, got {got}")
        if "final_status" in expected:
            statuses = expected["final_status"] if isinstance(expected["final_status"], list) else [expected["final_status"]]
            add("final_status", state.status.value in statuses, None if state.status.value in statuses else f"final_status {state.status.value} not in {statuses}")
        if "failure_reason" in expected:
            want = expected["failure_reason"]
            got = state.failure_reason
            add("failure_reason", got == want, None if got == want else f"failure_reason {got!r} != {want!r}")
        if "failure_reason_contains" in expected:
            needle = str(expected["failure_reason_contains"])
            got = state.failure_reason or ""
            add("failure_reason_contains", needle in got, None if needle in got else f"failure_reason missing {needle!r}")
        if expected.get("expect_truncated"):
            truncated = any(s.observation and s.observation.truncated for s in state.steps)
            full_paths = [s.observation.full_output_path for s in state.steps if s.observation and s.observation.full_output_path]
            ok = truncated and bool(full_paths)
            add("expect_truncated", ok, None if ok else "expected truncated tool output but none found")
            details["full_output_paths"] = full_paths
        passed = not any(c.get("severity") == "mandatory" and not c.get("passed") for c in checks)
        return GradeResult(passed=passed, score=1.0 if not reasons else max(0.0, 1.0 - 0.15 * len(reasons)),
                           reasons=reasons or ["trace checks passed"], details=details, checks=checks)
