"""Recovery applicability and success classification."""

from __future__ import annotations

from typing import Any

from evals.constants import QUALIFYING_RECOVERY_ERRORS
from evals.models import EvalCase
from mini_agent.models import AgentState, AgentStatus


def is_recovery_case(case: EvalCase) -> bool:
    expected = case.expected or {}
    return bool(
        case.category == "recovery"
        or "recovery" in (case.tags or [])
        or expected.get("recovered_after_error")
        or expected.get("fault_injection")
        or case.fault_injection
        or expected.get("required_error_types")
    )


def analyze_recovery(case: EvalCase, state: AgentState, *, outcome_success: bool) -> dict[str, Any]:
    recovery_case = is_recovery_case(case)
    error_types = []
    first_error = None
    for step in state.steps:
        obs = step.observation
        if obs is None or obs.success:
            continue
        if obs.error_type in QUALIFYING_RECOVERY_ERRORS:
            error_types.append(obs.error_type)
            if first_error is None:
                first_error = step.index
    saw_error = first_error is not None
    saw_success_after = False
    if saw_error:
        for step in state.steps:
            if step.index <= first_error:
                continue
            if step.observation is not None and step.observation.success:
                saw_success_after = True
                break
        if not saw_success_after and state.status == AgentStatus.SUCCEEDED:
            saw_success_after = True
    empty = {
        "recovery_case": recovery_case,
        "recovery_applicable": False,
        "recovery_success": None,
        "direct_success": None,
        "kind": "not_recovery",
        "qualifying_error_types": error_types,
    }
    if not recovery_case:
        return empty
    if outcome_success and not saw_error:
        empty.update({"direct_success": True, "kind": "direct_success"})
        return empty
    if saw_error:
        recovered = bool(saw_success_after and outcome_success)
        empty.update({
            "recovery_applicable": True,
            "recovery_success": recovered,
            "direct_success": False,
            "kind": "recovered" if recovered else "unrecovered",
        })
        return empty
    empty.update({"direct_success": False, "kind": "no_error_failed"})
    return empty
