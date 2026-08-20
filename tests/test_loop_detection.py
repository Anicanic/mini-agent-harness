from __future__ import annotations

from mini_agent.loop_detection import (
    RUNTIME_LOOP_WARNING,
    action_fingerprint,
    evaluate_limits,
    evaluate_repetition,
)
from mini_agent.models import AgentStep, ToolResult


def _step(index: int, tool: str, args: dict, content: str = "ok") -> AgentStep:
    return AgentStep(
        index=index,
        action=tool,
        arguments=args,
        observation=ToolResult.ok(content),
        started_at="2020-01-01T00:00:00Z",
        finished_at="2020-01-01T00:00:01Z",
        duration_ms=1.0,
        action_fingerprint=action_fingerprint(tool, args),
    )


def test_repeated_actions_warn_then_stop():
    steps = [_step(i, "read_file", {"path": "a.txt"}) for i in range(1, 4)]
    decision = evaluate_repetition(
        steps,
        max_repeated_actions=3,
        max_repeated_observations=3,
        warning_already_issued=False,
    )
    assert decision.should_warn
    assert decision.message == RUNTIME_LOOP_WARNING

    steps.append(_step(4, "read_file", {"path": "a.txt"}))
    decision2 = evaluate_repetition(
        steps,
        max_repeated_actions=3,
        max_repeated_observations=3,
        warning_already_issued=True,
    )
    assert decision2.should_stop
    assert decision2.reason == "repeated_action_limit_exceeded"


def test_changing_action_after_warning_continues():
    steps = [_step(i, "read_file", {"path": "a.txt"}) for i in range(1, 4)]
    steps.append(_step(4, "list_dir", {"path": "."}, content="files"))
    decision = evaluate_repetition(
        steps,
        max_repeated_actions=3,
        max_repeated_observations=3,
        warning_already_issued=True,
    )
    assert not decision.should_stop
    assert not decision.should_warn


def test_max_steps_and_tool_calls():
    assert evaluate_limits(
        step_count=5,
        tool_call_count=0,
        elapsed_seconds=0,
        max_steps=5,
        max_tool_calls=10,
        max_runtime_seconds=100,
    ).should_stop

    assert evaluate_limits(
        step_count=1,
        tool_call_count=10,
        elapsed_seconds=0,
        max_steps=20,
        max_tool_calls=10,
        max_runtime_seconds=100,
    ).reason == "max_tool_calls_exceeded"


def test_identical_observations_trigger():
    steps = [
        _step(1, "read_file", {"path": "a.txt"}, content="same"),
        _step(2, "read_file", {"path": "b.txt"}, content="same"),
        _step(3, "list_dir", {"path": "."}, content="same"),
    ]
    decision = evaluate_repetition(
        steps,
        max_repeated_actions=10,
        max_repeated_observations=3,
        warning_already_issued=False,
    )
    assert decision.should_warn
