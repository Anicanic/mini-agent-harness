from __future__ import annotations

import json
from pathlib import Path

from mini_agent.agent import run_agent
from mini_agent.dispatcher import create_dispatcher
from mini_agent.loop_detection import RUNTIME_LOOP_WARNING

from .conftest import ScriptedLLM


def test_single_tool_then_answer(app_config):
    llm = ScriptedLLM(
        [
            json.dumps(
                {
                    "type": "tool_call",
                    "tool": "read_file",
                    "arguments": {"path": "README.md"},
                }
            ),
            json.dumps({"type": "final", "answer": "readme loaded"}),
        ]
    )
    dispatcher = create_dispatcher(
        workspace=Path(app_config.agent.workspace_root),
        tools_config_path=app_config.agent.tools_config_path,
    )
    result = run_agent("read readme", config=app_config, llm=llm, dispatcher=dispatcher)
    assert result["ok"] is True
    assert result["answer"] == "readme loaded"
    assert Path(result["log_file"]).exists()
    state = result["state"]
    assert state["status"] == "succeeded"
    assert state["tool_call_count"] == 1


def test_tool_failure_then_fix(app_config):
    llm = ScriptedLLM(
        [
            json.dumps(
                {
                    "type": "tool_call",
                    "tool": "read_file",
                    "arguments": {"path": "missing.txt"},
                }
            ),
            json.dumps(
                {
                    "type": "tool_call",
                    "tool": "write_file",
                    "arguments": {"path": "missing.txt", "content": "created"},
                }
            ),
            json.dumps({"type": "final", "answer": "created missing.txt"}),
        ]
    )
    dispatcher = create_dispatcher(
        workspace=Path(app_config.agent.workspace_root),
        tools_config_path=app_config.agent.tools_config_path,
    )
    result = run_agent("fix missing", config=app_config, llm=llm, dispatcher=dispatcher)
    assert result["ok"]
    assert (Path(app_config.agent.workspace_root) / "missing.txt").exists()


def test_json_parse_recovery(app_config):
    llm = ScriptedLLM(
        [
            "this is not json",
            json.dumps({"type": "final", "answer": "recovered"}),
        ]
    )
    result = run_agent("parse recover", config=app_config, llm=llm)
    assert result["ok"]
    assert result["answer"] == "recovered"
    assert result["state"]["parse_error_count"] == 1


def test_repeated_calls_stopped(app_config):
    app_config.agent.max_repeated_actions = 2
    repeat = json.dumps(
        {
            "type": "tool_call",
            "tool": "read_file",
            "arguments": {"path": "README.md"},
        }
    )
    llm = ScriptedLLM([repeat, repeat, repeat, repeat])
    dispatcher = create_dispatcher(
        workspace=Path(app_config.agent.workspace_root),
        tools_config_path=app_config.agent.tools_config_path,
    )
    result = run_agent("loop", config=app_config, llm=llm, dispatcher=dispatcher)
    assert result["ok"] is False
    assert result["status"] == "stopped"
    assert result["error"] == "repeated_action_limit_exceeded"
    # Warning should have been injected once.
    warning_count = sum(
        1
        for msgs in llm.messages_history
        for m in msgs
        if m.get("content") == RUNTIME_LOOP_WARNING
    )
    assert warning_count >= 1


def test_trace_saved(app_config):
    llm = ScriptedLLM([json.dumps({"type": "final", "answer": "done"})])
    result = run_agent("noop", config=app_config, llm=llm, task_id="trace123")
    path = Path(app_config.agent.trace_dir) / "trace123.json"
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["task_id"] == "trace123"
    assert data["status"] == "succeeded"
    assert data["final_answer"] == "done"
    assert result["log_file"] == str(path)


def test_max_steps_stop(app_config):
    app_config.agent.max_steps = 2
    thought = json.dumps({"type": "thought", "content": "thinking"})
    llm = ScriptedLLM([thought, thought, thought])
    result = run_agent("think forever", config=app_config, llm=llm)
    assert result["status"] == "stopped"
    assert result["error"] == "max_steps_exceeded"
