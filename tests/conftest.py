from __future__ import annotations

import json
from pathlib import Path

import pytest

from mini_agent.config import AgentConfig, AppConfig, LLMConfig


@pytest.fixture
def tmp_workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "README.md").write_text("# hello\n", encoding="utf-8")
    nested = ws / "nested"
    nested.mkdir()
    (nested / "note.txt").write_text("nested ok\n", encoding="utf-8")
    return ws


@pytest.fixture
def tools_config(tmp_path: Path) -> Path:
    src = Path(__file__).resolve().parents[1] / "tools.json"
    dest = tmp_path / "tools.json"
    dest.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    return dest


@pytest.fixture
def app_config(tmp_workspace: Path, tools_config: Path, tmp_path: Path) -> AppConfig:
    trace_dir = tmp_path / "traces"
    trace_dir.mkdir()
    return AppConfig(
        llm=LLMConfig(
            base_url="http://example.invalid/v1/chat/completions",
            model="fake-model",
            max_retries=2,
            retry_backoff_seconds=0.01,
            connect_timeout=0.5,
            request_timeout=0.5,
        ),
        agent=AgentConfig(
            max_steps=8,
            max_tool_calls=10,
            max_repeated_actions=3,
            max_repeated_observations=3,
            max_runtime_seconds=30,
            max_tool_output_chars=100,
            workspace_root=str(tmp_workspace),
            trace_dir=str(trace_dir),
            shell_timeout=2.0,
            allow_shell_string=True,
            max_parse_retries=1,
            tools_config_path=str(tools_config),
        ),
    )


class ScriptedLLM:
    """Deterministic fake LLM that returns scripted outputs."""

    def __init__(self, scripts: list[str]):
        self.scripts = list(scripts)
        self.calls = 0
        self.messages_history: list[list[dict]] = []

    def chat(self, messages: list[dict]) -> str:
        self.messages_history.append(json.loads(json.dumps(messages)))
        if self.calls >= len(self.scripts):
            raise RuntimeError("ScriptedLLM ran out of responses")
        out = self.scripts[self.calls]
        self.calls += 1
        return out
