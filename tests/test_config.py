from __future__ import annotations

import pytest

from mini_agent.config import ConfigError, load_config


def test_load_config_defaults(monkeypatch):
    for key in list(__import__("os").environ):
        if key.startswith("MINI_AGENT_"):
            monkeypatch.delenv(key, raising=False)

    cfg = load_config()
    assert cfg.llm.model
    assert cfg.llm.base_url
    assert cfg.agent.max_steps >= 1
    assert cfg.agent.workspace_root


def test_env_overrides(monkeypatch, tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("MINI_AGENT_LLM_MODEL", "unit-model")
    monkeypatch.setenv("MINI_AGENT_LLM_BASE_URL", "http://localhost:9999/v1/chat/completions")
    monkeypatch.setenv("MINI_AGENT_MAX_STEPS", "5")
    monkeypatch.setenv("MINI_AGENT_WORKSPACE_ROOT", str(ws))
    monkeypatch.setenv("MINI_AGENT_TRACE_DIR", str(tmp_path / "tr"))

    cfg = load_config()
    assert cfg.llm.model == "unit-model"
    assert cfg.llm.base_url.endswith("/chat/completions")
    assert cfg.agent.max_steps == 5
    assert cfg.agent.workspace_root == str(ws)


def test_invalid_int_raises(monkeypatch):
    monkeypatch.setenv("MINI_AGENT_MAX_STEPS", "nope")
    with pytest.raises(ConfigError):
        load_config()
