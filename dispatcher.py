"""Compatibility shim for legacy imports."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mini_agent.config import load_config
from mini_agent.dispatcher import ToolDispatcher, create_dispatcher
from mini_agent.normalizer import normalize_tool_call
from mini_agent.schemas import load_tool_schemas, validate_tool_call as _validate


def dispatch_tool_call(text: str):
    """Legacy string-based dispatch returning a dict with ok/result fields."""
    import json

    from mini_agent.normalizer import extract_json_object

    cfg = load_config()
    dispatcher = create_dispatcher(
        workspace=Path(cfg.agent.workspace_root),
        tools_config_path=cfg.agent.tools_config_path,
        shell_timeout=cfg.agent.shell_timeout,
        allow_shell_string=cfg.agent.allow_shell_string,
        max_tool_output_chars=cfg.agent.max_tool_output_chars,
    )
    try:
        raw = extract_json_object(text)
        normalized = normalize_tool_call(raw)
        result = dispatcher.dispatch(normalized["name"], normalized["arguments"])
        payload = result.to_observation_dict()
        payload["tool"] = normalized["name"]
        payload["arguments"] = normalized["arguments"]
        return payload
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc), "raw": text}


__all__ = [
    "ToolDispatcher",
    "create_dispatcher",
    "dispatch_tool_call",
    "load_tool_schemas",
    "normalize_tool_call",
]
