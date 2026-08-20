"""Compatibility shim."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mini_agent.schemas import load_tool_schemas, validate_tool_call as _validate_tool_call

TOOL_SCHEMAS = load_tool_schemas("tools.json")


def validate_tool_call(tool_call: dict) -> dict:
    """Legacy dict-shaped validation result."""
    validated, error = _validate_tool_call(tool_call, TOOL_SCHEMAS)
    if error is not None:
        return {
            "ok": False,
            "error": error.error_message,
            "error_type": error.error_type,
            "tool_call": tool_call,
            "metadata": error.metadata,
        }
    return {"ok": True, "tool_call": validated}


__all__ = ["TOOL_SCHEMAS", "load_tool_schemas", "validate_tool_call"]
