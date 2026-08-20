"""Compatibility shim."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mini_agent.normalizer import (  # noqa: E402
    ParseError,
    ParsedAction,
    extract_json_object,
    normalize_action,
    normalize_tool_call,
    parse_model_action,
)

__all__ = [
    "ParseError",
    "ParsedAction",
    "extract_json_object",
    "normalize_action",
    "normalize_tool_call",
    "parse_model_action",
]
