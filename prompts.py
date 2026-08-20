"""Compatibility shim."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mini_agent.prompts import build_system_prompt, load_tools_prompt

TOOLS_PROMPT = load_tools_prompt("tools.json")
SYSTEM_PROMPT = build_system_prompt("tools.json")

__all__ = ["TOOLS_PROMPT", "SYSTEM_PROMPT", "build_system_prompt", "load_tools_prompt"]
