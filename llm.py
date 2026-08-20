"""Compatibility shim for ``from llm import chat``."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mini_agent.llm import LLMClient, LLMError, LLMResponseError, LLMTimeoutError, chat

__all__ = ["LLMClient", "LLMError", "LLMResponseError", "LLMTimeoutError", "chat"]
