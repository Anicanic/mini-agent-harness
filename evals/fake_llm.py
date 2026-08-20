"""Scripted Fake LLM for smoke evaluations (no real model)."""

from __future__ import annotations

import json
from typing import Any

from mini_agent.llm import ChatResult


class ScriptedCaseLLM:
    """Returns predeclared JSON actions for a single case repetition."""

    def __init__(self, script: list[Any]):
        self.script = list(script)
        self.calls = 0
        self.usage = type(
            "U",
            (),
            {"calls": 0, "prompt_tokens": None, "completion_tokens": None},
        )()

    def chat(self, messages: list[dict[str, Any]]) -> str:
        return self.chat_detailed(messages).content

    def chat_detailed(self, messages: list[dict[str, Any]]) -> ChatResult:
        if self.calls >= len(self.script):
            payload = {
                "type": "final",
                "answer": "Fake LLM script exhausted; cannot continue.",
            }
            self.calls += 1
            self.usage.calls = self.calls
            return ChatResult(content=json.dumps(payload, ensure_ascii=False))
        item = self.script[self.calls]
        self.calls += 1
        self.usage.calls = self.calls
        if isinstance(item, str):
            content = item
        else:
            content = json.dumps(item, ensure_ascii=False)
        return ChatResult(content=content)
