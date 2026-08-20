"""Eval-only deterministic fault injection. Does not modify production tools."""

from __future__ import annotations

from typing import Any

from mini_agent.dispatcher import ToolDispatcher
from mini_agent.models import ToolResult


class FaultInjectingDispatcher:
    def __init__(self, inner: ToolDispatcher, spec: dict[str, Any]):
        self.inner = inner
        self.tool = spec.get("tool")
        self.mode = spec.get("mode", "fail_first_n")
        self.count = int(spec.get("count", 1))
        self.error_type = spec.get("error_type", "transient_tool_error")
        self._remaining = self.count if self.mode == "fail_first_n" else 0
        self.injections: list[dict[str, Any]] = []

    def dispatch(self, tool_name: str, arguments: dict[str, Any]) -> ToolResult:
        result = self.inner.dispatch(tool_name, arguments)
        if self.mode != "fail_first_n" or tool_name != self.tool or self._remaining <= 0:
            return result
        if not result.success:
            return result
        self._remaining -= 1
        injected = ToolResult.fail(
            self.error_type,
            f"Eval fault injection: {self.error_type} on {tool_name}",
        )
        injected.metadata = dict(result.metadata or {})
        injected.metadata.update({
            "fault_injection": True,
            "injections_remaining": self._remaining,
        })
        self.injections.append({"tool": tool_name, "remaining": self._remaining})
        return injected

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


def wrap_dispatcher(dispatcher: ToolDispatcher, spec: dict[str, Any] | None):
    if not spec:
        return dispatcher
    return FaultInjectingDispatcher(dispatcher, spec)
