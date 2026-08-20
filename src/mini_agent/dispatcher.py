"""Tool registry loading and dispatch to ToolResult."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Callable

from mini_agent.executor import CommandExecutor
from mini_agent.models import ToolResult
from mini_agent.normalizer import normalize_tool_call
from mini_agent.schemas import load_tool_schemas, validate_tool_call
from mini_agent.tools import ToolKit

logger = logging.getLogger(__name__)

ToolFunc = Callable[..., ToolResult]


class ToolDispatcher:
    """Lookup, validate, execute tools and always return ToolResult."""

    def __init__(
        self,
        toolkit: ToolKit,
        tools_config_path: str | Path = "tools.json",
    ):
        self.toolkit = toolkit
        self.tools_config_path = Path(tools_config_path)
        self.schemas = load_tool_schemas(self.tools_config_path)
        self.registry = self._build_registry()

    def _build_registry(self) -> dict[str, ToolFunc]:
        config = json.loads(self.tools_config_path.read_text(encoding="utf-8"))
        registry: dict[str, ToolFunc] = {}
        for tool in config.get("tools", []):
            tool_name = tool["name"]
            function_name = tool["function"]
            if not hasattr(self.toolkit, function_name):
                raise AttributeError(
                    f"Function '{function_name}' for tool '{tool_name}' "
                    f"not found on ToolKit"
                )
            registry[tool_name] = getattr(self.toolkit, function_name)
        return registry

    def dispatch(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> ToolResult:
        """Validate and execute a tool call."""
        started = time.perf_counter()
        normalized = normalize_tool_call({"name": tool_name, "arguments": arguments})
        validated, error = validate_tool_call(normalized, self.schemas)
        if error is not None:
            error.metadata["duration_ms"] = round((time.perf_counter() - started) * 1000, 2)
            return error

        assert validated is not None
        name = validated["name"]
        args = validated["arguments"]

        if name not in self.registry:
            return ToolResult.fail("tool_not_found", f"Unknown tool: {name}")

        try:
            result = self.registry[name](**args)
            if not isinstance(result, ToolResult):
                result = ToolResult.ok(str(result))
        except Exception as exc:  # noqa: BLE001 — convert to ToolResult
            logger.exception("Tool %s raised an unexpected error", name)
            result = ToolResult.fail("internal_error", "Tool execution failed internally")

        result.metadata = dict(result.metadata or {})
        result.metadata["tool"] = name
        result.metadata["arguments"] = args
        result.metadata["duration_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return result


def create_dispatcher(
    workspace: Path,
    tools_config_path: str | Path = "tools.json",
    shell_timeout: float = 30.0,
    allow_shell_string: bool = True,
    max_tool_output_chars: int = 4000,
) -> ToolDispatcher:
    """Factory for a workspace-bound dispatcher."""
    executor = CommandExecutor(
        allow_shell_string=allow_shell_string,
        max_output_chars=max_tool_output_chars,
    )
    toolkit = ToolKit(
        workspace=workspace,
        command_executor=executor,
        shell_timeout=shell_timeout,
    )
    return ToolDispatcher(toolkit=toolkit, tools_config_path=tools_config_path)
