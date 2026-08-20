"""Tool argument schema loading and validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mini_agent.models import ToolResult

TYPE_MAP: dict[str, type] = {
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
}


def load_tool_schemas(config_path: str | Path = "tools.json") -> dict[str, dict[str, Any]]:
    """Load argument schemas from tools.json."""
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Tool config file not found: {config_path}")

    config = json.loads(config_file.read_text(encoding="utf-8"))
    tool_schemas: dict[str, dict[str, Any]] = {}

    for tool in config.get("tools", []):
        tool_name = tool["name"]
        arguments = tool.get("arguments", {})
        required: dict[str, type] = {}
        optional: dict[str, type] = {}
        defaults: dict[str, Any] = {}

        for arg_name, arg_info in arguments.items():
            type_name = arg_info.get("type", "str")
            expected_type = TYPE_MAP.get(type_name)
            if expected_type is None:
                raise ValueError(
                    f"Unsupported type '{type_name}' in tool '{tool_name}', "
                    f"argument '{arg_name}'"
                )

            if arg_info.get("required", False):
                required[arg_name] = expected_type
            else:
                optional[arg_name] = expected_type
                if "default" in arg_info:
                    defaults[arg_name] = arg_info["default"]

        tool_schemas[tool_name] = {
            "required": required,
            "optional": optional,
            "defaults": defaults,
        }

    return tool_schemas


def validate_tool_call(
    tool_call: dict[str, Any],
    tool_schemas: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any] | None, ToolResult | None]:
    """Validate a normalized tool call against schemas.

    Returns:
        (validated_tool_call, None) on success, or (None, ToolResult) on failure.
    """
    name = tool_call.get("name")
    arguments = tool_call.get("arguments", {})

    if name not in tool_schemas:
        return None, ToolResult.fail(
            "tool_not_found",
            f"Unknown tool: {name}",
            metadata={"tool_call": tool_call},
        )

    schema = tool_schemas[name]
    required = schema["required"]
    optional = schema["optional"]
    defaults = schema["defaults"]

    if not isinstance(arguments, dict):
        return None, ToolResult.fail(
            "invalid_arguments",
            "arguments must be a dict",
            metadata={"tool_call": tool_call},
        )

    final_args = dict(defaults)

    for key, expected_type in required.items():
        if key not in arguments:
            return None, ToolResult.fail(
                "invalid_arguments",
                f"Missing required argument '{key}' for tool '{name}'",
                metadata={"tool_call": tool_call},
            )
        if not isinstance(arguments[key], expected_type):
            return None, ToolResult.fail(
                "invalid_arguments",
                f"Argument '{key}' for tool '{name}' must be {expected_type.__name__}",
                metadata={"tool_call": tool_call},
            )
        final_args[key] = arguments[key]

    allowed_keys = set(required) | set(optional)
    for key, value in arguments.items():
        if key not in allowed_keys:
            return None, ToolResult.fail(
                "invalid_arguments",
                f"Unexpected argument '{key}' for tool '{name}'",
                metadata={
                    "tool_call": tool_call,
                    "hint": f"Allowed arguments for '{name}': {sorted(allowed_keys)}",
                },
            )
        if key in optional:
            expected_type = optional[key]
            if not isinstance(value, expected_type):
                return None, ToolResult.fail(
                    "invalid_arguments",
                    f"Argument '{key}' for tool '{name}' must be {expected_type.__name__}",
                    metadata={"tool_call": tool_call},
                )
            final_args[key] = value

    return {"name": name, "arguments": final_args}, None
