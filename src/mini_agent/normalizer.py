"""Model output parsing and field normalization."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

TOOL_NAME_MAP = {
    "create_file": "write_file",
    "list_directory_contents": "list_dir",
    "run_python_script": "exec",
    "find_files": "glob",
}

ARGUMENT_NAME_MAP = {
    "file_path": "path",
    "filename": "path",
    "dir_path": "path",
    "directory": "path",
    "script_path": "command",
    "cmd": "command",
}

KNOWN_TOOLS = {"read_file", "write_file", "list_dir", "glob", "exec"}

STANDARD_TYPES = {"tool_call", "final", "thought"}
ACTIONABLE_TYPES = {"tool_call", "final", "final_answer"} | KNOWN_TOOLS | set(TOOL_NAME_MAP)


@dataclass
class ParsedAction:
    """Normalized action produced from model output."""

    type: str
    tool: str | None = None
    arguments: dict[str, Any] | None = None
    answer: str | None = None
    content: str | None = None
    raw: dict[str, Any] | None = None


class ParseError(Exception):
    """Raised when model output cannot be parsed into a valid action."""

    def __init__(self, message: str, raw_text: str | None = None):
        super().__init__(message)
        self.raw_text = raw_text


def _strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    if not cleaned.startswith("```"):
        return cleaned
    first_newline = cleaned.find("\n")
    if first_newline == -1:
        cleaned = cleaned.lstrip("`").strip()
    else:
        cleaned = cleaned[first_newline + 1 :]
    if cleaned.rstrip().endswith("```"):
        cleaned = cleaned.rstrip()[:-3].strip()
    return cleaned


def _iter_json_objects(text: str) -> list[dict[str, Any]]:
    """Scan text for successive JSON objects using raw_decode."""
    decoder = json.JSONDecoder()
    objects: list[dict[str, Any]] = []
    idx = 0
    length = len(text)
    while idx < length:
        brace = text.find("{", idx)
        if brace < 0:
            break
        try:
            obj, end = decoder.raw_decode(text, brace)
        except json.JSONDecodeError:
            idx = brace + 1
            continue
        if isinstance(obj, dict):
            objects.append(obj)
        idx = end
    return objects


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract a JSON object from raw model text.

    Small models often emit two objects in one reply, typically a thought
    followed by a tool_call. Prefer the last actionable object instead of
    treating the concatenated text as a single JSON document.
    """
    cleaned = _strip_code_fences(text)
    objects = _iter_json_objects(cleaned)
    if not objects:
        raise ParseError("No JSON object found in model output", raw_text=text)
    for obj in reversed(objects):
        if obj.get("type") in ACTIONABLE_TYPES:
            return obj
    return objects[-1]


def normalize_tool_call(
    tool_call: dict[str, Any],
    *,
    allow_aliases: bool = True,
) -> dict[str, Any]:
    """Normalize legacy / alias tool call fields to {name, arguments}."""
    if allow_aliases:
        name = (
            tool_call.get("name")
            or tool_call.get("tool")
            or tool_call.get("function_name")
            or tool_call.get("tool_name")
        )
        arguments = (
            tool_call.get("arguments")
            or tool_call.get("function_arg")
            or tool_call.get("function_args")
            or tool_call.get("args")
            or {}
        )
        name = TOOL_NAME_MAP.get(name, name) if name else name
    else:
        name = tool_call.get("tool") or tool_call.get("name")
        arguments = tool_call.get("arguments", {})

    if not isinstance(arguments, dict):
        arguments = {}

    new_args: dict[str, Any] = {}
    for key, value in arguments.items():
        mapped = ARGUMENT_NAME_MAP.get(key, key) if allow_aliases else key
        new_args[mapped] = value

    if allow_aliases and name == "exec":
        cmd = new_args.get("command", "")
        if isinstance(cmd, str) and cmd.endswith(".py") and not cmd.startswith("python"):
            new_args["command"] = f"python {cmd}"

    return {"name": name, "arguments": new_args}


def normalize_action(raw: dict[str, Any], *, allow_aliases: bool = True) -> ParsedAction:
    """Normalize a raw action dict into the internal standard format."""
    action_type = raw.get("type")

    if allow_aliases and (action_type in KNOWN_TOOLS or action_type in TOOL_NAME_MAP):
        tool_call = normalize_tool_call(
            {
                "name": action_type,
                "arguments": raw.get("arguments")
                or raw.get("function_arg")
                or raw.get("function_args")
                or raw.get("args")
                or {},
            },
            allow_aliases=True,
        )
        return ParsedAction(
            type="tool_call",
            tool=tool_call["name"],
            arguments=tool_call["arguments"],
            raw=raw,
        )

    if action_type == "final" or (allow_aliases and action_type == "final_answer"):
        answer = raw.get("answer", "")
        if not isinstance(answer, str):
            raise ParseError("final answer must be a string")
        return ParsedAction(type="final", answer=answer, raw=raw)

    if action_type == "thought":
        content = raw.get("content", "")
        if not isinstance(content, str):
            raise ParseError("thought content must be a string")
        return ParsedAction(type="thought", content=content, raw=raw)

    if action_type == "tool_call":
        tool_call = normalize_tool_call(raw, allow_aliases=allow_aliases)
        if not tool_call["name"]:
            raise ParseError("tool_call missing tool name")
        return ParsedAction(
            type="tool_call",
            tool=tool_call["name"],
            arguments=tool_call["arguments"],
            raw=raw,
        )

    raise ParseError(f"Unknown action type: {action_type!r}")


def parse_model_action(text: str, *, allow_aliases: bool = True) -> ParsedAction:
    """Full pipeline: extract JSON → normalize fields → validate action shape."""
    raw = extract_json_object(text)
    return normalize_action(raw, allow_aliases=allow_aliases)
