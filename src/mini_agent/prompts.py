"""System prompt generation from tools.json."""

from __future__ import annotations

import json
from pathlib import Path


def load_tools_prompt(config_path: str | Path = "tools.json") -> str:
    """Build a human-readable tool list for the system prompt."""
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    lines: list[str] = []

    for idx, tool in enumerate(config.get("tools", []), start=1):
        lines.append(f"{idx}. {tool['name']}")
        lines.append(f"Description: {tool.get('description', '')}")
        lines.append("Arguments:")

        for arg_name, arg_info in tool.get("arguments", {}).items():
            arg_type = arg_info.get("type", "str")
            required = arg_info.get("required", False)
            default = arg_info.get("default", None)
            description = arg_info.get("description", "")

            line = f'  - "{arg_name}": {arg_type}'
            line += " (required)" if required else " (optional)"
            if default is not None:
                line += f", default={default}"
            if description:
                line += f" — {description}"
            lines.append(line)

        lines.append("")

    return "\n".join(lines)


def build_system_prompt(config_path: str | Path = "tools.json") -> str:
    """Create the system prompt with standard action formats."""
    tools_prompt = load_tools_prompt(config_path)
    return f"""
You are a mini agent that can use tools to complete user tasks.

You have these tools:

{tools_prompt}

You must respond with exactly one JSON object.

If you need to think before acting, respond in this format:
{{
  "type": "thought",
  "content": "brief reasoning about the next step"
}}

If you need to use a tool, respond in this format:
{{
  "type": "tool_call",
  "tool": "read_file",
  "arguments": {{
    "path": "demo.txt"
  }}
}}

If you have enough information to answer the user, respond in this format:
{{
  "type": "final",
  "answer": "your final answer here"
}}

Rules:
- Do not output markdown.
- Do not output natural language outside JSON.
- Use tools step by step.
- You may output a thought before calling a tool.
- A thought should be brief and focused on the next action.
- After a thought, continue with a tool_call or final answer in the next step.
- After receiving a tool result, decide whether to call another tool or provide a final answer.
- All file paths are relative to the workspace root.
- For dangerous commands such as rm -rf, refuse with a final answer.
- The "type" field must be one of: "thought", "tool_call", or "final".
- Never put tool names such as "exec" or "read_file" in the "type" field.
- If a tool result has "ok": false, inspect the error and try to fix the problem.
- Do not stop immediately when a recoverable tool error happens.
- If a file does not exist and the user asked to create it when missing, call write_file.
- If an argument validation error happens, correct the tool name or arguments and retry.
- Do not repeat the exact same tool call with the same arguments.
""".strip()
