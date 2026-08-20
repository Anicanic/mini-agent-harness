"""Tool output truncation helpers."""

from __future__ import annotations

from pathlib import Path

from mini_agent.models import ToolResult


def truncate_tool_output(
    content: str,
    max_chars: int,
    output_dir: Path,
    task_id: str,
    step_index: int,
) -> ToolResult:
    """Truncate long tool output while preserving head/tail and full dump.

    Short outputs are returned unchanged. Long outputs keep a head and tail
    section with an explicit truncation marker, and the full text is written
    under ``output_dir``.
    """
    if content is None:
        content = ""

    if len(content) <= max_chars:
        return ToolResult(success=True, content=content, truncated=False)

    output_dir.mkdir(parents=True, exist_ok=True)
    full_path = output_dir / f"{task_id}_step{step_index}_full.txt"
    counter = 1
    while full_path.exists():
        full_path = output_dir / f"{task_id}_step{step_index}_full_{counter}.txt"
        counter += 1

    full_path.write_text(content, encoding="utf-8")

    # Reserve room for the truncation notice itself.
    notice = (
        "\n\n[output truncated]\n\n"
        f"完整输出已保存到：{full_path}\n"
    )
    budget = max(max_chars - len(notice), 32)
    head_len = budget // 2
    tail_len = budget - head_len
    head = content[:head_len]
    tail = content[-tail_len:] if tail_len > 0 else ""

    truncated_content = f"{head}{notice}{tail}"
    return ToolResult(
        success=True,
        content=truncated_content,
        truncated=True,
        full_output_path=str(full_path),
    )
