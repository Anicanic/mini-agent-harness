from __future__ import annotations

from pathlib import Path

from mini_agent.truncation import truncate_tool_output


def test_short_output_not_truncated(tmp_path: Path):
    result = truncate_tool_output("hello", 100, tmp_path, "t1", 1)
    assert result.truncated is False
    assert result.content == "hello"
    assert result.full_output_path is None


def test_empty_string(tmp_path: Path):
    result = truncate_tool_output("", 100, tmp_path, "t1", 1)
    assert result.truncated is False
    assert result.content == ""


def test_long_output_truncated(tmp_path: Path):
    content = "A" * 50 + "MID" + "B" * 50
    result = truncate_tool_output(content, 40, tmp_path, "task42", 3)
    assert result.truncated is True
    assert result.full_output_path is not None
    assert Path(result.full_output_path).exists()
    assert "task42" in Path(result.full_output_path).name
    assert "step3" in Path(result.full_output_path).name
    assert "[output truncated]" in result.content
    assert result.content.startswith("A")
    assert result.content.rstrip().endswith("B")
    assert Path(result.full_output_path).read_text(encoding="utf-8") == content


def test_collision_avoidance(tmp_path: Path):
    content = "X" * 200
    first = truncate_tool_output(content, 20, tmp_path, "t", 1)
    second = truncate_tool_output(content, 20, tmp_path, "t", 1)
    assert first.full_output_path != second.full_output_path
    assert Path(second.full_output_path).exists()
