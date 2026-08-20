from __future__ import annotations

import pytest

from mini_agent.normalizer import ParseError, normalize_tool_call, parse_model_action
from mini_agent.schemas import load_tool_schemas, validate_tool_call


def test_standard_tool_call():
    action = parse_model_action(
        '{"type":"tool_call","tool":"read_file","arguments":{"path":"README.md"}}'
    )
    assert action.type == "tool_call"
    assert action.tool == "read_file"
    assert action.arguments == {"path": "README.md"}


def test_legacy_aliases():
    action = parse_model_action(
        '{"type":"tool_call","function_name":"create_file","function_arg":{"file_path":"a.txt","content":"x"}}'
    )
    assert action.tool == "write_file"
    assert action.arguments["path"] == "a.txt"


def test_final_formats():
    a = parse_model_action('{"type":"final","answer":"done"}')
    assert a.type == "final"
    assert a.answer == "done"
    b = parse_model_action('{"type":"final_answer","answer":"done"}')
    assert b.type == "final"


def test_invalid_json():
    with pytest.raises(ParseError):
        parse_model_action("not json at all")


def test_thought_then_tool_call():
    action = parse_model_action(
        """
{
  "type": "thought",
  "content": "先列出目录。"
}

{
  "type": "tool_call",
  "tool": "list_dir",
  "arguments": {}
}
"""
    )
    assert action.type == "tool_call"
    assert action.tool == "list_dir"


def test_prefers_last_actionable_object():
    action = parse_model_action(
        '{"type":"thought","content":"x"}\n{"type":"final","answer":"done"}'
    )
    assert action.type == "final"
    assert action.answer == "done"


def test_tool_name_as_type():
    action = parse_model_action('{"type":"read_file","function_arg":{"path":"x.txt"}}')
    assert action.type == "tool_call"
    assert action.tool == "read_file"


def test_unknown_tool_schema(tools_config):
    schemas = load_tool_schemas(tools_config)
    _, err = validate_tool_call({"name": "nope", "arguments": {}}, schemas)
    assert err is not None
    assert err.error_type == "tool_not_found"


def test_argument_type_error(tools_config):
    schemas = load_tool_schemas(tools_config)
    _, err = validate_tool_call(
        {"name": "read_file", "arguments": {"path": 123}},
        schemas,
    )
    assert err is not None
    assert err.error_type == "invalid_arguments"


def test_normalize_tool_call_exec_python():
    normalized = normalize_tool_call(
        {"function_name": "exec", "function_arg": {"command": "hello.py"}}
    )
    assert normalized["arguments"]["command"] == "python hello.py"
