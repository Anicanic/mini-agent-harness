"""Compatibility shim — prefer mini_agent.tools.ToolKit."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mini_agent.config import load_config
from mini_agent.dispatcher import create_dispatcher
from mini_agent.tools import ToolKit


def _default_toolkit() -> ToolKit:
    cfg = load_config()
    return create_dispatcher(
        workspace=Path(cfg.agent.workspace_root),
        tools_config_path=cfg.agent.tools_config_path,
        shell_timeout=cfg.agent.shell_timeout,
        allow_shell_string=cfg.agent.allow_shell_string,
        max_tool_output_chars=cfg.agent.max_tool_output_chars,
    ).toolkit


def read_file(path: str):
    result = _default_toolkit().read_file(path)
    if not result.success:
        raise FileNotFoundError(result.error_message)
    return result.content


def write_file(path: str, content: str):
    result = _default_toolkit().write_file(path, content)
    if not result.success:
        raise OSError(result.error_message)
    return result.content


def list_dir(path: str = "."):
    result = _default_toolkit().list_dir(path)
    if not result.success:
        raise OSError(result.error_message)
    return result.content


def glob_files(pattern: str, path: str = "."):
    result = _default_toolkit().glob_files(pattern, path)
    if not result.success:
        raise OSError(result.error_message)
    return result.content


def exec_command(command: str):
    result = _default_toolkit().exec_command(command)
    return result.content if result.success else (result.error_message or result.content)


__all__ = [
    "ToolKit",
    "read_file",
    "write_file",
    "list_dir",
    "glob_files",
    "exec_command",
]
