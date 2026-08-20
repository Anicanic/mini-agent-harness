from __future__ import annotations

from pathlib import Path

import pytest

from mini_agent.tools import ToolKit
from mini_agent.workspace import WorkspaceError, resolve_workspace_path


def test_relative_path_ok(tmp_workspace: Path):
    path = resolve_workspace_path(tmp_workspace, "README.md")
    assert path.exists()
    assert path.name == "README.md"


def test_nested_path_ok(tmp_workspace: Path):
    path = resolve_workspace_path(tmp_workspace, "nested/note.txt")
    assert path.read_text(encoding="utf-8") == "nested ok\n"


def test_dotdot_escape_rejected(tmp_workspace: Path):
    with pytest.raises(WorkspaceError) as exc:
        resolve_workspace_path(tmp_workspace, "../etc/passwd")
    assert exc.value.error_type == "workspace_violation"


def test_absolute_escape_rejected(tmp_workspace: Path):
    with pytest.raises(WorkspaceError):
        resolve_workspace_path(tmp_workspace, "/etc/passwd")


def test_symlink_escape_rejected(tmp_workspace: Path, tmp_path: Path):
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    link = tmp_workspace / "leak"
    link.symlink_to(outside)
    with pytest.raises(WorkspaceError):
        resolve_workspace_path(tmp_workspace, "leak")


def test_toolkit_read_respects_workspace(tmp_workspace: Path):
    toolkit = ToolKit(tmp_workspace)
    ok = toolkit.read_file("README.md")
    assert ok.success
    bad = toolkit.read_file("../etc/passwd")
    assert not bad.success
    assert bad.error_type == "workspace_violation"


def test_missing_workspace_errors(tmp_path: Path):
    missing = tmp_path / "nope"
    with pytest.raises(WorkspaceError):
        resolve_workspace_path(missing, "a.txt")
