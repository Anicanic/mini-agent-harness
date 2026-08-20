"""Workspace-scoped tool implementations returning ToolResult."""

from __future__ import annotations

import logging
from pathlib import Path

from mini_agent.executor import CommandExecutor
from mini_agent.models import ToolResult
from mini_agent.workspace import WorkspaceError, resolve_workspace_path

logger = logging.getLogger(__name__)


class ToolKit:
    """File and shell tools constrained to a workspace root."""

    def __init__(
        self,
        workspace: Path,
        command_executor: CommandExecutor | None = None,
        shell_timeout: float = 30.0,
    ):
        self.workspace = Path(workspace).resolve()
        self.command_executor = command_executor or CommandExecutor()
        self.shell_timeout = shell_timeout

    def read_file(self, path: str) -> ToolResult:
        try:
            target = resolve_workspace_path(self.workspace, path)
            if not target.exists():
                return ToolResult.fail("file_not_found", f"File does not exist: {path}")
            if not target.is_file():
                return ToolResult.fail("invalid_arguments", f"Not a file: {path}")
            content = target.read_text(encoding="utf-8")
            return ToolResult.ok(content, path=str(target.relative_to(self.workspace)))
        except WorkspaceError as exc:
            return ToolResult.fail(exc.error_type, str(exc))
        except PermissionError:
            return ToolResult.fail("permission_denied", f"Permission denied: {path}")
        except OSError as exc:
            logger.exception("read_file failed")
            return ToolResult.fail("internal_error", str(exc))

    def write_file(self, path: str, content: str) -> ToolResult:
        try:
            target = resolve_workspace_path(self.workspace, path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return ToolResult.ok(
                "file written",
                path=str(target.relative_to(self.workspace)),
            )
        except WorkspaceError as exc:
            return ToolResult.fail(exc.error_type, str(exc))
        except PermissionError:
            return ToolResult.fail("permission_denied", f"Permission denied: {path}")
        except OSError as exc:
            logger.exception("write_file failed")
            return ToolResult.fail("internal_error", str(exc))

    def list_dir(self, path: str = ".") -> ToolResult:
        try:
            target = resolve_workspace_path(self.workspace, path)
            if not target.exists():
                return ToolResult.fail("file_not_found", f"Directory does not exist: {path}")
            if not target.is_dir():
                return ToolResult.fail("invalid_arguments", f"Not a directory: {path}")
            names = sorted(p.name for p in target.iterdir())
            return ToolResult.ok("\n".join(names), count=len(names))
        except WorkspaceError as exc:
            return ToolResult.fail(exc.error_type, str(exc))
        except PermissionError:
            return ToolResult.fail("permission_denied", f"Permission denied: {path}")
        except OSError as exc:
            logger.exception("list_dir failed")
            return ToolResult.fail("internal_error", str(exc))

    def glob_files(self, pattern: str, path: str = ".") -> ToolResult:
        try:
            base = resolve_workspace_path(self.workspace, path)
            if not base.exists():
                return ToolResult.fail("file_not_found", f"Directory does not exist: {path}")
            matches = []
            for item in sorted(base.glob(pattern)):
                resolved = item.resolve()
                try:
                    rel = resolved.relative_to(self.workspace)
                except ValueError:
                    # Symlink escape during glob — skip.
                    continue
                matches.append(str(rel))
            return ToolResult.ok("\n".join(matches), count=len(matches))
        except WorkspaceError as exc:
            return ToolResult.fail(exc.error_type, str(exc))
        except PermissionError:
            return ToolResult.fail("permission_denied", f"Permission denied: {path}")
        except OSError as exc:
            logger.exception("glob_files failed")
            return ToolResult.fail("internal_error", str(exc))

    def exec_command(self, command: str) -> ToolResult:
        return self.command_executor.execute(
            command=command,
            workspace=self.workspace,
            timeout=self.shell_timeout,
        )
