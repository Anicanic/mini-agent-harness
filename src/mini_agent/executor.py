"""Command execution abstraction (restricted, not a full sandbox)."""

from __future__ import annotations

import logging
import shlex
import subprocess
from pathlib import Path

from mini_agent.models import ToolResult

logger = logging.getLogger(__name__)

# Lightweight deny-list — NOT a security boundary by itself.
DANGEROUS_PATTERNS = [
    "rm -rf",
    "sudo",
    "shutdown",
    "reboot",
    "mkfs",
    ":(){",
    "chmod -R 777 /",
    "chown -R",
]


class CommandExecutor:
    """Run shell commands inside a workspace with timeout and output capture.

    Warning:
        This is a restricted executor, not a system-level sandbox.
        Prefer argv lists over ``shell=True`` string commands.
    """

    def __init__(self, allow_shell_string: bool = True, max_output_chars: int = 4000):
        self.allow_shell_string = allow_shell_string
        self.max_output_chars = max_output_chars

    def execute(
        self,
        command: str | list[str],
        workspace: Path,
        timeout: float,
    ) -> ToolResult:
        """Execute a command with cwd=workspace and a hard timeout."""
        workspace = workspace.resolve()
        if not workspace.is_dir():
            return ToolResult.fail(
                "workspace_violation",
                f"Workspace is not a directory: {workspace}",
            )

        use_shell = False
        argv: list[str] | str

        if isinstance(command, list):
            argv = [str(part) for part in command]
            rendered = " ".join(shlex.quote(part) for part in argv)
        elif isinstance(command, str):
            rendered = command
            if self._is_dangerous(command):
                return ToolResult.fail(
                    "permission_denied",
                    "Blocked: dangerous command is not allowed.",
                    metadata={"command": command},
                )
            if self.allow_shell_string:
                use_shell = True
                argv = command
            else:
                try:
                    argv = shlex.split(command)
                except ValueError as exc:
                    return ToolResult.fail(
                        "invalid_arguments",
                        f"Invalid command string: {exc}",
                    )
                if not argv:
                    return ToolResult.fail("invalid_arguments", "Command must not be empty")
        else:
            return ToolResult.fail("invalid_arguments", "command must be str or list[str]")

        try:
            completed = subprocess.run(
                argv,
                shell=use_shell,
                cwd=str(workspace),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            # Best-effort kill is handled by subprocess.run timeout.
            logger.warning("Command timed out in workspace=%s cmd=%s", workspace, rendered)
            partial = ""
            if exc.stdout:
                partial += exc.stdout if isinstance(exc.stdout, str) else exc.stdout.decode()
            if exc.stderr:
                partial += exc.stderr if isinstance(exc.stderr, str) else exc.stderr.decode()
            return ToolResult.fail(
                "command_timeout",
                f"Command timed out after {timeout}s",
                content=partial[: self.max_output_chars],
                metadata={"command": rendered, "timeout": timeout},
            )
        except OSError as exc:
            logger.exception("Command failed to start")
            return ToolResult.fail("internal_error", f"Failed to start command: {exc}")

        output = (completed.stdout or "") + (completed.stderr or "")
        metadata = {
            "command": rendered,
            "returncode": completed.returncode,
            "shell": use_shell,
        }
        if completed.returncode != 0:
            return ToolResult(
                success=False,
                content=output,
                error_type="command_failed",
                error_message=f"Command exited with code {completed.returncode}",
                metadata=metadata,
            )
        return ToolResult(success=True, content=output, metadata=metadata)

    @staticmethod
    def _is_dangerous(command: str) -> bool:
        lowered = command.lower()
        return any(pattern in lowered for pattern in DANGEROUS_PATTERNS)
