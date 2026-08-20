"""Workspace path isolation helpers."""

from __future__ import annotations

from pathlib import Path


class WorkspaceError(Exception):
    """Raised when a path escapes the configured workspace."""

    def __init__(self, message: str, error_type: str = "workspace_violation"):
        super().__init__(message)
        self.error_type = error_type


def _is_relative_to(path: Path, base: Path) -> bool:
    """Return True if path is inside base (Python <3.9 compatible)."""
    try:
        path.relative_to(base)
        return True
    except ValueError:
        return False


def resolve_workspace_path(workspace: Path, user_path: str) -> Path:
    """Resolve user_path under workspace and reject escapes.

    Uses pathlib normalization and resolve() so symlink escapes and
    ``../`` traversal are blocked. Does not rely on string prefix checks.

    Args:
        workspace: Absolute or relative workspace root.
        user_path: User-provided relative (preferred) or absolute path.

    Returns:
        Resolved absolute path inside the workspace.

    Raises:
        WorkspaceError: if workspace is missing or path escapes it.
    """
    if not user_path and user_path != ".":
        raise WorkspaceError("Path must not be empty", error_type="invalid_arguments")

    workspace_resolved = workspace.expanduser().resolve()
    if not workspace_resolved.exists():
        raise WorkspaceError(
            f"Workspace does not exist: {workspace_resolved}",
            error_type="workspace_violation",
        )
    if not workspace_resolved.is_dir():
        raise WorkspaceError(
            f"Workspace is not a directory: {workspace_resolved}",
            error_type="workspace_violation",
        )

    candidate = Path(user_path).expanduser()
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        resolved = (workspace_resolved / candidate).resolve()

    if not _is_relative_to(resolved, workspace_resolved):
        raise WorkspaceError(
            f"Path escapes workspace: {user_path!r}",
            error_type="workspace_violation",
        )

    return resolved
