"""Eval suite version constants."""

SCHEMA_VERSION = 2
SUITE_VERSION = "v0.4"

QUALIFYING_RECOVERY_ERRORS = {
    "file_not_found",
    "invalid_arguments",
    "command_failed",
    "transient_tool_error",
    "tool_not_found",
    "timeout",
}

TOOL_ALIASES = {"run_shell": "exec", "shell": "exec", "run_command": "exec"}
