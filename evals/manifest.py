"""Experiment manifest captured for each eval run."""

from __future__ import annotations

import platform
import subprocess
import sys
from typing import Any

from evals.constants import SCHEMA_VERSION, SUITE_VERSION
from evals.llm_params import redact_extra_body
from mini_agent.config import EXPERIMENT_PRESETS


def _git_sha() -> str | None:
    try:
        proc = subprocess.run(["git", "rev-parse", "HEAD"], check=False, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout.strip() or None if proc.returncode == 0 else None


def build_manifest(**kwargs: Any) -> dict[str, Any]:
    extra = kwargs.get("extra_body") or {}
    return {
        "run_id": kwargs.get("run_id"),
        "created_at": kwargs.get("created_at"),
        "model": kwargs.get("model"),
        "model_revision": kwargs.get("model_revision"),
        "base_url": kwargs.get("base_url"),
        "provider": kwargs.get("provider") or ("fake" if kwargs.get("fake_llm") else "openai-compatible"),
        "experiment": kwargs.get("experiment"),
        "runtime_features": kwargs.get("runtime_features"),
        "temperature": kwargs.get("temperature"),
        "top_p": kwargs.get("top_p"),
        "top_k": extra.get("top_k"),
        "max_tokens": kwargs.get("max_tokens"),
        "seed": kwargs.get("seed"),
        "presence_penalty": kwargs.get("presence_penalty"),
        "frequency_penalty": kwargs.get("frequency_penalty"),
        "thinking_mode": kwargs.get("thinking_mode"),
        "extra_body": redact_extra_body(extra),
        "request_timeout": kwargs.get("request_timeout"),
        "repetitions": kwargs.get("repetitions"),
        "fake_llm": kwargs.get("fake_llm"),
        "include_oneshot": kwargs.get("include_oneshot"),
        "case_ids": kwargs.get("case_ids"),
        "known_experiments": sorted(EXPERIMENT_PRESETS),
        "api_key_present": kwargs.get("api_key_present"),
        "schema_version": SCHEMA_VERSION,
        "suite_version": SUITE_VERSION,
        "git_commit_sha": _git_sha(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "llm_server_version": kwargs.get("llm_server_version"),
        "methodology": "v0.4",
    }
