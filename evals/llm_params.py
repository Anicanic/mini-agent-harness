"""Helpers for Eval LLM generation parameters and extra_body."""

from __future__ import annotations

import copy
import json
import re
from typing import Any

PROTECTED_PAYLOAD_KEYS = frozenset(
    {"model", "messages", "temperature", "top_p", "max_tokens"}
)

SENSITIVE_KEY_RE = re.compile(
    r"(api[_-]?key|authorization|token|password|secret|credential)",
    re.IGNORECASE,
)


class ParamError(ValueError):
    """Raised when CLI/runtime generation parameters are invalid."""


def parse_extra_body_json(raw: str | None) -> dict[str, Any]:
    """Parse --extra-body-json. Empty/None -> {}."""
    if raw is None or raw.strip() == "":
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ParamError(f"Invalid --extra-body-json: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise ParamError("--extra-body-json must be a JSON object at the top level")
    return data


def thinking_mode_patch(mode: str) -> dict[str, Any]:
    """Return extra_body fragment for --thinking-mode."""
    normalized = (mode or "default").strip().lower()
    if normalized == "default":
        return {}
    if normalized == "off":
        return {"chat_template_kwargs": {"enable_thinking": False}}
    if normalized == "on":
        return {"chat_template_kwargs": {"enable_thinking": True}}
    raise ParamError("--thinking-mode must be one of: off, on, default")


def _get_enable_thinking(extra_body: dict[str, Any]) -> Any:
    kwargs = extra_body.get("chat_template_kwargs")
    if isinstance(kwargs, dict) and "enable_thinking" in kwargs:
        return kwargs.get("enable_thinking")
    return None


def merge_extra_body(
    *,
    extra_body: dict[str, Any] | None,
    thinking_mode: str = "default",
) -> dict[str, Any]:
    """Merge thinking-mode into extra_body with conflict checks.

    Raises ParamError if thinking-mode conflicts with enable_thinking in extra_body,
    or if extra_body tries to set protected core fields.
    """
    body = copy.deepcopy(extra_body or {})
    if not isinstance(body, dict):
        raise ParamError("extra_body must be a dict")

    conflicts = sorted(PROTECTED_PAYLOAD_KEYS.intersection(body))
    if conflicts:
        raise ParamError(
            "extra_body must not override core fields: "
            + ", ".join(conflicts)
        )

    patch = thinking_mode_patch(thinking_mode)
    if not patch:
        return stabilize_jsonable(body)

    existing = _get_enable_thinking(body)
    wanted = patch["chat_template_kwargs"]["enable_thinking"]
    if existing is not None and bool(existing) != bool(wanted):
        raise ParamError(
            f"--thinking-mode={thinking_mode} conflicts with "
            f"extra_body.chat_template_kwargs.enable_thinking={existing!r}"
        )

    kwargs = body.get("chat_template_kwargs")
    if kwargs is None:
        body["chat_template_kwargs"] = {"enable_thinking": wanted}
    elif isinstance(kwargs, dict):
        kwargs = dict(kwargs)
        kwargs["enable_thinking"] = wanted
        body["chat_template_kwargs"] = kwargs
    else:
        raise ParamError("extra_body.chat_template_kwargs must be an object")

    return stabilize_jsonable(body)


def stabilize_jsonable(value: Any) -> Any:
    """Return a JSON-stable deep copy (sorted object keys via dump/load)."""
    return json.loads(json.dumps(value, ensure_ascii=False, sort_keys=True))


def redact_extra_body(extra_body: dict[str, Any] | None) -> dict[str, Any]:
    """Redact sensitive-looking keys for reports/config dumps."""

    def _walk(node: Any) -> Any:
        if isinstance(node, dict):
            out = {}
            for key, val in node.items():
                if SENSITIVE_KEY_RE.search(str(key)):
                    out[key] = "***REDACTED***"
                else:
                    out[key] = _walk(val)
            return out
        if isinstance(node, list):
            return [_walk(item) for item in node]
        return node

    return stabilize_jsonable(_walk(extra_body or {}))


def stable_dumps(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2)
