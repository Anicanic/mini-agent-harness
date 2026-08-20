"""Protocol probe against an OpenAI-compatible endpoint."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import requests

from evals.llm_params import merge_extra_body, redact_extra_body
from mini_agent.config import LLMConfig
from mini_agent.llm import LLMClient, LLMError
from mini_agent.normalizer import ParseError, parse_model_action


PROBE_SYSTEM = (
    "You are a protocol probe. Respond with exactly one JSON object and nothing else."
)
PROBE_USER = (
    'Reply with exactly this JSON object:\n'
    '{"type":"final","answer":"probe_ok"}'
)


@dataclass
class ProbeResult:
    http_connection: str
    model_found: str
    response_received: str
    content_present: str
    json_parsed: str
    schema_valid: str
    thinking_content_detected: str
    latency_ms: float | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    details: dict[str, Any] = field(default_factory=dict)
    passed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def render(self) -> str:
        lines = [
            "Mini Agent Protocol Probe",
            f"HTTP connection: {self.http_connection}",
            f"Model found: {self.model_found}",
            f"Response received: {self.response_received}",
            f"Content present: {self.content_present}",
            f"JSON parsed: {self.json_parsed}",
            f"Schema valid: {self.schema_valid}",
            f"Thinking content detected: {self.thinking_content_detected}",
            f"Latency: {self.latency_ms if self.latency_ms is not None else 'n/a'} ms",
            f"Token usage: prompt={self.prompt_tokens} "
            f"completion={self.completion_tokens} total={self.total_tokens}",
            f"Overall: {'PASS' if self.passed else 'FAIL'}",
        ]
        if self.details:
            lines.append("Details:")
            lines.append(json.dumps(self.details, ensure_ascii=False, indent=2, sort_keys=True))
        return "\n".join(lines)


def _normalize_chat_url(base_url: str) -> str:
    url = base_url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return url + "/chat/completions"
    return url + "/v1/chat/completions"


def _models_url(chat_url: str) -> str:
    if chat_url.endswith("/chat/completions"):
        return chat_url[: -len("/chat/completions")] + "/models"
    return chat_url.rstrip("/") + "/models"


def run_probe(
    *,
    model: str,
    base_url: str,
    api_key: str | None = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 256,
    seed: int | None = 0,
    presence_penalty: float | None = None,
    frequency_penalty: float | None = None,
    extra_body: dict[str, Any] | None = None,
    thinking_mode: str = "default",
    request_timeout: float = 60.0,
) -> ProbeResult:
    """Run a single no-side-effect protocol probe."""
    chat_url = _normalize_chat_url(base_url)
    merged_extra = merge_extra_body(extra_body=extra_body or {}, thinking_mode=thinking_mode)
    details: dict[str, Any] = {
        "model": model,
        "base_url": chat_url,
        "thinking_mode": thinking_mode,
        "extra_body": redact_extra_body(merged_extra),
    }

    http_connection = "FAIL"
    model_found = "FAIL"
    response_received = "FAIL"
    content_present = "FAIL"
    json_parsed = "FAIL"
    schema_valid = "FAIL"
    thinking_detected = "NO"
    latency_ms: float | None = None
    prompt_tokens = completion_tokens = total_tokens = None

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    # Connectivity / model listing (best-effort).
    try:
        models_resp = requests.get(
            _models_url(chat_url),
            headers=headers,
            timeout=(5.0, min(request_timeout, 15.0)),
        )
        http_connection = "PASS" if models_resp.status_code < 500 else "FAIL"
        if models_resp.status_code == 200:
            data = models_resp.json()
            ids = []
            if isinstance(data, dict):
                for item in data.get("data") or []:
                    if isinstance(item, dict) and item.get("id"):
                        ids.append(item["id"])
            if model in ids or not ids:
                # Some servers omit /models detail; treat reachable 200 as soft pass.
                model_found = "PASS" if (model in ids or models_resp.status_code == 200) else "FAIL"
            details["models_seen"] = ids[:20]
        elif models_resp.status_code in {404, 405}:
            # Endpoint may not implement /models; connection still OK if chat works.
            http_connection = "PASS"
            model_found = "UNKNOWN"
        else:
            details["models_http_status"] = models_resp.status_code
    except requests.RequestException as exc:
        details["models_error"] = str(exc)

    cfg = LLMConfig(
        base_url=chat_url,
        model=model,
        api_key=api_key,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        seed=seed,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
        extra_body=merged_extra,
        request_timeout=request_timeout,
        max_retries=0,
        retry_backoff_seconds=0.0,
    )
    client = LLMClient(cfg)
    messages = [
        {"role": "system", "content": PROBE_SYSTEM},
        {"role": "user", "content": PROBE_USER},
    ]
    started = time.perf_counter()
    try:
        result = client.chat_detailed(messages)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        response_received = "PASS"
        http_connection = "PASS"
        if model_found == "FAIL":
            model_found = "PASS"  # chat succeeded for this model id
        content = result.content or ""
        if content.strip():
            content_present = "PASS"
        if result.reasoning_content_present:
            thinking_detected = "YES"
            details["reasoning_content_length"] = result.reasoning_content_length
        if result.usage:
            prompt_tokens = result.usage.get("prompt_tokens")
            completion_tokens = result.usage.get("completion_tokens")
            total_tokens = result.usage.get("total_tokens")
        details["raw_content_preview"] = content[:300]
        try:
            action = parse_model_action(content)
            json_parsed = "PASS"
            if action.type == "final" and action.answer == "probe_ok":
                schema_valid = "PASS"
            else:
                details["parsed_action"] = {
                    "type": action.type,
                    "answer": action.answer,
                }
        except ParseError as exc:
            details["parse_error"] = str(exc)
    except LLMError as exc:
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        details["llm_error"] = str(exc)
        if "connection" in str(exc).lower():
            http_connection = "FAIL"
        else:
            http_connection = "PASS"
            response_received = "FAIL"
    except requests.RequestException as exc:
        details["request_error"] = str(exc)

    passed = all(
        value == "PASS"
        for value in (
            http_connection,
            model_found if model_found != "UNKNOWN" else "PASS",
            response_received,
            content_present,
            json_parsed,
            schema_valid,
        )
    )
    return ProbeResult(
        http_connection=http_connection,
        model_found=model_found if model_found != "UNKNOWN" else "PASS",
        response_received=response_received,
        content_present=content_present,
        json_parsed=json_parsed,
        schema_valid=schema_valid,
        thinking_content_detected=thinking_detected,
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        details=details,
        passed=passed,
    )
