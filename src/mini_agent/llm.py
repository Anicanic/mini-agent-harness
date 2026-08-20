"""OpenAI-compatible LLM client with timeout and retry."""

from __future__ import annotations

import copy
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import requests

from mini_agent.config import ConfigError, LLMConfig

logger = logging.getLogger(__name__)

PROTECTED_PAYLOAD_KEYS = frozenset(
    {"model", "messages", "temperature", "top_p", "max_tokens"}
)


class LLMError(Exception):
    """Base LLM client error."""


class LLMTimeoutError(LLMError):
    """Raised when a request times out after retries."""


class LLMResponseError(LLMError):
    """Raised when the response is invalid or a non-retryable HTTP error occurs."""


class LLMProviderError(LLMResponseError):
    """Raised when the provider rejects a generation parameter."""


@dataclass
class LLMUsage:
    """Aggregated token usage across chat calls."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    calls: int = 0
    seed_supported: bool | None = None

    def add(self, usage: dict[str, Any] | None) -> None:
        self.calls += 1
        if not usage:
            return
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            value = usage.get(key)
            if value is None:
                continue
            current = getattr(self, key)
            setattr(self, key, (current or 0) + int(value))


@dataclass
class ChatResult:
    content: str
    usage: dict[str, Any] | None = None
    seed_supported: bool | None = None
    raw: dict[str, Any] = field(default_factory=dict)
    reasoning_content_present: bool = False
    reasoning_content_length: int = 0
    provider_error: str | None = None


def validate_extra_body(extra_body: dict[str, Any] | None) -> dict[str, Any]:
    """Validate extra_body does not override protected core fields."""
    body = copy.deepcopy(extra_body or {})
    if not isinstance(body, dict):
        raise ConfigError("LLMConfig.extra_body must be a dict")
    conflicts = sorted(PROTECTED_PAYLOAD_KEYS.intersection(body))
    if conflicts:
        raise ConfigError(
            "extra_body must not override core fields: " + ", ".join(conflicts)
        )
    return json.loads(json.dumps(body, ensure_ascii=False, sort_keys=True))


class LLMClient:
    """Synchronous OpenAI-compatible chat completions client."""

    def __init__(
        self,
        config: LLMConfig,
        session: requests.Session | None = None,
        sleeper: Callable[[float], None] | None = None,
    ):
        self.config = config
        self.session = session or requests.Session()
        self._sleep = sleeper or time.sleep
        self.usage = LLMUsage()
        self.last_seed_supported: bool | None = None
        self.last_result: ChatResult | None = None
        self.provider_errors: list[str] = []
        self.extra_body = validate_extra_body(config.extra_body)

    def chat(self, messages: list[dict[str, Any]]) -> str:
        """Send a chat completion request and return assistant content."""
        return self.chat_detailed(messages).content

    def build_payload(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        """Build the request payload including validated extra_body."""
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "max_tokens": self.config.max_tokens,
        }
        if self.config.seed is not None:
            payload["seed"] = self.config.seed
        if self.config.presence_penalty is not None:
            payload["presence_penalty"] = self.config.presence_penalty
        if self.config.frequency_penalty is not None:
            payload["frequency_penalty"] = self.config.frequency_penalty

        extra = validate_extra_body(self.extra_body)
        for key, value in extra.items():
            if key in PROTECTED_PAYLOAD_KEYS:
                raise ConfigError(f"extra_body cannot override core field {key!r}")
            if key in payload and payload[key] != value:
                raise ConfigError(
                    f"extra_body key {key!r} conflicts with an existing request field"
                )
            payload[key] = value
        return payload

    def chat_detailed(self, messages: list[dict[str, Any]]) -> ChatResult:
        """Send a chat completion request and return content plus metadata."""
        payload = self.build_payload(messages)
        include_seed = "seed" in payload

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        last_error: Exception | None = None
        attempts = self.config.max_retries + 1
        seed_supported: bool | None = None

        for attempt in range(attempts):
            try:
                response = self.session.post(
                    self.config.base_url,
                    json=payload,
                    headers=headers,
                    timeout=(self.config.connect_timeout, self.config.request_timeout),
                )
            except requests.Timeout as exc:
                last_error = LLMTimeoutError(f"LLM request timed out: {exc}")
                if attempt < attempts - 1:
                    self._backoff(attempt)
                    continue
                raise last_error from exc
            except requests.RequestException as exc:
                last_error = LLMError(f"LLM connection failed: {exc}")
                if attempt < attempts - 1:
                    self._backoff(attempt)
                    continue
                raise last_error from exc

            # Some backends reject unknown fields like seed with HTTP 400.
            if (
                include_seed
                and response.status_code == 400
                and "seed" in (response.text or "").lower()
            ):
                payload.pop("seed", None)
                include_seed = False
                seed_supported = False
                last_error = LLMResponseError("seed not supported; retrying without seed")
                continue

            if response.status_code in {429} or response.status_code >= 500:
                last_error = LLMError(
                    f"LLM temporary HTTP error {response.status_code}: {response.text[:200]}"
                )
                if attempt < attempts - 1:
                    self._backoff(attempt)
                    continue
                raise last_error

            if 400 <= response.status_code < 500:
                text = response.text[:500]
                lowered = text.lower()
                optional_sent = []
                if self.config.presence_penalty is not None:
                    optional_sent.append("presence_penalty")
                if self.config.frequency_penalty is not None:
                    optional_sent.append("frequency_penalty")
                optional_sent.extend(sorted(self.extra_body.keys()))
                suspected = [name for name in optional_sent if name.lower() in lowered]
                # Also treat generic "unexpected/unknown keyword" as provider param error
                # when optional params were sent.
                if not suspected and optional_sent and any(
                    token in lowered
                    for token in ("unexpected", "unknown", "invalid", "not support")
                ):
                    suspected = optional_sent
                if suspected:
                    provider_error = (
                        f"provider_error unsupported/rejected params "
                        f"{suspected}: HTTP {response.status_code}: {text}"
                    )
                    self.provider_errors.append(provider_error)
                    raise LLMProviderError(provider_error)
                raise LLMResponseError(
                    f"LLM client error {response.status_code}: {text}"
                )

            try:
                response.raise_for_status()
            except requests.HTTPError as exc:
                raise LLMResponseError(str(exc)) from exc

            try:
                data = response.json()
            except ValueError as exc:
                raise LLMResponseError("LLM response is not valid JSON") from exc

            content, reasoning_present, reasoning_len = self._extract_content(data)
            usage = data.get("usage") if isinstance(data.get("usage"), dict) else None
            if seed_supported is None and self.config.seed is not None:
                seed_supported = True
            self.usage.add(usage)
            self.usage.seed_supported = seed_supported
            self.last_seed_supported = seed_supported
            result = ChatResult(
                content=content,
                usage=usage,
                seed_supported=seed_supported,
                raw=data,
                reasoning_content_present=reasoning_present,
                reasoning_content_length=reasoning_len,
            )
            self.last_result = result
            return result

        raise LLMError(f"LLM request failed after {attempts} attempts: {last_error}")

    def _backoff(self, attempt: int) -> None:
        delay = self.config.retry_backoff_seconds * (2**attempt)
        logger.warning("LLM retry attempt=%s backoff=%.2fs", attempt + 1, delay)
        self._sleep(delay)

    @staticmethod
    def _extract_content(data: dict[str, Any]) -> tuple[str, bool, int]:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMResponseError("LLM response missing choices")
        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise LLMResponseError("LLM response missing message")

        reasoning = message.get("reasoning_content")
        reasoning_present = isinstance(reasoning, str) and bool(reasoning)
        reasoning_len = len(reasoning) if isinstance(reasoning, str) else 0

        content = message.get("content")
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise LLMResponseError("LLM response message.content must be a string")
        # Never splice reasoning_content into the actionable content.
        return content, reasoning_present, reasoning_len


def chat(messages: list[dict[str, Any]], config: LLMConfig | None = None) -> str:
    """Convenience wrapper using default or provided config."""
    from mini_agent.config import load_config

    cfg = config or load_config().llm
    return LLMClient(cfg).chat(messages)
