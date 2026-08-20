from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import requests

from mini_agent.config import LLMConfig
from mini_agent.llm import LLMClient, LLMError, LLMResponseError, LLMTimeoutError


def _config(**kwargs) -> LLMConfig:
    base = dict(
        base_url="http://example.invalid/v1/chat/completions",
        model="m",
        max_retries=2,
        retry_backoff_seconds=0.0,
        connect_timeout=0.1,
        request_timeout=0.1,
    )
    base.update(kwargs)
    return LLMConfig(**base)


def _ok_response(content: str = "hello"):
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {
        "choices": [{"message": {"content": content}}],
    }
    resp.raise_for_status = MagicMock()
    resp.text = "ok"
    return resp


def test_normal_response():
    session = MagicMock()
    session.post.return_value = _ok_response("hi")
    client = LLMClient(_config(), session=session, sleeper=lambda _: None)
    assert client.chat([{"role": "user", "content": "x"}]) == "hi"
    session.post.assert_called_once()


def test_timeout_retries_then_raises():
    session = MagicMock()
    session.post.side_effect = requests.Timeout("slow")
    client = LLMClient(_config(max_retries=2), session=session, sleeper=lambda _: None)
    with pytest.raises(LLMTimeoutError):
        client.chat([{"role": "user", "content": "x"}])
    assert session.post.call_count == 3


def test_429_retries():
    bad = MagicMock()
    bad.status_code = 429
    bad.text = "rate limited"
    session = MagicMock()
    session.post.side_effect = [bad, bad, _ok_response("ok")]
    client = LLMClient(_config(max_retries=2), session=session, sleeper=lambda _: None)
    assert client.chat([{"role": "user", "content": "x"}]) == "ok"
    assert session.post.call_count == 3


def test_500_retries_exhausted():
    bad = MagicMock()
    bad.status_code = 500
    bad.text = "boom"
    session = MagicMock()
    session.post.return_value = bad
    client = LLMClient(_config(max_retries=1), session=session, sleeper=lambda _: None)
    with pytest.raises(LLMError):
        client.chat([{"role": "user", "content": "x"}])
    assert session.post.call_count == 2


def test_400_no_retry():
    bad = MagicMock()
    bad.status_code = 400
    bad.text = "bad request"
    session = MagicMock()
    session.post.return_value = bad
    client = LLMClient(_config(max_retries=5), session=session, sleeper=lambda _: None)
    with pytest.raises(LLMResponseError):
        client.chat([{"role": "user", "content": "x"}])
    assert session.post.call_count == 1


def test_invalid_response_shape():
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {"choices": []}
    resp.raise_for_status = MagicMock()
    resp.text = "{}"
    session = MagicMock()
    session.post.return_value = resp
    client = LLMClient(_config(), session=session, sleeper=lambda _: None)
    with pytest.raises(LLMResponseError):
        client.chat([{"role": "user", "content": "x"}])
