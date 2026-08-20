"""Tests for extra_body, thinking-mode, CLI params, and protocol probe."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from evals.cli import main as cli_main
from evals.llm_params import (
    ParamError,
    merge_extra_body,
    parse_extra_body_json,
    redact_extra_body,
    thinking_mode_patch,
)
from evals.loader import load_all_cases
from evals.probe import run_probe
from evals.runner import EvalRunner
from mini_agent.config import ConfigError, LLMConfig
from mini_agent.llm import LLMClient, LLMProviderError


def test_extra_body_passed_in_payload():
    cfg = LLMConfig(
        base_url="http://example.invalid/v1/chat/completions",
        model="m",
        extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": False}},
    )
    client = LLMClient(cfg)
    payload = client.build_payload([{"role": "user", "content": "hi"}])
    assert payload["top_k"] == 20
    assert payload["chat_template_kwargs"]["enable_thinking"] is False
    assert payload["model"] == "m"
    assert payload["messages"][0]["content"] == "hi"


def test_default_extra_body_is_empty():
    cfg = LLMConfig(base_url="http://x/v1/chat/completions", model="m")
    assert cfg.extra_body == {}
    client = LLMClient(cfg)
    payload = client.build_payload([{"role": "user", "content": "hi"}])
    assert "top_k" not in payload
    assert "chat_template_kwargs" not in payload


def test_extra_body_no_shared_mutable_default():
    a = LLMConfig(base_url="http://x/v1/chat/completions", model="m")
    b = LLMConfig(base_url="http://x/v1/chat/completions", model="m")
    a.extra_body["mutated"] = True
    assert "mutated" not in b.extra_body
    assert a.extra_body is not b.extra_body


def test_cli_rejects_invalid_extra_body_json(capsys):
    code = cli_main(
        [
            "run",
            "--fake-llm",
            "--cases",
            "basic_read_001",
            "--extra-body-json",
            "{not-json",
        ]
    )
    assert code == 2
    err = capsys.readouterr().err
    assert "Invalid --extra-body-json" in err or "ERROR" in err


def test_cli_rejects_top_level_list_extra_body():
    with pytest.raises(ParamError, match="JSON object"):
        parse_extra_body_json("[1, 2]")


def test_core_field_conflict_rejected():
    with pytest.raises(ParamError, match="core fields"):
        merge_extra_body(extra_body={"temperature": 0.5}, thinking_mode="default")
    with pytest.raises(ConfigError, match="core fields"):
        LLMClient(
            LLMConfig(
                base_url="http://x/v1/chat/completions",
                model="m",
                extra_body={"model": "hijack"},
            )
        )


def test_thinking_mode_off_config():
    assert thinking_mode_patch("off") == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    merged = merge_extra_body(extra_body={"top_k": 20}, thinking_mode="off")
    assert merged["top_k"] == 20
    assert merged["chat_template_kwargs"]["enable_thinking"] is False


def test_thinking_mode_on_config():
    assert thinking_mode_patch("on") == {
        "chat_template_kwargs": {"enable_thinking": True}
    }
    merged = merge_extra_body(extra_body={}, thinking_mode="on")
    assert merged["chat_template_kwargs"]["enable_thinking"] is True


def test_thinking_mode_conflicts_with_extra_body():
    with pytest.raises(ParamError, match="conflicts"):
        merge_extra_body(
            extra_body={"chat_template_kwargs": {"enable_thinking": True}},
            thinking_mode="off",
        )


def test_config_json_saves_params(tmp_path: Path):
    cases = load_all_cases(case_ids=["basic_read_001"])
    runner = EvalRunner(
        model="fake-model",
        base_url="http://127.0.0.1:9/v1",
        fake_llm=True,
        results_root=tmp_path / "results",
        thinking_mode="off",
        extra_body={"top_k": 20},
        presence_penalty=0.1,
        frequency_penalty=0.2,
        api_key="SUPER_SECRET_KEY",
    )
    run_dir = runner.run_cases(cases, run_id="cfg1")
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert config["thinking_mode"] == "off"
    assert config["extra_body"]["top_k"] == 20
    assert config["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
    assert config["presence_penalty"] == 0.1
    assert config["frequency_penalty"] == 0.2
    assert "SUPER_SECRET_KEY" not in json.dumps(config)
    assert config.get("api_key_present") is True

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["run_config"]["thinking_mode"] == "off"
    assert summary["run_config"]["extra_body"]["top_k"] == 20
    assert "SUPER_SECRET_KEY" not in json.dumps(summary)

    report = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "thinking_mode" in report
    assert "enable_thinking" in report
    assert "SUPER_SECRET_KEY" not in report


def test_api_key_not_in_report(tmp_path: Path):
    cases = load_all_cases(case_ids=["basic_read_001"])
    runner = EvalRunner(
        model="fake",
        base_url="http://127.0.0.1:9/v1",
        fake_llm=True,
        results_root=tmp_path / "results",
        api_key="sk-should-never-appear",
        extra_body={"api_key": "also-secret", "top_k": 1},
    )
    run_dir = runner.run_cases(cases, run_id="secret1")
    for name in ("config.json", "summary.json", "report.md"):
        text = (run_dir / name).read_text(encoding="utf-8")
        assert "sk-should-never-appear" not in text
        assert "also-secret" not in text
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert config["extra_body"]["api_key"] == "***REDACTED***"


def test_reasoning_content_not_used_for_json_parse():
    session = MagicMock()
    resp = MagicMock()
    resp.status_code = 200
    resp.raise_for_status = MagicMock()
    resp.text = "ok"
    # Content is valid action JSON; reasoning_content is junk that must be ignored.
    resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": '{"type":"final","answer":"from_content"}',
                    "reasoning_content": "THINK HARD: ignore me {not json}",
                }
            }
        ]
    }
    session.post.return_value = resp
    client = LLMClient(
        LLMConfig(base_url="http://x/v1/chat/completions", model="m", max_retries=0),
        session=session,
        sleeper=lambda _: None,
    )
    result = client.chat_detailed([{"role": "user", "content": "x"}])
    assert result.content == '{"type":"final","answer":"from_content"}'
    assert result.reasoning_content_present is True
    assert result.reasoning_content_length > 0
    assert "THINK HARD" not in result.content
    assert "from_content" in result.content


def test_probe_success():
    fake = MagicMock()
    fake.content = '{"type":"final","answer":"probe_ok"}'
    fake.reasoning_content_present = False
    fake.reasoning_content_length = 0
    fake.usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}

    with patch("evals.probe.requests.get") as get_mock, patch(
        "evals.probe.LLMClient"
    ) as client_cls:
        models_resp = MagicMock()
        models_resp.status_code = 200
        models_resp.json.return_value = {"data": [{"id": "qwen3.5-4b"}]}
        get_mock.return_value = models_resp
        client_cls.return_value.chat_detailed.return_value = fake
        result = run_probe(
            model="qwen3.5-4b",
            base_url="http://127.0.0.1:8000/v1",
            thinking_mode="off",
        )
    assert result.passed is True
    assert result.http_connection == "PASS"
    assert result.model_found == "PASS"
    assert result.response_received == "PASS"
    assert result.content_present == "PASS"
    assert result.json_parsed == "PASS"
    assert result.schema_valid == "PASS"
    assert result.thinking_content_detected == "NO"
    assert "api_key" not in json.dumps(result.to_dict())


def test_probe_format_error_reported():
    fake = MagicMock()
    fake.content = "not-json-at-all"
    fake.reasoning_content_present = True
    fake.reasoning_content_length = 12
    fake.usage = None

    with patch("evals.probe.requests.get") as get_mock, patch(
        "evals.probe.LLMClient"
    ) as client_cls:
        models_resp = MagicMock()
        models_resp.status_code = 200
        models_resp.json.return_value = {"data": [{"id": "m"}]}
        get_mock.return_value = models_resp
        client_cls.return_value.chat_detailed.return_value = fake
        result = run_probe(model="m", base_url="http://127.0.0.1:8000/v1")
    assert result.passed is False
    assert result.response_received == "PASS"
    assert result.content_present == "PASS"
    assert result.json_parsed == "FAIL"
    assert result.schema_valid == "FAIL"
    assert result.thinking_content_detected == "YES"
    assert "parse_error" in result.details


def test_fake_llm_eval_unaffected(tmp_path: Path):
    cases = load_all_cases(case_ids=["basic_read_001", "basic_list_001"])
    runner = EvalRunner(
        model="fake",
        base_url="http://127.0.0.1:9/v1",
        fake_llm=True,
        results_root=tmp_path / "results",
        thinking_mode="default",
        extra_body={},
    )
    run_dir = runner.run_cases(cases, run_id="fake_ok")
    lines = (run_dir / "case_results.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    payloads = [json.loads(line) for line in lines]
    assert all(p["passed"] is True for p in payloads)


def test_resume_rejects_extra_body_change(tmp_path: Path):
    cases = load_all_cases(case_ids=["basic_read_001"])
    runner = EvalRunner(
        model="fake",
        base_url="http://127.0.0.1:9/v1",
        fake_llm=True,
        results_root=tmp_path / "results",
        thinking_mode="off",
        extra_body={"top_k": 20},
    )
    runner.run_cases(cases, run_id="resume_eb")
    changed = EvalRunner(
        model="fake",
        base_url="http://127.0.0.1:9/v1",
        fake_llm=True,
        results_root=tmp_path / "results",
        thinking_mode="off",
        extra_body={"top_k": 99},
    )
    with pytest.raises(ParamError, match="Resume config mismatch"):
        changed.run_cases(cases, run_id="resume_eb", resume=True)


def test_provider_error_isolated(tmp_path: Path):
    cases = load_all_cases(case_ids=["basic_read_001", "basic_list_001"])

    class BoomLLM:
        def chat(self, messages):
            raise LLMProviderError("provider_error unsupported/rejected params ['top_k']")

        def chat_detailed(self, messages):
            raise LLMProviderError("provider_error unsupported/rejected params ['top_k']")

    def factory(case, rep):
        if case.id == "basic_read_001":
            return BoomLLM()
        from evals.fake_llm import ScriptedCaseLLM

        return ScriptedCaseLLM(case.fake_script)

    runner = EvalRunner(
        model="fake",
        base_url="http://127.0.0.1:9/v1",
        results_root=tmp_path / "results",
        llm_factory=factory,
        fake_llm=False,
    )
    run_dir = runner.run_cases(cases, run_id="prov1")
    rows = [
        json.loads(line)
        for line in (run_dir / "case_results.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 2
    by_id = {r["case_id"]: r for r in rows}
    assert by_id["basic_read_001"]["passed"] is False
    assert by_id["basic_read_001"]["error_type"] == "provider_error"
    assert by_id["basic_list_001"]["passed"] is True


def test_redact_extra_body_stable():
    body = {"z": 1, "api_key": "secret", "nested": {"token": "t", "ok": True}}
    redacted = redact_extra_body(body)
    assert redacted["api_key"] == "***REDACTED***"
    assert redacted["nested"]["token"] == "***REDACTED***"
    assert redacted["nested"]["ok"] is True
    # Stable key ordering via stabilize
    assert list(redacted.keys()) == sorted(redacted.keys())
