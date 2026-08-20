"""Multi-step Agent Runtime loop with safeguards and tracing."""

from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from mini_agent.config import AppConfig, load_config
from mini_agent.dispatcher import ToolDispatcher, create_dispatcher
from mini_agent.llm import ChatResult, LLMClient, LLMError
from mini_agent.loop_detection import (
    RUNTIME_LOOP_WARNING,
    action_fingerprint,
    evaluate_limits,
    evaluate_repetition,
)
from mini_agent.models import AgentState, AgentStatus, AgentStep, ToolResult
from mini_agent.normalizer import ParseError, parse_model_action
from mini_agent.prompts import build_system_prompt
from mini_agent.tracing import TraceStore
from mini_agent.truncation import truncate_tool_output

logger = logging.getLogger(__name__)

RAW_RESPONSE_UI_CHARS = 400
RAW_RESPONSE_TRACE_CHARS = 2000


class ChatModel(Protocol):
    def chat(self, messages: list[dict[str, Any]]) -> str: ...


def utc_now_iso() -> str:
    """Return current UTC time in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _append_ui_trace(state: AgentState, item: dict[str, Any]) -> None:
    state.ui_trace.append(item)


def _invoke_chat_model(chat_model: ChatModel, messages: list[dict[str, Any]]) -> ChatResult:
    """Call chat_detailed when available; never use reasoning_content for actions."""
    detailed = getattr(chat_model, "chat_detailed", None)
    if callable(detailed):
        result = detailed(messages)
        if isinstance(result, ChatResult):
            return result
    content = chat_model.chat(messages)
    return ChatResult(content=content or "")


def _persist_raw_response(
    content: str,
    *,
    output_dir: Path,
    task_id: str,
    step_index: int,
    max_chars: int = RAW_RESPONSE_TRACE_CHARS,
) -> tuple[str, str | None]:
    """Return (possibly truncated content, optional full dump path)."""
    if content is None:
        content = ""
    if len(content) <= max_chars:
        return content, None
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{task_id}_step{step_index}_raw_llm.txt"
    counter = 1
    while path.exists():
        path = output_dir / f"{task_id}_step{step_index}_raw_llm_{counter}.txt"
        counter += 1
    path.write_text(content, encoding="utf-8")
    head = content[: max_chars // 2]
    tail = content[-(max_chars // 2) :]
    truncated = (
        f"{head}\n\n[raw response truncated; full saved to {path}]\n\n{tail}"
    )
    return truncated, str(path)


def _tool_result_for_ui(tool_name: str, arguments: dict[str, Any], result: ToolResult) -> dict:
    payload = result.to_observation_dict()
    payload["tool"] = tool_name
    payload["arguments"] = arguments
    return payload


def _sync_llm_usage(state: AgentState, chat_model: ChatModel) -> None:
    usage = getattr(chat_model, "usage", None)
    if usage is None:
        return
    state.llm_call_count = int(getattr(usage, "calls", state.llm_call_count) or 0)
    state.prompt_tokens = getattr(usage, "prompt_tokens", None)
    state.completion_tokens = getattr(usage, "completion_tokens", None)


def _finalize(
    state: AgentState,
    status: AgentStatus,
    *,
    final_answer: str | None = None,
    failure_reason: str | None = None,
    trace_store: TraceStore,
    chat_model: ChatModel | None = None,
) -> dict[str, Any]:
    state.status = status
    state.finished_at = utc_now_iso()
    state.final_answer = final_answer
    state.failure_reason = failure_reason
    state.step_count = len(state.steps)
    if chat_model is not None:
        _sync_llm_usage(state, chat_model)

    path = trace_store.save(state)

    ok = status == AgentStatus.SUCCEEDED
    response: dict[str, Any] = {
        "ok": ok,
        "answer": final_answer if ok else None,
        "error": None if ok else (failure_reason or status.value),
        "status": status.value,
        "task_id": state.task_id,
        "trace": state.ui_trace,
        "log_file": path,
        "state": state.to_dict(),
    }
    if not ok and final_answer:
        response["answer"] = final_answer
    return response


def run_agent(
    user_input: str,
    config: AppConfig | None = None,
    llm: ChatModel | None = None,
    dispatcher: ToolDispatcher | None = None,
    task_id: str | None = None,
) -> dict[str, Any]:
    """Run the agent loop for a single user goal.

    Returns a Web-UI-compatible result dict while also persisting structured
    AgentState traces under ``config.agent.trace_dir``.
    """
    cfg = config or load_config()
    cfg.ensure_directories()
    features = cfg.agent.features

    workspace = Path(cfg.agent.workspace_root).resolve()
    if not workspace.exists():
        raise FileNotFoundError(f"Workspace does not exist: {workspace}")

    chat_model: ChatModel = llm or LLMClient(cfg.llm)
    tool_dispatcher = dispatcher or create_dispatcher(
        workspace=workspace,
        tools_config_path=cfg.agent.tools_config_path,
        shell_timeout=cfg.agent.shell_timeout,
        allow_shell_string=cfg.agent.allow_shell_string,
        max_tool_output_chars=cfg.agent.max_tool_output_chars,
    )
    trace_store = TraceStore(cfg.agent.trace_dir)
    output_dir = Path(cfg.agent.trace_dir) / "tool_outputs"

    task_id = task_id or uuid.uuid4().hex[:12]
    started_mono = time.monotonic()
    system_prompt = build_system_prompt(cfg.agent.tools_config_path)

    state = AgentState(
        task_id=task_id,
        goal=user_input,
        status=AgentStatus.RUNNING,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ],
        steps=[],
        step_count=0,
        tool_call_count=0,
        started_at=utc_now_iso(),
        finished_at=None,
        final_answer=None,
        failure_reason=None,
    )
    trace_store.save(state)
    logger.info("task_id=%s started goal=%r", task_id, user_input)

    parse_failures = 0
    max_parse_retries = cfg.agent.max_parse_retries if features.format_repair_enabled else 0

    while True:
        elapsed = time.monotonic() - started_mono
        limit = evaluate_limits(
            step_count=len(state.steps),
            tool_call_count=state.tool_call_count,
            elapsed_seconds=elapsed,
            max_steps=cfg.agent.max_steps,
            max_tool_calls=cfg.agent.max_tool_calls,
            max_runtime_seconds=cfg.agent.max_runtime_seconds,
        )
        if limit.should_stop:
            logger.warning("task_id=%s stop reason=%s", task_id, limit.reason)
            return _finalize(
                state,
                AgentStatus.STOPPED,
                failure_reason=limit.reason,
                trace_store=trace_store,
                chat_model=chat_model,
            )

        step_index = len(state.steps) + 1
        step_started = utc_now_iso()
        step_t0 = time.perf_counter()

        try:
            chat_result = _invoke_chat_model(chat_model, state.messages)
            llm_output = chat_result.content or ""
            state.llm_call_count += 1
            _sync_llm_usage(state, chat_model)
        except LLMError as exc:
            logger.exception("task_id=%s LLM error", task_id)
            reason = str(exc)
            if reason.startswith("provider_error") or "provider_error" in reason:
                failure = f"provider_error: {exc}"
            else:
                failure = f"llm_error: {exc}"
            return _finalize(
                state,
                AgentStatus.FAILED,
                failure_reason=failure,
                trace_store=trace_store,
                chat_model=chat_model,
            )

        raw_for_trace, raw_full_path = _persist_raw_response(
            llm_output,
            output_dir=output_dir,
            task_id=task_id,
            step_index=step_index,
        )
        # Web UI gets a short preview only (no reasoning dump).
        _append_ui_trace(
            state,
            {
                "step": step_index,
                "type": "llm_output",
                "content": llm_output[:RAW_RESPONSE_UI_CHARS],
                "truncated": len(llm_output) > RAW_RESPONSE_UI_CHARS,
                "reasoning_content_present": chat_result.reasoning_content_present,
            },
        )

        format_repair_attempted = False
        try:
            action = parse_model_action(
                llm_output,
                allow_aliases=features.normalizer_enabled,
            )
            parse_failures = 0
            parsed_action_dict = {
                "type": action.type,
                "tool": action.tool,
                "arguments": action.arguments,
                "answer": action.answer,
                "content": action.content,
            }
        except ParseError as exc:
            parse_failures += 1
            state.parse_error_count += 1
            format_repair_attempted = parse_failures <= max_parse_retries
            logger.warning("task_id=%s parse error: %s", task_id, exc)
            err_step = AgentStep(
                index=step_index,
                action="parse_error",
                arguments={},
                observation=ToolResult.fail("invalid_arguments", str(exc)),
                started_at=step_started,
                finished_at=utc_now_iso(),
                duration_ms=round((time.perf_counter() - step_t0) * 1000, 2),
                action_fingerprint=action_fingerprint("parse_error", {"error": str(exc)}),
                error=str(exc),
                raw_llm_output=llm_output,
                raw_response_content=raw_for_trace,
                raw_response_full_path=raw_full_path,
                parsed_action=None,
                parse_error=str(exc),
                format_repair_attempted=format_repair_attempted,
                reasoning_content_present=chat_result.reasoning_content_present,
                reasoning_content_length=chat_result.reasoning_content_length,
            )
            state.steps.append(err_step)
            _append_ui_trace(
                state,
                {
                    "step": step_index,
                    "type": "parse_error",
                    "content": str(exc),
                },
            )
            trace_store.save(state)

            if parse_failures <= max_parse_retries:
                state.messages.append({"role": "assistant", "content": llm_output})
                if features.error_feedback_enabled:
                    state.messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous output was not valid JSON action format. "
                                f"Error: {exc}. "
                                'Respond with exactly one JSON object of type '
                                '"tool_call", "final", or "thought".'
                            ),
                        }
                    )
                else:
                    state.messages.append(
                        {
                            "role": "user",
                            "content": "Previous output was invalid. Try again.",
                        }
                    )
                continue

            return _finalize(
                state,
                AgentStatus.FAILED,
                failure_reason=f"parse_error: {exc}",
                trace_store=trace_store,
                chat_model=chat_model,
            )

        if action.type == "thought":
            step = AgentStep(
                index=step_index,
                action="thought",
                arguments={},
                observation=None,
                started_at=step_started,
                finished_at=utc_now_iso(),
                duration_ms=round((time.perf_counter() - step_t0) * 1000, 2),
                action_fingerprint=action_fingerprint("thought", {"content": action.content}),
                thought=action.content,
                raw_llm_output=llm_output,
                raw_response_content=raw_for_trace,
                raw_response_full_path=raw_full_path,
                parsed_action=parsed_action_dict,
                parse_error=None,
                format_repair_attempted=False,
                reasoning_content_present=chat_result.reasoning_content_present,
                reasoning_content_length=chat_result.reasoning_content_length,
            )
            state.steps.append(step)
            _append_ui_trace(
                state,
                {"step": step_index, "type": "thought", "content": action.content},
            )
            state.messages.append({"role": "assistant", "content": llm_output})
            trace_store.save(state)
            continue

        if action.type == "final":
            step = AgentStep(
                index=step_index,
                action="final",
                arguments={"answer": action.answer},
                observation=None,
                started_at=step_started,
                finished_at=utc_now_iso(),
                duration_ms=round((time.perf_counter() - step_t0) * 1000, 2),
                action_fingerprint=action_fingerprint("final", {"answer": action.answer}),
                raw_llm_output=llm_output,
                raw_response_content=raw_for_trace,
                raw_response_full_path=raw_full_path,
                parsed_action=parsed_action_dict,
                parse_error=None,
                format_repair_attempted=False,
                reasoning_content_present=chat_result.reasoning_content_present,
                reasoning_content_length=chat_result.reasoning_content_length,
            )
            state.steps.append(step)
            _append_ui_trace(
                state,
                {
                    "step": step_index,
                    "type": "final_answer",
                    "answer": action.answer,
                },
            )
            state.messages.append({"role": "assistant", "content": llm_output})
            return _finalize(
                state,
                AgentStatus.SUCCEEDED,
                final_answer=action.answer or "",
                trace_store=trace_store,
                chat_model=chat_model,
            )

        if action.type == "tool_call":
            tool_name = action.tool or ""
            arguments = action.arguments or {}
            fingerprint = action_fingerprint(tool_name, arguments)

            provisional = AgentStep(
                index=step_index,
                action=tool_name,
                arguments=arguments,
                observation=None,
                started_at=step_started,
                finished_at=None,
                duration_ms=None,
                action_fingerprint=fingerprint,
            )
            if features.loop_detection_enabled:
                pre = evaluate_repetition(
                    state.steps + [provisional],
                    max_repeated_actions=cfg.agent.max_repeated_actions,
                    max_repeated_observations=cfg.agent.max_repeated_observations,
                    warning_already_issued=state.loop_warning_issued,
                )
                if pre.should_stop:
                    state.repeated_action_triggered = True
                    state.steps.append(provisional)
                    return _finalize(
                        state,
                        AgentStatus.STOPPED,
                        failure_reason=pre.reason or "repeated_action_limit_exceeded",
                        trace_store=trace_store,
                        chat_model=chat_model,
                    )

            result = tool_dispatcher.dispatch(tool_name, arguments)

            if features.output_truncation_enabled:
                truncated = truncate_tool_output(
                    content=result.content,
                    max_chars=cfg.agent.max_tool_output_chars,
                    output_dir=output_dir,
                    task_id=task_id,
                    step_index=step_index,
                )
                result.content = truncated.content
                result.truncated = truncated.truncated or result.truncated
                result.full_output_path = truncated.full_output_path or result.full_output_path

            state.tool_call_count += 1
            step = AgentStep(
                index=step_index,
                action=tool_name,
                arguments=arguments,
                observation=result,
                started_at=step_started,
                finished_at=utc_now_iso(),
                duration_ms=round((time.perf_counter() - step_t0) * 1000, 2),
                action_fingerprint=fingerprint,
                error=result.error_message if not result.success else None,
                raw_llm_output=llm_output,
                raw_response_content=raw_for_trace,
                raw_response_full_path=raw_full_path,
                parsed_action=parsed_action_dict,
                parse_error=None,
                format_repair_attempted=False,
                reasoning_content_present=chat_result.reasoning_content_present,
                reasoning_content_length=chat_result.reasoning_content_length,
            )
            state.steps.append(step)

            ui_result = _tool_result_for_ui(tool_name, arguments, result)
            if not features.error_feedback_enabled and not result.success:
                ui_result = {
                    "ok": False,
                    "tool": tool_name,
                    "error": "tool failed",
                }

            _append_ui_trace(
                state,
                {
                    "step": step_index,
                    "type": "tool_result",
                    "tool_call": {
                        "function_name": tool_name,
                        "function_arg": arguments,
                    },
                    "result": ui_result,
                },
            )

            state.messages.append({"role": "assistant", "content": llm_output})
            state.messages.append(
                {
                    "role": "user",
                    "content": "Tool Result:\n"
                    + json.dumps(ui_result, ensure_ascii=False),
                }
            )

            if features.loop_detection_enabled:
                post = evaluate_repetition(
                    state.steps,
                    max_repeated_actions=cfg.agent.max_repeated_actions,
                    max_repeated_observations=cfg.agent.max_repeated_observations,
                    warning_already_issued=state.loop_warning_issued,
                )
                if post.should_warn:
                    state.loop_warning_issued = True
                    state.repeated_action_triggered = True
                    if features.error_feedback_enabled:
                        state.messages.append(
                            {"role": "user", "content": RUNTIME_LOOP_WARNING}
                        )
                    logger.warning("task_id=%s issued loop warning", task_id)
                elif post.should_stop:
                    state.repeated_action_triggered = True
                    return _finalize(
                        state,
                        AgentStatus.STOPPED,
                        failure_reason=post.reason or "repeated_action_limit_exceeded",
                        trace_store=trace_store,
                        chat_model=chat_model,
                    )

            trace_store.save(state)
            continue

        return _finalize(
            state,
            AgentStatus.FAILED,
            failure_reason=f"unknown_action_type: {action.type}",
            trace_store=trace_store,
            chat_model=chat_model,
        )


def main() -> None:
    """Interactive CLI entrypoint."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    config = load_config()
    print(f"Mini Agent Harness v0.2  workspace={config.agent.workspace_root}")
    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue
        result = run_agent(user_input, config=config)
        if result.get("ok"):
            print("\nFinal Answer:")
            print(result.get("answer"))
        else:
            print("\nStopped/Failed:")
            print(result.get("error"))
        print(f"\nTrace: {result.get('log_file')}")


if __name__ == "__main__":
    main()
