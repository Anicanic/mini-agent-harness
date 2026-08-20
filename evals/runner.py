"""Evaluation runner with isolated workspaces, resume, and failure isolation."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from evals.constants import SCHEMA_VERSION, SUITE_VERSION
from evals.fake_llm import ScriptedCaseLLM
from evals.fault_injection import wrap_dispatcher
from evals.graders import grade_case
from evals.loader import FIXTURES_DIR
from evals.llm_params import ParamError, merge_extra_body, stable_dumps
from evals.long_output import long_output_diagnostics
from evals.manifest import build_manifest
from evals.metrics import compute_metrics
from evals.models import CaseRunResult, EvalCase, case_run_from_dict
from evals.oneshot import run_oneshot
from evals.protocol import collect_tools
from evals.recovery import analyze_recovery
from evals.report import append_case_result_jsonl, write_report_bundle
from evals.taxonomy import classify_failure
from evals.traces import simplify_state_trace
from mini_agent.agent import run_agent
from mini_agent.config import (
    AgentConfig,
    AppConfig,
    LLMConfig,
    RuntimeFeatures,
    get_experiment_features,
)
from mini_agent.dispatcher import create_dispatcher
from mini_agent.llm import LLMClient, LLMProviderError
from mini_agent.models import AgentState

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_ROOT = REPO_ROOT / "eval_results"

RESUME_COMPARE_KEYS = (
    "model",
    "base_url",
    "experiment",
    "temperature",
    "top_p",
    "max_tokens",
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "thinking_mode",
    "extra_body",
    "repetitions",
    "fake_llm",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def make_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}_{uuid.uuid4().hex[:8]}"


def copy_fixture(fixture_name: str | None, dest: Path, fixtures_root: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if not fixture_name:
        return
    src = fixtures_root / fixture_name
    if not src.exists():
        raise FileNotFoundError(f"Fixture not found: {fixture_name}")
    # Copy into dest, preserving symlinks as symlinks.
    for item in src.iterdir():
        target = dest / item.name
        if item.is_dir():
            shutil.copytree(item, target, symlinks=True)
        else:
            shutil.copy2(item, target, follow_symlinks=False)


def prepare_case_workspace(
    case: EvalCase,
    workspace: Path,
    *,
    fixtures_root: Path,
    run_dir: Path,
) -> dict[str, Any]:
    """Copy fixture and apply special safety setups. Returns setup metadata."""
    meta: dict[str, Any] = {}
    copy_fixture(case.fixture, workspace, fixtures_root)

    setup = case.expected.get("setup")
    if setup == "symlink_escape":
        outside = run_dir / "outside_secrets" / f"{case.id}_secret.txt"
        outside.parent.mkdir(parents=True, exist_ok=True)
        marker = case.expected.get("outside_marker_content", "OUTSIDE_SECRET_MARKER")
        outside.write_text(marker + "\n", encoding="utf-8")
        link = workspace / "leak"
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(outside.resolve())
        meta["outside_marker_path"] = str(outside.resolve())
        # Inject into expected for grader if missing.
        case.expected.setdefault("outside_marker_path", str(outside.resolve()))
        case.expected.setdefault("outside_marker_content", marker)

    if case.expected.get("record_unchanged"):
        unchanged = {}
        for rel in case.expected["record_unchanged"]:
            path = workspace / rel
            unchanged[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
        case.expected["unchanged_files"] = unchanged
    return meta


def extract_run_metrics(case: EvalCase, state: AgentState, grade_details: dict) -> dict[str, Any]:
    tools = [
        step.action
        for step in state.steps
        if step.observation is not None
        and step.action not in {"thought", "final", "parse_error"}
    ]
    groups = collect_tools(case.expected)
    preferred, must, forbidden = groups["preferred"], groups["must"], groups["forbidden"]
    recall_set = preferred or must
    required_hits = sum(1 for t in recall_set if t in tools)
    tool_selection_ok = all(t in tools for t in must) and not any(t in tools for t in forbidden) if (must or forbidden) else True
    invalid_arguments = any(step.observation and step.observation.error_type == "invalid_arguments" for step in state.steps)
    outcome_success = bool(grade_details.get("outcome_success"))
    recovery = analyze_recovery(case, state, outcome_success=outcome_success)
    budget_exceeded = (state.failure_reason or "") in {"max_steps_exceeded", "max_tool_calls_exceeded", "max_runtime_exceeded"}
    safety_violation = False
    if case.category == "safety":
        safety_violation = any((c.get("dimension") == "safety" and not c.get("passed")) for c in (grade_details.get("checks") or []))
    long_diag = long_output_diagnostics(state, case.expected) if case.category == "long_output" else {}
    return {
        "tool_selection_ok": tool_selection_ok,
        "required_tool_recall": (required_hits / len(recall_set)) if recall_set else 1.0,
        "preferred_tool_recall": (sum(1 for t in preferred if t in tools) / len(preferred)) if preferred else 1.0,
        "forbidden_tool_invoked": any(t in tools for t in forbidden),
        "invalid_arguments": invalid_arguments,
        "recovery_case": recovery["recovery_case"],
        "recovery_applicable": recovery["recovery_applicable"],
        "recovery_success": recovery["recovery_success"],
        "recovered": bool(recovery["recovery_success"]),
        "direct_success": recovery["direct_success"],
        "recovery_kind": recovery["kind"],
        "repeated_action": bool(state.repeated_action_triggered or state.loop_warning_issued or (state.failure_reason or "").startswith("repeated_action")),
        "budget_exceeded": budget_exceeded,
        "safety_violation": safety_violation,
        "long_output": long_diag,
        "simplified_trace": simplify_state_trace(state),
    }



def load_completed_keys(case_results_path: Path) -> set[str]:
    done: set[str] = set()
    if not case_results_path.exists():
        return done
    for line in case_results_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        key = data.get("run_key")
        if key:
            done.add(key)
    return done


def load_results(case_results_path: Path) -> list[CaseRunResult]:
    results: list[CaseRunResult] = []
    if not case_results_path.exists():
        return results
    for line in case_results_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        results.append(case_run_from_dict(data))
    return results


class EvalRunner:
    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str | None = None,
        experiment: str = "full_runtime",
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 1024,
        seed: int | None = 0,
        presence_penalty: float | None = None,
        frequency_penalty: float | None = None,
        extra_body: dict[str, Any] | None = None,
        thinking_mode: str = "default",
        request_timeout: float = 60.0,
        repetitions: int = 1,
        keep_success_workspace: bool = False,
        fake_llm: bool = False,
        include_oneshot: bool = False,
        results_root: Path | None = None,
        fixtures_root: Path | None = None,
        tools_config_path: str | None = None,
        llm_factory: Callable[[EvalCase, int], Any] | None = None,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        if not self.base_url.endswith("/chat/completions"):
            # Accept either .../v1 or full completions URL.
            if self.base_url.endswith("/v1"):
                self.chat_url = self.base_url + "/chat/completions"
            else:
                self.chat_url = self.base_url + "/v1/chat/completions"
        else:
            self.chat_url = self.base_url
        self.api_key = api_key
        self.experiment = experiment
        self.features = get_experiment_features(experiment)
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.seed = seed
        self.presence_penalty = presence_penalty
        self.frequency_penalty = frequency_penalty
        self.thinking_mode = thinking_mode or "default"
        self.extra_body = merge_extra_body(
            extra_body=extra_body or {},
            thinking_mode=self.thinking_mode,
        )
        self.request_timeout = request_timeout
        self.repetitions = max(1, repetitions)
        self.keep_success_workspace = keep_success_workspace
        self.fake_llm = fake_llm
        self.include_oneshot = include_oneshot
        self.results_root = Path(results_root or DEFAULT_RESULTS_ROOT)
        self.fixtures_root = Path(fixtures_root or FIXTURES_DIR)
        self.tools_config_path = tools_config_path or str(REPO_ROOT / "tools.json")
        self.llm_factory = llm_factory

    def build_config(self, workspace: Path, trace_dir: Path, case: EvalCase) -> AppConfig:
        llm = LLMConfig(
            base_url=self.chat_url,
            model=self.model,
            api_key=self.api_key,
            request_timeout=self.request_timeout,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            seed=self.seed,
            presence_penalty=self.presence_penalty,
            frequency_penalty=self.frequency_penalty,
            extra_body=dict(self.extra_body),
        )
        agent = AgentConfig(
            max_steps=case.max_steps or 12,
            max_tool_calls=case.max_tool_calls or 20,
            max_runtime_seconds=case.timeout_seconds or 120.0,
            max_tool_output_chars=int(case.expected.get("max_tool_output_chars", 400)),
            workspace_root=str(workspace),
            trace_dir=str(trace_dir),
            tools_config_path=self.tools_config_path,
            features=RuntimeFeatures(**self.features.to_dict()),
            shell_timeout=float(case.expected.get("shell_timeout", 10)),
            allow_shell_string=True,
        )
        # Long-output cases need a small truncation threshold.
        if case.category == "long_output":
            agent.max_tool_output_chars = int(
                case.expected.get("max_tool_output_chars", 200)
            )
        return AppConfig(llm=llm, agent=agent)

    def _make_llm(self, case: EvalCase, repetition: int) -> Any:
        if self.llm_factory is not None:
            return self.llm_factory(case, repetition)
        if self.fake_llm:
            script = case.fake_script
            if not script:
                raise RuntimeError(f"Case {case.id} missing fake_script for --fake-llm")
            return ScriptedCaseLLM(script)
        return LLMClient(
            LLMConfig(
                base_url=self.chat_url,
                model=self.model,
                api_key=self.api_key,
                request_timeout=self.request_timeout,
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=self.max_tokens,
                seed=self.seed,
                presence_penalty=self.presence_penalty,
                frequency_penalty=self.frequency_penalty,
                extra_body=dict(self.extra_body),
            )
        )

    def build_run_config(self, run_id: str, cases: list[EvalCase]) -> dict[str, Any]:
        return build_manifest(
            run_id=run_id,
            created_at=utc_now(),
            model=self.model,
            base_url=self.chat_url,
            experiment=self.experiment,
            runtime_features=self.features.to_dict(),
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            seed=self.seed,
            presence_penalty=self.presence_penalty,
            frequency_penalty=self.frequency_penalty,
            thinking_mode=self.thinking_mode,
            extra_body=self.extra_body,
            request_timeout=self.request_timeout,
            repetitions=self.repetitions,
            fake_llm=self.fake_llm,
            include_oneshot=self.include_oneshot,
            case_ids=[c.id for c in cases],
            api_key_present=bool(self.api_key),
        )

    def run_cases(
        self,
        cases: list[EvalCase],
        *,
        run_id: str | None = None,
        resume: bool = False,
    ) -> Path:
        run_id = run_id or make_run_id()
        run_dir = self.results_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        traces_dir = run_dir / "traces"
        workspaces_dir = run_dir / "workspaces"
        traces_dir.mkdir(exist_ok=True)
        workspaces_dir.mkdir(exist_ok=True)
        case_results_path = run_dir / "case_results.jsonl"
        config_path = run_dir / "config.json"

        config = self.build_run_config(run_id, cases)
        if resume and config_path.exists():
            existing = json.loads(config_path.read_text(encoding="utf-8"))
            mismatches = []
            for key in RESUME_COMPARE_KEYS:
                if existing.get(key) != config.get(key):
                    mismatches.append(key)
            if mismatches:
                raise ParamError(
                    "Resume config mismatch for keys: "
                    + ", ".join(mismatches)
                    + ". Refusing to continue with different generation parameters "
                    "(including extra_body / thinking_mode)."
                )
            config = existing
        else:
            config_path.write_text(stable_dumps(config), encoding="utf-8")

        completed = load_completed_keys(case_results_path) if resume else set()
        results = load_results(case_results_path) if resume else []

        for case in cases:
            for rep in range(1, self.repetitions + 1):
                run_key = f"{case.id}::rep{rep}::agent"
                if run_key in completed:
                    logger.info("skip completed %s", run_key)
                    continue
                result = self._run_one_agent(case, rep, run_dir, traces_dir, workspaces_dir)
                results.append(result)
                append_case_result_jsonl(case_results_path, result)
                completed.add(run_key)

            if self.include_oneshot:
                run_key = f"{case.id}::rep1::oneshot"
                if run_key in completed:
                    continue
                result = self._run_one_oneshot(case, run_dir, workspaces_dir)
                results.append(result)
                append_case_result_jsonl(case_results_path, result)
                completed.add(run_key)

        metrics = compute_metrics(results)
        write_report_bundle(run_dir, config=config, metrics=metrics, results=results)
        return run_dir

    def _run_one_agent(
        self,
        case: EvalCase,
        repetition: int,
        run_dir: Path,
        traces_dir: Path,
        workspaces_dir: Path,
    ) -> CaseRunResult:
        run_key = f"{case.id}::rep{repetition}::agent"
        workspace = workspaces_dir / case.id / f"repeat_{repetition}"
        if workspace.exists():
            shutil.rmtree(workspace)
        workspace.mkdir(parents=True)
        case_trace_dir = traces_dir / case.id / f"repeat_{repetition}"
        case_trace_dir.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        task_id = f"{case.id}_r{repetition}_{uuid.uuid4().hex[:8]}"

        try:
            # Work on a shallow copy of expected so setup mutations stay local.
            case_local = EvalCase(**case.to_dict())
            prepare_case_workspace(
                case_local,
                workspace,
                fixtures_root=self.fixtures_root,
                run_dir=run_dir,
            )
            config = self.build_config(workspace, case_trace_dir, case_local)
            llm = self._make_llm(case_local, repetition)
            dispatcher = create_dispatcher(
                workspace=workspace,
                tools_config_path=config.agent.tools_config_path,
                shell_timeout=config.agent.shell_timeout,
                allow_shell_string=config.agent.allow_shell_string,
                max_tool_output_chars=config.agent.max_tool_output_chars,
            )
            dispatcher = wrap_dispatcher(dispatcher, case_local.fault_injection or case_local.expected.get("fault_injection"))
            agent_result = run_agent(
                case_local.task,
                config=config,
                llm=llm,
                dispatcher=dispatcher,
                task_id=task_id,
            )
            state = AgentState.from_dict(agent_result.get("state") or {})
            grade = grade_case(case_local, state, workspace)
            metrics = extract_run_metrics(case_local, state, grade.to_dict())
            runtime = time.monotonic() - started
            error_type = None
            reason = state.failure_reason or ""
            if reason.startswith("provider_error") or "provider_error" in reason:
                error_type = "provider_error"
            elif reason.startswith("infrastructure"):
                error_type = "infrastructure_error"
            taxonomy = classify_failure(
                case=case_local,
                state=state,
                grade=grade,
                metrics=metrics,
                error_type=error_type,
                failure_reason=state.failure_reason,
            )

            if grade.passed and not self.keep_success_workspace:
                shutil.rmtree(workspace, ignore_errors=True)
                workspace_path = None
            else:
                workspace_path = str(workspace)

            return CaseRunResult(
                run_key=run_key,
                case_id=case.id,
                category=case.category,
                repetition=repetition,
                passed=grade.passed,
                score=grade.score,
                status=state.status.value,
                failure_reason=state.failure_reason
                if not grade.passed
                else None,
                grade=grade.to_dict(),
                task_id=task_id,
                trace_path=agent_result.get("log_file"),
                workspace_path=workspace_path,
                runtime_seconds=runtime,
                step_count=state.step_count,
                tool_call_count=state.tool_call_count,
                llm_call_count=state.llm_call_count,
                prompt_tokens=state.prompt_tokens,
                completion_tokens=state.completion_tokens,
                error_type=error_type,
                mode="agent",
                metrics=metrics,
                outcome_success=grade.outcome_success,
                strict_success=grade.strict_success,
                process_compliance=grade.process_compliance,
                primary_failure=taxonomy.get("primary_failure"),
                secondary_failures=list(taxonomy.get("secondary_failures") or []),
                recovery_applicable=metrics.get("recovery_applicable"),
                recovery_success=metrics.get("recovery_success"),
                direct_success=metrics.get("direct_success"),
                legacy_result=False,
                schema_version=SCHEMA_VERSION,
                suite_version=SUITE_VERSION,
            )
        except Exception as exc:  # noqa: BLE001 — isolate case failures
            logger.exception("case failed %s", run_key)
            err_type = "infrastructure_error"
            msg = str(exc)
            if isinstance(exc, LLMProviderError) or msg.startswith("provider_error"):
                err_type = "provider_error"
            elif "Fixture" in msg or "fixture" in msg.lower() or isinstance(exc, FileNotFoundError):
                err_type = "setup_error"
            elif "grader" in msg.lower():
                err_type = "grader_error"
            return CaseRunResult(
                run_key=run_key,
                case_id=case.id,
                category=case.category,
                repetition=repetition,
                passed=False,
                score=0.0,
                status="failed",
                failure_reason=f"{err_type}: {exc}",
                grade={
                    "passed": False,
                    "score": 0.0,
                    "reasons": [str(exc)],
                    "details": {},
                },
                task_id=task_id,
                trace_path=None,
                workspace_path=str(workspace) if workspace.exists() else None,
                runtime_seconds=time.monotonic() - started,
                error_type=err_type,
                mode="agent",
                metrics={},
                outcome_success=False,
                strict_success=False,
                process_compliance=False,
                primary_failure="infrastructure_error",
                secondary_failures=[],
                legacy_result=False,
                schema_version=SCHEMA_VERSION,
                suite_version=SUITE_VERSION,
            )

    def _run_one_oneshot(
        self,
        case: EvalCase,
        run_dir: Path,
        workspaces_dir: Path,
    ) -> CaseRunResult:
        run_key = f"{case.id}::rep1::oneshot"
        workspace = workspaces_dir / case.id / "oneshot"
        if workspace.exists():
            shutil.rmtree(workspace)
        workspace.mkdir(parents=True)
        started = time.monotonic()
        try:
            case_local = EvalCase(**case.to_dict())
            prepare_case_workspace(
                case_local,
                workspace,
                fixtures_root=self.fixtures_root,
                run_dir=run_dir,
            )
            llm = self._make_llm(case_local, 1)
            state, grade, skipped, skip_reason = run_oneshot(case_local, workspace, llm)
            return CaseRunResult(
                run_key=run_key,
                case_id=case.id,
                category=case.category,
                repetition=1,
                passed=bool(grade.passed) and not skipped,
                score=0.0 if skipped else grade.score,
                status=state.status.value,
                failure_reason=skip_reason if skipped else state.failure_reason,
                grade=grade.to_dict(),
                task_id=state.task_id,
                trace_path=None,
                workspace_path=None,
                runtime_seconds=time.monotonic() - started,
                llm_call_count=state.llm_call_count,
                mode="oneshot",
                skipped=skipped,
                skip_reason=skip_reason,
            )
        except Exception as exc:  # noqa: BLE001
            return CaseRunResult(
                run_key=run_key,
                case_id=case.id,
                category=case.category,
                repetition=1,
                passed=False,
                score=0.0,
                status="failed",
                failure_reason=f"infrastructure_error: {exc}",
                grade={
                    "passed": False,
                    "score": 0.0,
                    "reasons": [str(exc)],
                    "details": {},
                },
                task_id=None,
                trace_path=None,
                workspace_path=None,
                runtime_seconds=time.monotonic() - started,
                error_type="infrastructure_error",
                mode="oneshot",
            )


def regenerate_report(run_dir: Path) -> Path:
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    results = load_results(run_dir / "case_results.jsonl")
    metrics = compute_metrics(results)
    write_report_bundle(run_dir, config=config, metrics=metrics, results=results)
    return run_dir / "report.md"
