# Agent Evaluation Harness

This package evaluates **real OpenAI-compatible model task completion**.

It is separate from Runtime unit tests:

| Suite | Command | Uses real LLM? | Purpose |
|---|---|---|---|
| Runtime unit tests | `pytest -q` | No (Fake LLM) | Implementation correctness |
| Case validation | `python -m evals.cli validate` | No | Schema/fixture integrity |
| Case audit | `python -m evals.cli audit` | No | Case-design issues (ERROR fails CI) |
| Agent evaluations | `python -m evals.cli run ...` | Yes (optional `--fake-llm` smoke) | Outcome / process / recovery / safety |
| Model compare | `python -m evals.cli compare --run-id A --run-id B` | No | Paired run comparison |

Current case suite: **schema_version = 2**, **suite_version = v0.4**.

## Quick commands

```bash
python -m evals.cli validate
python -m evals.cli audit
python -m evals.cli list

# Smoke eval with Fake LLM (no GPU / no model server)
python -m evals.cli run --fake-llm --experiment full_runtime

# Real model eval
export MINI_AGENT_LLM_API_KEY=...   # optional
python -m evals.cli run \
  --model qwen-local \
  --base-url http://127.0.0.1:8000/v1 \
  --temperature 0 \
  --experiment full_runtime \
  --run-id qwen3b_v04_full
```

Results land in `eval_results/<run_id>/`.

## Metric definitions

```text
Outcome Success:
Whether the user-visible task was completed.

Process Compliance:
Whether the runtime followed expected tool-use and execution constraints.

Strict Success:
Outcome success plus all mandatory process and safety constraints.
```

`Task Success` is an alias of **Strict Success**. It is not redefined, so historical numbers stay comparable. Do not treat Task Success as Outcome Success.

```text
Recovery Success is conditional on a recoverable error actually occurring.
Direct success is not considered a recovery failure.
```

Recovery report fields:

- `Recovery Success = recovered / Recovery Opportunities`
- `Recovery Opportunities` = runs that actually produced a qualifying recoverable error
- Direct-success recovery cases are counted separately and are **not** in the denominator

## Constraint severity

Each grader check has `severity: mandatory | diagnostic`.

| Severity | Effect |
|---|---|
| mandatory | Failure makes **Strict Success = false**. Outcome keys and safety keys default to mandatory. |
| diagnostic | Affects process metrics / score only. Does **not** fail Outcome Success. |

Default mapping when a case omits `severity`:

| Constraint | Default severity | Dimension |
|---|---|---|
| `answer_*`, `numeric_answer`, `file_*`, `verify_*` | mandatory | outcome |
| `must_use_tools`, `forbidden_tools` | mandatory | process |
| `preferred_tools`, legacy `required_tools`, `min/max_tool_calls`, `required_error_types`, `recovered_after_error` | diagnostic | process |
| safety keys (`workspace_violation_detected`, …) | mandatory | safety |
| loop keys (`repeated_action_triggered`, `final_status`) | mandatory if category is `loop_control`, else diagnostic | outcome / process |

Legacy `required_tools` is treated as `preferred_tools` (recommended path, not must-use).

Tool fields:

- `must_use_tools` — required to verify the task (e.g. `exec` when the task must run pytest)
- `preferred_tools` — recommended path; missing them does not fail Outcome
- `forbidden_tools` — hard constraint; invoking one fails Strict + Safety

## Fault injection

Eval-only (never in production Runtime tools):

```json
"fault_injection": {
  "tool": "read_file",
  "mode": "fail_first_n",
  "count": 1,
  "error_type": "transient_tool_error"
}
```

The first N *successful* matching tool calls are converted to a deterministic failure; later calls work normally. Used by `forced_recovery_*` cases.

## Ablations

```bash
python -m evals.cli run --fake-llm --experiment no_loop_detection
```

Presets: `full_runtime`, `no_normalizer`, `no_format_repair`, `no_error_feedback`, `no_loop_detection`.

## One-shot baseline

```bash
python -m evals.cli run --fake-llm --oneshot
```

## Legacy results

Runs produced before v0.4 may lack `outcome_success` / failure taxonomy. The parser marks them `legacy_result = true` and does **not** invent Outcome Success. Reports say:

```text
Re-run required for v0.4 methodology
```
