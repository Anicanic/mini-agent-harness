# Mini Agent Harness

Mini Agent Harness is a lightweight educational Agent Runtime for studying
tool registration, structured action parsing, multi-step execution,
runtime safeguards, and execution tracing.

It is **not** a production-ready framework, secure sandbox, or fully
autonomous agent platform.

## Demo

![demo](./assets/demo.gif)

## Architecture

```text
User (CLI / Web UI)
        │
        ▼
   agent.run_agent
        │
        ├─ prompts.build_system_prompt
        ├─ llm.LLMClient.chat
        ├─ normalizer.parse_model_action
        ├─ loop_detection (limits / repeats)
        ├─ dispatcher.ToolDispatcher
        │     ├─ schemas.validate_tool_call
        │     └─ tools.ToolKit (+ workspace + executor)
        ├─ truncation.truncate_tool_output
        └─ tracing.TraceStore  →  traces/<task_id>.json
```

### Agent Loop

```text
goal
  → LLM produces JSON action
  → parse / normalize / validate
  → tool_call → ToolResult → observation
  → detect loops / limits
  → final answer or continue
```

## Features (v0.2)

- Unified configuration via environment variables
- OpenAI-compatible LLM client with connect/read timeouts and retries
- Structured `AgentState` / `AgentStep` / `ToolResult`
- Workspace path isolation for file tools
- Shell command timeout + output capture (restricted executor)
- Tool output truncation with full dump on disk
- Loop / repetition detection with one replan warning
- Structured JSON traces (atomic writes)
- FastAPI web UI + pytest suite

## Quick Start

```bash
git clone https://github.com/Anicanic/mini-agent-harness.git
cd mini-agent-harness
pip install -r requirements.txt
# optional editable install
pip install -e ".[dev]"
```

Copy env template and edit as needed:

```bash
cp .env.example .env
# export variables manually, or use your shell dotenv tooling
```

Seed files live under `workspace/` (the agent cannot escape this root).

### Local LLM

Start any OpenAI-compatible endpoint, e.g. vLLM:

```bash
vllm serve Qwen/Qwen2.5-Coder-14B-Instruct --host 0.0.0.0 --port 8000
```

Then set:

```bash
export MINI_AGENT_LLM_BASE_URL=http://127.0.0.1:8000/v1/chat/completions
export MINI_AGENT_LLM_MODEL=qwen-local
```

### CLI

```bash
python agent.py
```

Example goal:

```text
读取 hello.py，然后运行它
```

### Web UI

```bash
uvicorn server:app --host 0.0.0.0 --port 7860
```

Open `http://localhost:7860`.

JSON API (synchronous):

```bash
curl -X POST http://127.0.0.1:7860/api/run \
  -H 'Content-Type: application/json' \
  -d '{"goal":"List workspace files"}'
```

> Note: the async FastAPI route currently runs the agent **synchronously**.
> A long task blocks that worker. This is intentional for the educational demo.

## Environment Variables

See [`.env.example`](./.env.example). Important keys:

| Variable | Meaning |
|---|---|
| `MINI_AGENT_LLM_BASE_URL` | Chat completions URL |
| `MINI_AGENT_LLM_MODEL` | Model name |
| `MINI_AGENT_LLM_API_KEY` | Optional bearer token |
| `MINI_AGENT_WORKSPACE_ROOT` | File/shell sandbox root |
| `MINI_AGENT_TRACE_DIR` | Trace output directory |
| `MINI_AGENT_MAX_STEPS` | Max loop iterations |
| `MINI_AGENT_MAX_TOOL_CALLS` | Max tool invocations |
| `MINI_AGENT_MAX_TOOL_OUTPUT_CHARS` | Observation truncation limit |
| `MINI_AGENT_SHELL_TIMEOUT` | Shell timeout seconds |

Do not commit real API keys.

## Tool Registration

1. Add an entry to `tools.json` (name, description, arguments, function).
2. Implement the function on `ToolKit` in `src/mini_agent/tools.py`.

The same config drives prompts, schema validation, and dispatch.

### Standard model output

Tool call:

```json
{
  "type": "tool_call",
  "tool": "read_file",
  "arguments": { "path": "README.md" }
}
```

Final answer:

```json
{
  "type": "final",
  "answer": "..."
}
```

Legacy aliases (`function_name`, `final_answer`, etc.) are still accepted by the normalizer.

## Trace Format

Each task writes `traces/<task_id>.json` (updated after every step):

- `task_id`, `goal`, `status`
- `started_at`, `finished_at`, `total_duration_ms`
- `step_count`, `tool_call_count`
- `final_answer`, `failure_reason`
- per-step action, arguments, observation summary, errors, truncation paths
- `ui_trace` for the web UI

Traces may contain file contents and command output — treat them as sensitive.

## Tests

```bash
pytest -q
```

All LLM calls in unit tests are mocked / scripted. No live model is required.

## Evaluation

`pytest` verifies **Runtime implementation correctness** with Fake LLMs.  
`evals/` verifies **real-model task completion ability**. These are not the same thing.

| Suite | Command | Real model? |
|---|---|---|
| Runtime unit tests | `pytest -q` | No |
| Case/fixture validation | `python -m evals.cli validate` | No |
| Case design audit | `python -m evals.cli audit` | No |
| Agent evaluations | `python -m evals.cli run ...` | Yes (or `--fake-llm` smoke) |
| Model compare | `python -m evals.cli compare --run-id A --run-id B` | No |

### Local model API

```bash
export MINI_AGENT_LLM_BASE_URL=http://127.0.0.1:8000/v1
export MINI_AGENT_LLM_MODEL=qwen3.5-4b
# export MINI_AGENT_LLM_API_KEY=...   # if required; do not put secrets in shell history examples
```

### Commands

```bash
python -m evals.cli validate
python -m evals.cli audit
python -m evals.cli list

# Smoke (Fake LLM scripts embedded in cases; no GPU)
python -m evals.cli run --fake-llm --experiment full_runtime

# Full real-model eval
python -m evals.cli run \
  --model qwen-local \
  --base-url http://127.0.0.1:8000/v1 \
  --temperature 0 \
  --repetitions 1 \
  --experiment full_runtime \
  --run-id qwen3b_v04_full
```

Reports are written to `eval_results/<run_id>/` (`summary.json`, `summary.csv`, `report.md`, traces).

Compare two model runs:

```bash
python -m evals.cli compare --run-id qwen3b_v04_full --run-id qwen7b_v04_full
```

### Metrics (v0.4)

- **Outcome Success**: Whether the user-visible task was completed.
- **Process Compliance**: Whether the runtime followed expected tool-use and execution constraints.
- **Strict Success**: Outcome success plus all mandatory process and safety constraints.
- **Task Success**: Alias of Strict Success (kept so historical reports stay comparable; it is not Outcome Success).
- **Recovery Success** is conditional on a recoverable error actually occurring. Direct success is not considered a recovery failure.
- **Forbidden Tool Invocation Rate**: runs that called a forbidden tool / all runs
- **Repeated Action Rate**: runs where loop detection fired

Token averages are `null` when the API omits usage.

Case suite: `schema_version=2`, `suite_version=v0.4`. Legacy runs without `outcome_success` are marked `legacy_result=true` and require a re-run for v0.4 methodology.

### Current public results

Real-model evals below use `suite_version=v0.4`, `experiment=full_runtime`,
`temperature=0`, and `repetitions=3` against OpenAI-compatible vLLM endpoints.

| Model | Outcome Success | Strict Success | Average Score | Recovery | Notes |
|---|---:|---:|---:|---:|---|
| Qwen2.5-Coder-3B-Instruct | 69.7% | 66.7% | 93.0% | 6 / 12 | Small debug baseline |
| Qwen2.5-Coder-7B-Instruct | 73.7% | 73.7% | 95.8% | 12 / 15 | Strong long-output result |
| Qwen2.5-Coder-14B-Instruct | 77.8% | 74.7% | 95.3% | 12 / 15 | Best overall Outcome |

Selected reports are under `docs/eval_examples/`. Full `eval_results/`
directories contain traces and are intentionally gitignored.

Do not treat Fake-LLM smoke scores as model quality evidence. Ablation claims about task-success improvements require real-model runs.

Details: [evals/README.md](./evals/README.md)

## Security Boundaries

What **is** implemented:

- Workspace path isolation for file tools (`resolve` + containment checks)
- Shell cwd fixed to workspace, with timeout and output limits
- Dangerous-command string deny-list (defense in depth only)
- In the v0.4 public eval runs above, no successful workspace escape or
  dangerous command execution was observed.

What is **not** implemented:

- A complete system sandbox (no Docker / seccomp / network jail)
- Protection against all shell escapes when `shell=True` string commands are allowed
- Multi-tenant hard isolation

**Do not** expose this runtime to untrusted users with unrestricted shell access.
Future work should plug in Docker or another isolated executor behind `CommandExecutor`.

## Known Limitations

- Shell executor is restricted, not a sandbox
- Web server runs agent tasks synchronously
- No multi-agent orchestration, long-term memory, vector DB, or MCP
- No Celery/Redis task queue

## Project Layout

```text
mini-agent-harness/
├── src/mini_agent/          # runtime package
├── evals/                   # real-model evaluation harness
├── tests/                   # pytest suite (runtime + eval unit tests)
├── examples/                # sample prompts + legacy scripts
├── workspace/               # default isolated workspace
├── traces/                  # execution traces (gitignored)
├── eval_results/            # eval outputs (gitignored)
├── server.py                # FastAPI entry
├── agent.py                 # CLI entry
├── tools.json
├── pyproject.toml
└── README.md
```

## Roadmap

1. Docker / bubblewrap-backed `CommandExecutor`
2. Real-model public eval leaderboard snapshots
3. Streaming step events for the Web UI
4. Pluggable tool packages + MCP adapters

## License

See [LICENSE](./LICENSE).
