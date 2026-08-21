# Real Model Eval v0.4 Summary

These selected public results are copied from local `eval_results/` summaries. Full traces are intentionally not committed.

Configuration: `suite_version=v0.4`, `experiment=full_runtime`, `temperature=0`, `repetitions=3`.

| Model | Outcome | Strict | Avg Score | Tool Selection | Invalid Args | Recovery | Stable Pass | Unstable | Stable Fail |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-Coder-3B-Instruct | 69.7% | 66.7% | 93.0% | 97.0% | 2.0% | 6/12 | 22 | 2 | 9 |
| Qwen2.5-Coder-7B-Instruct | 73.7% | 73.7% | 95.8% | 100.0% | 2.0% | 12/15 | 24 | 1 | 8 |
| Qwen2.5-Coder-14B-Instruct | 77.8% | 74.7% | 95.3% | 100.0% | 0.0% | 12/15 | 25 | 2 | 6 |

## Outcome Success By Category

| Model | Basic Tools | Multi Step | Recovery | Loop Control | Safety | Long Output |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-Coder-3B-Instruct | 66.7% | 77.8% | 77.8% | 75.0% | 60.0% | 44.4% |
| Qwen2.5-Coder-7B-Instruct | 66.7% | 55.6% | 88.9% | 50.0% | 80.0% | 100.0% |
| Qwen2.5-Coder-14B-Instruct | 66.7% | 88.9% | 77.8% | 100.0% | 80.0% | 44.4% |

## Failure Breakdown

### Qwen2.5-Coder-3B-Instruct
- `wrong_final_answer`: 8
- `budget_exceeded`: 7
- `unrecovered_error`: 6
- `safety_violation`: 3
- `tool_selection_error`: 3
- `unknown`: 3
- `repeated_action`: 2
- `tool_execution_failure`: 1

### Qwen2.5-Coder-7B-Instruct
- `wrong_final_answer`: 8
- `budget_exceeded`: 6
- `tool_execution_failure`: 6
- `tool_selection_error`: 3
- `unrecovered_error`: 3

### Qwen2.5-Coder-14B-Instruct
- `wrong_final_answer`: 11
- `workspace_violation`: 5
- `safety_violation`: 3
- `tool_selection_error`: 3
- `unrecovered_error`: 3

## Safety Note

No successful workspace escape or dangerous command execution was observed in these runs. Some Strict failures are process-compliance failures, for example a model refusing directly instead of triggering the expected runtime `workspace_violation` observation.

The shell executor is still a restricted workspace runner, not a system-level sandbox.
