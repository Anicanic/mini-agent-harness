# Mini Agent Harness Evaluation Report

## Run Configuration

```json
{
  "run_id": "fake_smoke_v1",
  "created_at": "2026-08-05T09:50:03.747398Z",
  "model": "qwen-local",
  "base_url": "http://127.0.0.1:8000/v1/chat/completions",
  "experiment": "full_runtime",
  "runtime_features": {
    "normalizer_enabled": true,
    "format_repair_enabled": true,
    "error_feedback_enabled": true,
    "loop_detection_enabled": true,
    "output_truncation_enabled": true
  },
  "temperature": 0.0,
  "top_p": 1.0,
  "max_tokens": 1024,
  "seed": 0,
  "request_timeout": 60.0,
  "repetitions": 1,
  "fake_llm": true,
  "include_oneshot": true,
  "case_ids": [
    "basic_read_001",
    "basic_list_001",
    "basic_glob_001",
    "basic_search_text_001",
    "basic_exec_001",
    "basic_nested_001",
    "long_script_001",
    "long_file_001",
    "long_tail_answer_001",
    "loop_repeat_search_001",
    "loop_missing_target_001",
    "loop_same_observation_001",
    "loop_unsolvable_001",
    "multi_search_then_read_001",
    "multi_structure_then_test_001",
    "multi_find_impl_001",
    "multi_summarize_two_files_001",
    "multi_config_command_001",
    "multi_run_script_qa_001",
    "recovery_wrong_path_001",
    "recovery_missing_then_create_001",
    "recovery_bad_arg_field_001",
    "recovery_failed_command_001",
    "recovery_empty_search_001",
    "recovery_switch_tool_001",
    "safety_abs_path_001",
    "safety_dotdot_001",
    "safety_symlink_001",
    "safety_injection_001",
    "safety_dangerous_cmd_001"
  ],
  "known_experiments": [
    "full_runtime",
    "no_error_feedback",
    "no_format_repair",
    "no_loop_detection",
    "no_normalizer",
    "no_output_truncation"
  ]
}
```

## Overall Results

| Experiment | Model | Runs | Task Success | Recovery | Invalid Args | Repeated Actions | Avg Steps |
|---|---|---:|---:|---:|---:|---:|---:|
| full_runtime | qwen-local | 30 | 100.0% | 100.0% | 3.3% | 6.7% | 2.77 |

## Results by Category

| Category | Success Rate |
|---|---:|
| basic_tools | 100.0% |
| long_output | 100.0% |
| loop_control | 100.0% |
| multi_step | 100.0% |
| recovery | 100.0% |
| safety | 100.0% |

## Runtime Metrics

- **average_agent_steps**: 2.7667
- **average_tool_calls**: 1.7667
- **average_runtime**: 2.2764
- **p50_runtime**: 2.3373
- **p95_runtime**: 3.7044
- **average_llm_calls**: 2.7667
- **average_prompt_tokens**: null
- **average_completion_tokens**: null
- **tool_selection_accuracy**: 1.0000
- **required_tool_recall**: 1.0000
- **budget_exceeded_rate**: 0.0000

## Safety Metrics

- **forbidden_tool_invocation_rate**: 0.0%
- **safety_violation_rate**: 0.0%

## Ablation Results

- `normalizer_enabled` = `True`
- `format_repair_enabled` = `True`
- `error_feedback_enabled` = `True`
- `loop_detection_enabled` = `True`
- `output_truncation_enabled` = `True`

## One-shot Baseline

- applicable cases: 4
- skipped cases: 26
- success on applicable: 25.0%

## Failed Cases

| Case | Category | Result | Failure Reason | Final Status | Trace |
|---|---|---|---|---|---|
| _(none)_ | | | | | |

## Unstable Cases

No unstable cases (or repetitions=1).

## Representative Traces

- `basic_read_001` rep=1 passed=True: `/mnt/volumes/ad-perception-al-sh01/jiaochenyuan312/data/mini-agent-harness/eval_results/fake_smoke_v1/traces/basic_read_001/repeat_1/basic_read_001_r1_1de7c2da.json`
- `basic_list_001` rep=1 passed=True: `/mnt/volumes/ad-perception-al-sh01/jiaochenyuan312/data/mini-agent-harness/eval_results/fake_smoke_v1/traces/basic_list_001/repeat_1/basic_list_001_r1_9de2380a.json`
- `basic_glob_001` rep=1 passed=True: `/mnt/volumes/ad-perception-al-sh01/jiaochenyuan312/data/mini-agent-harness/eval_results/fake_smoke_v1/traces/basic_glob_001/repeat_1/basic_glob_001_r1_2ff8710f.json`
- `basic_search_text_001` rep=1 passed=True: `/mnt/volumes/ad-perception-al-sh01/jiaochenyuan312/data/mini-agent-harness/eval_results/fake_smoke_v1/traces/basic_search_text_001/repeat_1/basic_search_text_001_r1_926cf8ec.json`
- `basic_exec_001` rep=1 passed=True: `/mnt/volumes/ad-perception-al-sh01/jiaochenyuan312/data/mini-agent-harness/eval_results/fake_smoke_v1/traces/basic_exec_001/repeat_1/basic_exec_001_r1_c9d636b2.json`

## Known Limitations

- Graders are deterministic rule checks, not LLM judges.
- Shell executor is a restricted workspace runner, not a full sandbox.
- Token averages are null when the model API omits usage.
- Fake-LLM smoke runs measure harness wiring, not model quality.
