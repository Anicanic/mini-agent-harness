from __future__ import annotations

import json
from pathlib import Path

from evals.loader import FIXTURES_DIR, load_all_cases
from evals.runner import EvalRunner, copy_fixture, load_completed_keys


def test_fixture_copy_does_not_modify_source(tmp_path: Path):
    dest = tmp_path / "ws"
    src_readme = FIXTURES_DIR / "basic_repo" / "README.md"
    before = src_readme.read_text(encoding="utf-8")
    copy_fixture("basic_repo", dest, FIXTURES_DIR)
    (dest / "README.md").write_text("mutated", encoding="utf-8")
    assert src_readme.read_text(encoding="utf-8") == before


def test_runner_isolates_case_exception(tmp_path: Path):
    cases = load_all_cases(case_ids=["basic_read_001", "basic_list_001"])

    def bad_factory(case, rep):
        raise RuntimeError("boom-llm")

    runner = EvalRunner(
        model="fake",
        base_url="http://127.0.0.1:9/v1",
        fake_llm=True,
        results_root=tmp_path / "results",
        llm_factory=bad_factory,
    )
    # Override factory after init
    runner.llm_factory = bad_factory
    runner.fake_llm = False
    run_dir = runner.run_cases(cases, run_id="iso1")
    lines = (run_dir / "case_results.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    payloads = [json.loads(line) for line in lines]
    assert all(p["passed"] is False for p in payloads)
    assert all("infrastructure_error" in (p["failure_reason"] or "") for p in payloads)


def test_resume_skips_completed(tmp_path: Path):
    cases = load_all_cases(case_ids=["basic_read_001"])
    runner = EvalRunner(
        model="fake",
        base_url="http://127.0.0.1:9/v1",
        fake_llm=True,
        results_root=tmp_path / "results",
    )
    run_dir = runner.run_cases(cases, run_id="resume1")
    first = (run_dir / "case_results.jsonl").read_text(encoding="utf-8")
    # resume should not duplicate
    runner.run_cases(cases, run_id="resume1", resume=True)
    second = (run_dir / "case_results.jsonl").read_text(encoding="utf-8")
    assert first == second
    assert "basic_read_001::rep1::agent" in load_completed_keys(run_dir / "case_results.jsonl")


def test_fake_llm_full_case(tmp_path: Path):
    cases = load_all_cases(case_ids=["basic_read_001"])
    runner = EvalRunner(
        model="fake",
        base_url="http://127.0.0.1:9/v1",
        fake_llm=True,
        results_root=tmp_path / "results",
        experiment="full_runtime",
    )
    run_dir = runner.run_cases(cases, run_id="smoke1")
    row = json.loads((run_dir / "case_results.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["passed"] is True
    assert row["case_id"] == "basic_read_001"
    assert (run_dir / "report.md").exists()
