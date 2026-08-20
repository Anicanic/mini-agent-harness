from __future__ import annotations

from pathlib import Path

import pytest

from evals.loader import CaseLoadError, load_all_cases, load_case_file, validate_cases


def test_load_real_cases():
    cases = load_all_cases()
    assert len(cases) >= 30
    ids = [c.id for c in cases]
    assert len(ids) == len(set(ids))


def test_duplicate_id_rejected(tmp_path: Path):
    path = tmp_path / "dup.jsonl"
    path.write_text(
        '{"id":"a","category":"basic_tools","task":"t","grader":"content","expected":{}}\n'
        '{"id":"a","category":"basic_tools","task":"t2","grader":"content","expected":{}}\n',
        encoding="utf-8",
    )
    with pytest.raises(CaseLoadError, match="Duplicate"):
        load_all_cases(tmp_path)


def test_invalid_json_shows_line(tmp_path: Path):
    path = tmp_path / "bad.jsonl"
    path.write_text(
        '{"id":"ok","category":"basic_tools","task":"t","grader":"content","expected":{}}\n'
        "{not json\n",
        encoding="utf-8",
    )
    with pytest.raises(CaseLoadError, match="bad.jsonl:2"):
        load_case_file(path)


def test_missing_fixture_rejected(tmp_path: Path):
    cases = tmp_path / "cases"
    cases.mkdir()
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    (cases / "x.jsonl").write_text(
        '{"id":"x","category":"basic_tools","task":"t","fixture":"nope",'
        '"grader":"content","expected":{}}\n',
        encoding="utf-8",
    )
    with pytest.raises(CaseLoadError, match="fixture not found"):
        validate_cases(cases, fixtures)


def test_validate_real_suite():
    messages = validate_cases()
    assert any("Validated" in m for m in messages)
