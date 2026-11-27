"""The benchmark grades observable facts and preserves raw measurements."""

from __future__ import annotations

import json

from stage7_metrics import CASES, grade, grade_implementation, quality_gate, save_report, summarize, write_fixture
from stage7_tools import FixtureTestTool
from core.multi_agent.config import parallel_explore_enabled


def test_fixture_and_grading_do_not_trust_a_final_event_alone(tmp_path):
    write_fixture(tmp_path)
    assert (tmp_path / "src/catalog.py").exists()
    case = CASES[0]
    good = grade(case, "src/catalog.py uses strip then upper", errors=[], changed_files=[])
    assert good["success"] and good["passed"] == good["total"]
    assert not grade(case, "done", errors=[], changed_files=[])["success"]
    assert not grade(case, "src/catalog.py strip upper", errors=["API error"], changed_files=[])["success"]
    assert not grade(case, "src/catalog.py strip upper", errors=[], changed_files=["stray.py"])["success"]
    assert not grade(case, "src/catalog.py strip upper", errors=[], changed_files=[], worker_failures=["parse_error"])["success"]
    assert not grade(case, "src/catalog.py strip upper", errors=[], changed_files=[], tool_calls=0)["success"]


def test_summary_uses_all_runs_and_reports_dispersion(tmp_path):
    records = []
    for index, elapsed in enumerate((10.0, 20.0, 100.0)):
        records.append({"mode": "single", "elapsed_ms": elapsed, "model_requests": 2,
                        "tokens": 30, "tool_calls": 1, "permission_wait_ms": 0,
                        "retry_count": 0, "failure_types": [],
                        "quality": {"success": index < 2, "passed": 4 if index < 2 else 3, "total": 4}})
    summary = summarize(records)["single"]
    assert summary["samples"] == 3
    assert summary["task_success_rate"] == 0.6667
    assert summary["acceptance_rate"] == 0.9167
    assert summary["elapsed_median_ms"] == 20
    assert summary["elapsed_mad_ms"] == 10
    path = tmp_path / "report.json"
    save_report(path, {"kind": "test"}, records)
    assert len(json.loads(path.read_text())["records"]) == 3


def test_quality_gate_rejects_parallel_regression_and_incomplete_pairs():
    rows = [{"case_id": "case", "repeat": 0, "mode": mode,
             "elapsed_ms": 1.0, "model_requests": 1, "tokens": 1, "tool_calls": 1,
             "permission_wait_ms": 0, "retry_count": 0, "failure_types": [],
             "quality": {"success": mode != "parallel", "passed": 7 if mode != "parallel" else 6, "total": 7}}
            for mode in ("single", "serial", "parallel")]
    assert not quality_gate(rows)["passed"]
    assert not quality_gate(rows[:2])["passed"]
    expanded = [{**row, "case_id": case, "repeat": repeat}
                for case in ("a", "b") for repeat in (0, 1) for row in rows]
    assert quality_gate(expanded)["reason"] == "parallel quality regression"


def test_parallel_switch_can_fall_back_to_serial(monkeypatch):
    monkeypatch.setenv("AGENT_MULTI_AGENT_PARALLEL_EXPLORE", "false")
    assert not parallel_explore_enabled()
    monkeypatch.setenv("AGENT_MULTI_AGENT_PARALLEL_EXPLORE", "true")
    assert parallel_explore_enabled()


def test_repair_case_uses_external_oracle_and_command_allowlist(tmp_path):
    write_fixture(tmp_path)
    tool = FixtureTestTool(str(tmp_path))
    assert "[权限拒绝]" in tool.execute("python -c 'print(1)'")
    assert "[退出码: 1]" in tool.execute("python -m pytest -q tests/test_feature.py")
    # Different file size avoids a same-second timestamp/size match with Python bytecode cache.
    (tmp_path / "config/feature.py").write_text("MAX_ITEMS = 8\n# repaired\n", encoding="utf-8")
    assert "[退出码: 0]" in tool.execute("python -m pytest -q tests/test_feature.py")
    case = next(case for case in CASES if case.kind == "implementation")
    good = grade_implementation(case, "已修复", root=tmp_path, errors=[],
                                changed_files=["config/feature.py"], worker_failures=[],
                                tool_calls=2, external_test_passed=True)
    assert good["success"]
    bad = grade_implementation(case, "已修复", root=tmp_path, errors=[],
                               changed_files=["config/feature.py", "other.py"], worker_failures=[],
                               tool_calls=2, external_test_passed=True)
    assert not bad["success"]
