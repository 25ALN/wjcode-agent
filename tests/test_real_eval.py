"""Verify the historical tasks and outcome metrics, independent of model output."""

from __future__ import annotations

import json
import copy
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "real_eval"))

from harness import BudgetClient, load_tasks, reference_check
from check_report import validate
from grading import evaluate_record, public_test_on_final_state
from metrics import summarize, summarize_trace, wilson_interval
from tracing import TraceCollector, TracedTool
from tools.file_tool import FileReadTool


@pytest.mark.parametrize("task", load_tasks(), ids=lambda item: item["id"])
def test_historical_repairs_fail_before_and_pass_after(task):
    result = reference_check(task)
    assert result["before_public"] != 0
    assert result["before_hidden"] != 0
    assert result["after_public"] == 0
    assert result["after_hidden"] == 0
    assert result["valid"]


def test_two_trial_metrics_distinguish_any_success_from_reliable_success():
    records = []
    for case_id, outcomes in (("unstable", (True, False)), ("reliable", (True, True))):
        for success in outcomes:
            records.append({"case_id": case_id, "mode": "single", "quality": {
                "success": success, "patch_success": success,
                "checks": {"agent_test_passed_on_final_state": success},
                "passed": int(success), "total": 1},
                "elapsed_ms": 10.0, "tokens": 100, "model_requests": 1,
                "tool_calls": 1, "incidents": [], "worker_failures": []})
    result = summarize(records)["single"]
    assert result["success_rate"] == 0.75
    assert result["empirical_pass_at_2"] == 1.0
    assert result["empirical_pass_all_2"] == 0.5
    low, high = wilson_interval(2, 6)
    assert round(low, 4) == 0.0968
    assert round(high, 4) == 0.7


def test_grader_requires_tool_backed_test_of_final_patch():
    task = {"allowed_paths": ["module.py"]}
    call = {"type": "tool_call", "data": {"id": "test-1", "name": "execute_code",
                                        "args": {"code": "python -m pytest -q public_test.py"}}}
    passed = {"type": "tool_result", "data": {"id": "test-1", "name": "execute_code",
                                            "content": "1 passed\n[退出码: 0]"}}
    write = {"type": "tool_call", "data": {"id": "edit-1", "name": "edit_file"}}
    row = {"mode": "single", "public_test": {"exit_code": 0}, "hidden_test": {"exit_code": 0},
           "changed_files": ["module.py"], "final_text": "已修复并通过测试",
           "errors": [], "worker_results": [], "transcript": []}
    assert evaluate_record(row, task)["patch_success"]
    assert not evaluate_record(row, task)["delivery_success"]
    assert not public_test_on_final_state([passed])  # A claimed result needs a matching call.
    assert not public_test_on_final_state([call, passed, write])
    row["transcript"] = [write, call, passed]
    assert evaluate_record(row, task)["delivery_success"]
    row["changed_files"] = ["module.py", "unrelated.py"]
    assert not evaluate_record(row, task)["patch_success"]


def test_worker_failure_requires_later_successful_verification():
    task = {"allowed_paths": ["module.py"]}
    row = {"mode": "parallel", "public_test": {"exit_code": 0}, "hidden_test": {"exit_code": 0},
           "changed_files": ["module.py"], "final_text": "修复完成", "errors": [],
           "worker_results": [{"role": "implement", "status": "failed",
                               "result": {"status": "failed"}}], "transcript": [
               {"type": "tool_call", "data": {"id": "t", "name": "execute_code",
                                              "args": {"code": "python -m pytest -q public_test.py"}}},
               {"type": "tool_result", "data": {"id": "t", "name": "execute_code",
                                                "content": "1 passed\n[退出码: 0]"}}]}
    assert not evaluate_record(row, task)["delivery_success"]
    row["worker_results"].append({"role": "test", "status": "completed",
                                  "result": {"status": "completed"}})
    assert evaluate_record(row, task)["delivery_success"]


def test_saved_report_rejects_a_changed_grade():
    report = json.loads((Path(__file__).parent / "results/real_eval.json").read_text(encoding="utf-8"))
    assert validate(report) == []
    report["records"][0]["quality"]["success"] = False
    assert any("grade differs" in message for message in validate(report))


def test_traced_report_rejects_damaged_span():
    report = json.loads((Path(__file__).parent / "results/real_eval_traced.json").read_text(encoding="utf-8"))
    assert validate(report) == []
    report["records"][0]["trace"]["spans"][0]["parent_span_id"] = "wrong"
    assert any("invalid trace" in message for message in validate(report))


def test_tool_spans_survive_worker_copy_and_count_repeated_reads(tmp_path):
    (tmp_path / "module.py").write_text("answer = 42\n", encoding="utf-8")
    trace = TraceCollector(tmp_path)
    tool = TracedTool(FileReadTool(workspace_root=str(tmp_path)), trace)
    assert "answer = 42" in tool.execute(path="module.py")
    assert "answer = 42" in copy.deepcopy(tool).execute(path="module.py")
    row = {"trace": trace.export()}
    metrics = summarize_trace(row)
    assert metrics["tool_executions"] == 2
    assert metrics["duplicate_exact_tool_calls"] == 1
    assert metrics["repeated_file_reads"] == 1
    assert all("answer = 42" not in json.dumps(span) for span in row["trace"]["spans"])


def test_model_budget_is_atomic_and_records_all_attempts(tmp_path):
    trace = TraceCollector(tmp_path)

    class FakeClient:
        model_name = "fake"

        def generate(self, *args, **kwargs):
            trace.attach_usage({"usage": {"prompt_tokens": 3, "completion_tokens": 2,
                                          "total_tokens": 5}}, 0, 0)
            return {"text": "ok"}

    budget = BudgetClient(FakeClient(), limit=3, trace=trace)
    with ThreadPoolExecutor(max_workers=5) as pool:
        attempts = list(pool.map(lambda _: _try_generate(budget), range(5)))
    assert attempts.count(True) == 3
    assert attempts.count(False) == 2
    spans = trace.export()["spans"]
    assert len(spans) == 5
    assert sum(span["status"] == "budget_exceeded" for span in spans) == 2
    assert sum(span["attributes"].get("total_tokens", 0) for span in spans) == 15


def _try_generate(client):
    try:
        client.generate(messages=[])
        return True
    except RuntimeError:
        return False
