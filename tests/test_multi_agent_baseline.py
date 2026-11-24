"""Deterministic baseline for the existing multi-agent scheduler.

Run with ``venv/bin/python -m pytest tests/test_multi_agent_baseline.py``.
The same cases are replayed against the LangGraph runner during migration.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from core.events import ERROR, FINAL, TOOL_CALL, TOOL_RESULT, make_event
from core.multi_agent.models import AgentRole
from core.multi_agent.orchestrator import MultiAgentOrchestrator


CASES: dict[str, list[dict[str, Any]]] = {
    "normal": [
        {"role": "explore", "text": "状态: completed\n摘要: 已定位代码\n证据: a.py\n下一步: implement"},
        {"role": "implement", "text": "状态: completed\n摘要: 已修改 a.py\n证据: diff\n下一步: test"},
        {"role": "test", "text": "状态: completed\n摘要: 测试通过\n证据: 1 passed\n下一步: finish"},
        {"role": "coordinator", "text": "任务完成"},
    ],
    "retry_pass": [
        {"role": "explore", "text": "状态: completed\n摘要: 已定位代码\n证据: a.py\n下一步: implement"},
        {"role": "implement", "text": "状态: completed\n摘要: 第一次修改\n下一步: test"},
        {"role": "test", "text": "状态: failed\n摘要: 测试失败\n证据: AssertionError: expected 2\n下一步: retry_implement"},
        {"role": "implement", "text": "状态: completed\n摘要: 根据 AssertionError 修正\n下一步: test"},
        {"role": "test", "text": "状态: completed\n摘要: 测试通过\n证据: 1 passed\n下一步: finish"},
        {"role": "coordinator", "text": "第二次修改通过"},
    ],
    "retry_limit": [
        {"role": "explore", "text": "状态: completed\n摘要: 已定位代码\n下一步: implement"},
        {"role": "implement", "text": "状态: completed\n摘要: 第一次修改\n下一步: test"},
        {"role": "test", "text": "状态: failed\n摘要: 测试失败\n证据: AssertionError: one\n下一步: retry_implement"},
        {"role": "implement", "text": "状态: completed\n摘要: 第二次修改\n下一步: test"},
        {"role": "test", "text": "状态: failed\n摘要: 测试失败\n证据: AssertionError: two\n下一步: retry_implement"},
        {"role": "coordinator", "text": "测试仍失败"},
    ],
    "explore_finish": [
        {"role": "explore", "text": "状态: completed\n摘要: 无需修改\n下一步: finish"},
        {"role": "coordinator", "text": "只读结束"},
    ],
    "explore_error": [
        {"role": "explore", "error": "探索工具异常"},
        {"role": "coordinator", "text": "探索失败，未修改"},
    ],
    "implement_error": [
        {"role": "explore", "text": "状态: completed\n摘要: 已定位\n下一步: implement"},
        {"role": "implement", "error": "编辑工具异常"},
        {"role": "coordinator", "text": "实现失败，未测试"},
    ],
    "test_tool_error": [
        {"role": "explore", "text": "状态: completed\n摘要: 已定位\n下一步: implement"},
        {"role": "implement", "text": "状态: completed\n摘要: 已修改\n下一步: test"},
        {"role": "test", "error": "测试命令执行异常"},
        {"role": "implement", "text": "状态: completed\n摘要: 错误重试\n下一步: test"},
        {"role": "test", "text": "状态: completed\n摘要: 测试通过"},
        {"role": "coordinator", "text": "结束"},
    ],
}


class FakeParent:
    session_id = "benchmark"


class ScriptedWorker:
    def __init__(self, outcome: dict[str, Any], calls: list[dict[str, str]], role: AgentRole):
        self.outcome = outcome
        self.calls = calls
        self.role = role

    def run_events(self, task_input: str):
        self.calls.append({"role": self.role.value, "input": task_input})
        if self.role != AgentRole.COORDINATOR:
            yield make_event(TOOL_CALL, {"tool_name": "fake"})
            yield make_event(TOOL_RESULT, {"result": "fixture evidence"})
        if "error" in self.outcome:
            yield make_event(ERROR, {"message": self.outcome["error"]})
        else:
            yield make_event(FINAL, {"content": self.outcome["text"]})


def run_case(case_id: str, scheduler_type=MultiAgentOrchestrator) -> dict[str, Any]:
    script = CASES[case_id]
    if scheduler_type.__name__ == "LangGraphMultiAgentOrchestrator" and case_id == "test_tool_error":
        script = [*script[:3], script[-1]]
    outcomes = iter(script)
    calls: list[dict[str, str]] = []
    scheduler = scheduler_type(FakeParent(), max_retries=1)

    def make_worker(task):
        outcome = next(outcomes)
        assert outcome["role"] == task.role.value
        return ScriptedWorker(outcome, calls, task.role)

    scheduler._make_worker = make_worker
    start = time.perf_counter()
    events = list(scheduler.run_events("请修复 a.py 并验证"))
    elapsed_ms = (time.perf_counter() - start) * 1000
    task_results = [event.data["task"] for event in events if event.type == "agent_task_result"]
    return {
        "case_id": case_id,
        "scheduler": scheduler_type.__name__,
        "completed": any(event.type == FINAL for event in events),
        "node_sequence": [call["role"] for call in calls],
        "node_counts": {role: sum(call["role"] == role for call in calls) for role in {call["role"] for call in calls}},
        "retry_count": sum(call["role"] == "implement" for call in calls) - int(any(call["role"] == "implement" for call in calls)),
        "final_status": task_results[-1]["status"] if task_results else "unavailable",
        "errors": [event.data["message"] for event in events if event.type == ERROR],
        "elapsed_ms": round(elapsed_ms, 3),
        "token_usage": "unavailable",
        "tool_calls": sum(event.type == TOOL_CALL for event in events),
        "changed_files": "unavailable",
        "test_results": [item["result"] for item in task_results if item["role"] == "test"],
        "worker_inputs": calls,
    }


@pytest.mark.parametrize("case_id", list(CASES))
def test_old_scheduler_baseline(case_id: str):
    result = run_case(case_id)
    assert result["completed"]
    assert result["node_sequence"] == [item["role"] for item in CASES[case_id]]
    if case_id == "retry_pass":
        assert "AssertionError: expected 2" in result["worker_inputs"][3]["input"]
    if case_id == "retry_limit":
        assert result["retry_count"] == 1
        assert len(result["test_results"]) == 2
    if case_id == "test_tool_error":
        # Existing behavior incorrectly retries implementation on execution errors.
        assert result["retry_count"] == 1


def test_write_baseline_metrics(tmp_path: Path):
    records = [{key: value for key, value in run_case(case_id).items() if key != "worker_inputs"} for case_id in CASES]
    output = tmp_path / "old_scheduler.json"
    output.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    loaded = json.loads(output.read_text(encoding="utf-8"))
    assert len(loaded) == len(CASES)
    assert all(record["elapsed_ms"] >= 0 for record in loaded)
