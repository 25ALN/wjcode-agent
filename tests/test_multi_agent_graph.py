"""Graph routing and compatibility regressions on the same fixed old cases."""

from __future__ import annotations

import pytest

from core.events import DONE, FINAL, PERMISSION_REQUEST, make_event
from core.multi_agent.graph import LangGraphMultiAgentOrchestrator
from core.multi_agent.models import AgentRole

from test_multi_agent_baseline import CASES, FakeParent, run_case


@pytest.mark.parametrize("case_id", list(CASES))
def test_graph_case(case_id: str):
    result = run_case(case_id, LangGraphMultiAgentOrchestrator)
    expected = [item["role"] for item in CASES[case_id]]
    if case_id == "test_tool_error":
        expected = ["explore", "implement", "test", "coordinator"]
    assert result["completed"]
    assert result["node_sequence"] == expected
    if case_id == "retry_pass":
        assert "AssertionError: expected 2" in result["worker_inputs"][3]["input"]
    if case_id == "retry_limit":
        assert result["retry_count"] == 1
        assert len(result["test_results"]) == 2
        assert "最大重试次数 (1)" in result["worker_inputs"][-1]["input"]
    if case_id == "test_tool_error":
        assert result["retry_count"] == 0


def test_graph_permission_pause_and_resume_without_restarting_worker():
    workers = []

    class PausingWorker:
        def __init__(self, role: AgentRole):
            self.role = role
            self.starts = 0
            self.resumes = 0

        def run_events(self, task_input: str):
            self.starts += 1
            if self.role == AgentRole.IMPLEMENT:
                yield make_event(PERMISSION_REQUEST, {"request_id": "approval-1"})
            elif self.role == AgentRole.EXPLORE:
                yield make_event(FINAL, {"content": "状态: completed\n摘要: 找到 a.py\n下一步: implement"})
            else:
                yield make_event(FINAL, {"content": "完成"})

        def resume_events(self, approved: bool):
            self.resumes += 1
            yield make_event(FINAL, {"content": "状态: completed\n摘要: 已修改\n下一步: test"})

    scheduler = LangGraphMultiAgentOrchestrator(FakeParent())

    def make_worker(task):
        worker = PausingWorker(task.role)
        workers.append(worker)
        return worker

    scheduler._make_worker = make_worker
    before = list(scheduler.run_events("修改并验证 a.py"))
    assert any(event.type == PERMISSION_REQUEST for event in before)
    assert not any(event.type == FINAL for event in before)
    assert scheduler.waiting_for_permission

    after = list(scheduler.resume_events(True))
    assert [worker.role.value for worker in workers] == ["explore", "implement", "test", "coordinator"]
    assert workers[1].starts == 1
    assert workers[1].resumes == 1
    assert [event.type for event in after if event.type in {FINAL, DONE}] == [FINAL, DONE]
    assert scheduler._state["node_history"] == ["explore", "implement", "test", "coordinator_finalize"]
    assert len(scheduler._state["implement_results"]) == 1


@pytest.mark.parametrize("failure", ["测试超时", "command not found", "Permission denied", "测试工具异常"])
def test_graph_test_execution_failure_does_not_retry_implementation(failure: str):
    outcomes = iter([
        "状态: completed\n摘要: 已定位\n下一步: implement",
        "状态: completed\n摘要: 已修改\n下一步: test",
        f"状态: failed\n摘要: {failure}\n下一步: retry_implement",
        "总结执行故障",
    ])
    called = []

    class Worker:
        def __init__(self, role):
            self.role = role

        def run_events(self, task_input):
            called.append(self.role.value)
            yield make_event(FINAL, {"content": next(outcomes)})

    scheduler = LangGraphMultiAgentOrchestrator(FakeParent(), max_retries=2)
    scheduler._make_worker = lambda task: Worker(task.role)
    events = list(scheduler.run_events("修改并验证"))
    assert called == ["explore", "implement", "test", "coordinator"]
    assert scheduler._state["last_test_failure"] == failure
    assert any(event.type == FINAL for event in events)


@pytest.mark.parametrize("broken_role", [AgentRole.EXPLORE, AgentRole.IMPLEMENT, AgentRole.TEST])
def test_graph_worker_exception_is_recorded_and_stops(broken_role: AgentRole):
    called = []

    class Worker:
        def __init__(self, role):
            self.role = role

        def run_events(self, task_input):
            called.append(self.role.value)
            if self.role == broken_role:
                raise RuntimeError(f"{self.role.value} worker crashed")
            if self.role == AgentRole.EXPLORE:
                content = "状态: completed\n摘要: 找到代码\n下一步: implement"
            elif self.role == AgentRole.IMPLEMENT:
                content = "状态: completed\n摘要: 已修改\n下一步: test"
            else:
                content = "状态: completed\n摘要: 测试通过"
            yield make_event(FINAL, {"content": content})

    scheduler = LangGraphMultiAgentOrchestrator(FakeParent())
    scheduler._make_worker = lambda task: Worker(task.role)
    events = list(scheduler.run_events("修改并验证"))
    assert called[-1] == "coordinator"
    assert scheduler.tasks[-1].status.value == "failed"
    assert broken_role.value in scheduler.tasks[-1].result.error
    assert any(event.type == FINAL for event in events)


def test_graph_real_worker_uses_existing_tool_approval(tmp_path):
    from core.permission import PermissionManager
    from core.runtime.agent_runtime import AgentRuntime
    from core.web_permission import WebPermissionController
    from tools.file_tool import FileReadTool, FileWriteTool
    from tools.registry import ToolRegistry

    class FakeLLM:
        def __init__(self):
            self.responses = iter([
                {"text": "状态: completed\n摘要: 已定位目标\n下一步: implement"},
                {"function_call": {"name": "write_file", "args": {"path": "approved.txt", "content": "approved"}}},
                {"text": "状态: completed\n摘要: 已写入\n下一步: test"},
                {"text": "状态: completed\n摘要: 已验证\n下一步: finish"},
                {"text": "最终完成"},
            ])

        def generate(self, messages, tools=None):
            return next(self.responses)

    registry = ToolRegistry()
    registry.register(FileReadTool(workspace_root=str(tmp_path)))
    registry.register(FileWriteTool(workspace_root=str(tmp_path)))
    controller = WebPermissionController(PermissionManager(registry, project_root=str(tmp_path)))
    runtime = AgentRuntime(
        llm_client=FakeLLM(), tool_registry=registry, permission_fn=controller.approve,
        system_prompt="test", enable_multi_agent=False,
    )
    scheduler = LangGraphMultiAgentOrchestrator(runtime)
    before = list(scheduler.run_events("请修改 approved.txt 并测试"))
    pending = next(event for event in before if event.type == PERMISSION_REQUEST)
    assert not (tmp_path / "approved.txt").exists()
    assert scheduler.waiting_for_permission

    assert controller.resolve(pending.data["request_id"], True)
    after = list(scheduler.resume_events(True))
    assert (tmp_path / "approved.txt").read_text(encoding="utf-8") == "approved"
    assert [event.data["content"] for event in after if event.type == FINAL] == ["最终完成"]
    assert [task.role.value for task in scheduler.tasks] == ["explore", "implement", "test"]
