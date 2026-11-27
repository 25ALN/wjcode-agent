"""Small regression set for the boundaries the live benchmark cannot exercise."""

from __future__ import annotations

import json
import threading

from core.events import FINAL, PERMISSION_REQUEST, make_event
from core.multi_agent.graph import LangGraphMultiAgentOrchestrator
from core.multi_agent.models import AgentRole
from core.multi_agent.worker import restricted_registry
from core.runtime.routing import RouteDecision
from tools.file_tool import FileWriteTool
from tools.registry import ToolRegistry


def _result(action):
    return json.dumps({"status": "completed", "summary": action, "evidence": ["observed"],
                       "next_action": action, "failure_kind": "none"})


class Parent:
    session_id = "smoke"
    route = RouteDecision(mode="planning", needs_tools=True, task_kind="implementation",
                          stages=["定位", "验证"])
    tool_registry = None


def test_parallel_explore_joins_before_single_writer():
    barrier = threading.Barrier(2, timeout=2)
    lock = threading.Lock()
    completed = []
    roles = []

    class Worker:
        def __init__(self, task):
            self.task = task

        def run_events(self, task_input):
            role = self.task.role
            with lock:
                roles.append(role.value)
            if role == AgentRole.EXPLORE:
                barrier.wait()
                with lock:
                    completed.append(self.task.id)
                yield make_event(FINAL, {"content": _result("implement")})
            elif role == AgentRole.IMPLEMENT:
                assert len(completed) == 2
                yield make_event(FINAL, {"content": _result("test")})
            elif role == AgentRole.TEST:
                yield make_event(FINAL, {"content": _result("finish")})
            else:
                yield make_event(FINAL, {"content": "done"})

    graph = LangGraphMultiAgentOrchestrator(Parent())
    graph._make_worker = lambda task: Worker(task)
    list(graph.run_events("修复并验证"))
    assert roles.count("explore") == 2
    assert roles.count("implement") == 1
    assert roles.index("implement") > max(i for i, role in enumerate(roles) if role == "explore")
    assert graph._state["node_history"][:4] == [
        "coordinator_dispatch", "explore_parallel", "explore_parallel", "coordinator_gather",
    ]


def test_permission_resume_does_not_replay_completed_branch():
    starts = []
    resumes = []

    class Worker:
        def __init__(self, task):
            self.task = task

        def run_events(self, task_input):
            starts.append(self.task.id)
            if self.task.role == AgentRole.EXPLORE and "测试" in self.task.instruction:
                yield make_event(PERMISSION_REQUEST, {"request_id": "approval"})
            elif self.task.role == AgentRole.EXPLORE:
                yield make_event(FINAL, {"content": _result("implement")})
            elif self.task.role == AgentRole.IMPLEMENT:
                yield make_event(FINAL, {"content": _result("test")})
            elif self.task.role == AgentRole.TEST:
                yield make_event(FINAL, {"content": _result("finish")})
            else:
                yield make_event(FINAL, {"content": "done"})

        def resume_events(self, approved):
            resumes.append((self.task.id, approved))
            yield make_event(FINAL, {"content": _result("implement")})

    graph = LangGraphMultiAgentOrchestrator(Parent())
    graph._make_worker = lambda task: Worker(task)
    first = list(graph.run_events("修复并验证"))
    assert graph.waiting_for_permission
    assert not any(task.role == AgentRole.IMPLEMENT for task in graph.tasks)
    request = next(event for event in first if event.type == PERMISSION_REQUEST)
    list(graph.resume_events(True, request_id=request.data["request_id"]))
    assert starts.count(graph._parallel_tasks[0].id) == 1
    assert starts.count(graph._parallel_tasks[1].id) == 1
    assert resumes == [(graph._parallel_tasks[1].id, True)]
    assert [task.role.value for task in graph.tasks] == ["explore", "explore", "implement", "test"]


def test_write_scope_rejects_outside_and_unlisted_paths(tmp_path):
    source = ToolRegistry()
    source.register(FileWriteTool(str(tmp_path)))
    registry = restricted_registry(source, AgentRole.IMPLEMENT, scope=("allowed.py",))
    assert "[权限拒绝]" in registry.execute("write_file", path="other.py", content="bad")
    assert "[权限拒绝]" in registry.execute("write_file", path="../escape.py", content="bad")
    assert registry.execute("write_file", path="allowed.py", content="ok").startswith("[成功]")
    assert sorted(path.name for path in tmp_path.iterdir()) == ["allowed.py"]
