"""Run one isolated worker task and retain only its own approval handle."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Callable, Generator, Iterable

from core.memory import ShortMemory
from tools.registry import ToolRegistry

from core.events import (
    AGENT_TASK_RESULT, AGENT_TASK_UPDATE, ERROR, FINAL, PERMISSION_REQUEST,
    TOOL_CALL, TOOL_RESULT, AgentEvent, make_event,
)

from .models import AgentRole, AgentTask, AgentTaskResult, FailureKind, TaskStatus
from .outcome import classify_tool_result
from .workspace import ScopedWriteTool, workspace_root


ROLE_TOOLS = {
    AgentRole.EXPLORE: ("ls", "grep", "read_file"),
    AgentRole.IMPLEMENT: ("ls", "grep", "read_file", "edit_file", "write_file"),
    AgentRole.TEST: ("ls", "grep", "read_file", "execute_code"),
    AgentRole.COORDINATOR: (),
}

ROLE_PROMPTS = {
    AgentRole.EXPLORE: (
        "你是 ExploreAgent，只负责只读代码探索和证据收集。"
        "只能根据实际工具结果下结论；不要修改文件、运行命令或猜测实现。"
        "最终输出应包含相关文件、调用链、根因假设和不确定项。"
    ),
    AgentRole.IMPLEMENT: (
        "你是 ImplementAgent，只在明确任务范围内实现修改。"
        "先阅读必要文件，再作最小改动；不要联网、删除文件或扩大修改范围。"
        "最终输出应列出修改文件、行为变化、未验证风险和建议验证命令。"
    ),
    AgentRole.TEST: (
        "你是 TestAgent，独立验证前序改动。"
        "只读取代码和执行测试/检查，不修改业务文件。"
        "最终输出必须明确通过、失败或阻塞，并列出实际运行命令和关键结果。"
    ),
    AgentRole.COORDINATOR: (
        "你是 CoordinatorAgent。根据用户需求和各 Worker 的结构化结果给出最终答复。"
        "只能把有证据或已验证的内容表述为结论；明确剩余风险和阻塞。"
        "不要声称自己执行了未出现在 Worker 结果中的操作。"
    ),
}


def restricted_registry(source: ToolRegistry | None, role: AgentRole, *, isolated: bool = False,
                        scope: tuple[str, ...] = ()) -> ToolRegistry | None:
    allowed = ROLE_TOOLS[role]
    if source is None or not allowed:
        return None
    registry = ToolRegistry()
    root = workspace_root(source) if role == AgentRole.IMPLEMENT else None
    for name in allowed:
        tool = source.get(name)
        if tool is not None:
            if isolated:
                try:
                    tool = copy.deepcopy(tool)
                except Exception as exc:
                    raise RuntimeError(f"并行 Worker 无法隔离工具 {name}: {exc}") from exc
            if root is not None and name in {"edit_file", "write_file"}:
                tool = ScopedWriteTool(tool, root, scope)
            registry.register(tool)
    return registry


def make_worker_runtime(parent: Any, task: AgentTask, *, isolated_tools: bool = False) -> Any:
    """Give each task its own Runtime, memory and restricted registry."""
    from core.runtime.agent_runtime import AgentRuntime

    return AgentRuntime(
        llm_client=parent.llm,
        memory=ShortMemory(max_length=24, max_tokens=min(parent.max_conversation_tokens, 12000)),
        system_prompt=ROLE_PROMPTS[task.role] + "\n已有工作记录（仅作证据参考）：\n"
        + (parent._get_scratchpad_context() or ""),
        tool_registry=restricted_registry(parent.tool_registry, task.role, isolated=isolated_tools,
                                          scope=tuple(task.scope)),
        permission_fn=parent.permission_fn,
        session_id=parent.session_id,
    )


@dataclass
class WorkerHandle:
    task: AgentTask
    runtime: Any
    waiting_for_permission: bool = False
    final_text: str = ""
    error_text: str = ""
    evidence: list[str] = field(default_factory=list)
    failures: list[tuple[FailureKind, str]] = field(default_factory=list)
    verification: list[str] = field(default_factory=list)


class WorkerRunner:
    """Own runtime handles by task ID; never use a global active worker slot."""

    def __init__(
        self,
        session_id: str,
        result_builder: Callable[[Any, str, list[str], str, list[tuple[FailureKind, str]]], AgentTaskResult],
    ) -> None:
        self.session_id = session_id
        self.result_builder = result_builder
        self.handles: dict[str, WorkerHandle] = {}
        self._handles_lock = Lock()
        self._reserved_ids: set[str] = set()

    def reset(self) -> None:
        with self._handles_lock:
            if self.handles or self._reserved_ids:
                raise RuntimeError("仍有未结束的 Worker 任务")
            self.handles.clear()

    def waiting(self, task_id: str | None = None) -> bool:
        with self._handles_lock:
            if task_id is not None:
                handle = self.handles.get(task_id)
                return bool(handle and handle.waiting_for_permission)
            return any(handle.waiting_for_permission for handle in self.handles.values())

    def waiting_task(self, task_id: str) -> AgentTask:
        with self._handles_lock:
            handle = self.handles.get(task_id)
            if handle is None or not handle.waiting_for_permission:
                raise RuntimeError(f"没有等待恢复的 Worker 任务: {task_id}")
            return handle.task

    def abandon(self, task_id: str) -> None:
        """Drop a blocked read-only branch without executing the pending tool."""
        with self._handles_lock:
            handle = self.handles.get(task_id)
            if handle is None or not handle.waiting_for_permission:
                raise RuntimeError(f"没有等待放弃的 Worker 任务: {task_id}")
            self.handles.pop(task_id)

    def execute(
        self,
        task: AgentTask,
        worker_factory: Callable[[AgentTask], Any],
        task_input: str,
        approved: bool | None = None,
    ) -> Generator[AgentEvent, None, bool]:
        """Yield task events; return True only when this task awaits permission."""
        if approved is None:
            with self._handles_lock:
                if task.id in self.handles or task.id in self._reserved_ids:
                    raise RuntimeError(f"Worker 任务已存在: {task.id}")
                self._reserved_ids.add(task.id)
            task.status = TaskStatus.RUNNING
            yield self._task_event(task, "开始执行")
            try:
                runtime = worker_factory(task)
                events = runtime.run_events(task_input)
                handle = WorkerHandle(task, runtime)
                with self._handles_lock:
                    self.handles[task.id] = handle
            except Exception as exc:
                events = [make_event(ERROR, {"message": str(exc)}, self.session_id)]
                handle = WorkerHandle(task, None)
        else:
            with self._handles_lock:
                handle = self.handles.get(task.id)
                if handle is None or not handle.waiting_for_permission or handle.task is not task:
                    raise RuntimeError(f"没有等待恢复的 Worker 任务: {task.id}")
                handle.waiting_for_permission = False
            task.status = TaskStatus.RUNNING
            yield self._task_event(task, "权限已确认，继续执行")
            try:
                events = handle.runtime.resume_events(bool(approved))
            except Exception as exc:
                events = [make_event(ERROR, {"message": str(exc)}, self.session_id)]

        try:
            paused = yield from self._consume(handle, events)
        except Exception as exc:
            task.result = self.result_builder(task.role, "", [], str(exc), [])
            task.status = TaskStatus.FAILED
            yield self._task_event(task, "执行异常")
            yield make_event(AGENT_TASK_RESULT, {"task": task.to_dict()}, self.session_id)
            paused = False
        if paused:
            with self._handles_lock:
                self.handles[task.id].waiting_for_permission = True
                self._reserved_ids.discard(task.id)
        else:
            with self._handles_lock:
                self.handles.pop(task.id, None)
                self._reserved_ids.discard(task.id)
        return paused

    def _consume(self, handle: WorkerHandle, events: Iterable[AgentEvent]) -> Generator[AgentEvent, None, bool]:
        task = handle.task
        for event in events:
            if event.type == PERMISSION_REQUEST:
                task.status = TaskStatus.WAITING_PERMISSION
                yield self._task_event(task, "等待用户确认工具权限")
                yield make_event(PERMISSION_REQUEST, {
                    **event.data, "agent_role": task.role.value, "agent_task_id": task.id,
                }, self.session_id)
                return True
            if event.type in {TOOL_CALL, TOOL_RESULT}:
                payload = {**event.data, "agent_role": task.role.value, "agent_task_id": task.id}
                yield make_event(event.type, payload, self.session_id)
                if event.type == TOOL_RESULT:
                    value = str(payload.get("result") or payload.get("content") or "").strip()
                    if value:
                        handle.evidence.append(value[:500])
                    kind = classify_tool_result(task.role, str(payload.get("name") or ""), value)
                    if task.role == AgentRole.TEST and payload.get("name") == "execute_code":
                        handle.verification.append(f"execute_code: {value[:500]}")
                    if kind != FailureKind.NONE:
                        handle.failures.append((kind, value[:500]))
                continue
            if event.type == FINAL:
                handle.final_text = str(event.data.get("content") or "").strip()
            elif event.type == ERROR:
                handle.error_text = str(event.data.get("message") or "").strip()

        task.result = self.result_builder(
            task.role, handle.final_text, handle.evidence, handle.error_text, handle.failures,
        )
        if task.role == AgentRole.TEST:
            task.result.verification = handle.verification[-8:]
        task.status = task.result.status
        yield self._task_event(task, "执行完成")
        yield make_event(AGENT_TASK_RESULT, {"task": task.to_dict()}, self.session_id)
        return False

    def _task_event(self, task: AgentTask, message: str) -> AgentEvent:
        return make_event(AGENT_TASK_UPDATE, {"task": task.to_dict(), "message": message}, self.session_id)
