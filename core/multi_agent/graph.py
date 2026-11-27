"""LangGraph control flow around existing role-restricted AgentRuntime workers."""

from __future__ import annotations

import time
import threading
from typing import Any, Generator, Optional

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Overwrite, Send

from core.events import AGENT_TASK_RESULT, DONE, ERROR, FINAL, PERMISSION_REQUEST, make_event

from .models import AgentRole, AgentTask, TaskStatus, FailureKind
from .orchestrator import MultiAgentOrchestrator
from .contracts import ContractError, parse_worker_result
from .outcome import classify_worker_error
from .coordinator import decide_next
from .state import MultiAgentGraphState
from .worker import WorkerRunner
from .dispatch import MAX_PARALLEL_EXPLORE, plan_explore_batch
from .permissions import current_request, pending_items, replace_result
from .workspace import allowed_path, changed_files, explicit_write_scope, snapshot, workspace_root


GRAPH_EVENT = "multi_agent_graph_event"


class LangGraphMultiAgentOrchestrator(MultiAgentOrchestrator):
    """Serial coordination with bounded read-only Explore fan-out."""

    def __init__(self, parent_runtime: Any, max_retries: int = 2, parallel_explore: bool = True):
        super().__init__(parent_runtime, max_retries=max_retries)
        self._state: Optional[MultiAgentGraphState] = None
        self._resume_approved: Optional[bool] = None
        self._resume_request_id: Optional[str] = None
        self.worker_runner = WorkerRunner(parent_runtime.session_id, self._build_worker_result)
        self._paused_task_id: Optional[str] = None
        self._parallel_tasks: list[AgentTask] = []
        self.parallel_explore = parallel_explore
        self._parallel_result_lock = threading.Lock()
        self._workspace_baselines: dict[str, dict[str, str]] = {}
        self._workspace_root = workspace_root(getattr(parent_runtime, "tool_registry", None))
        self.graph = self._build_graph()

    @property
    def waiting_for_permission(self) -> bool:
        if self._paused_task_id is not None:
            return self.worker_runner.waiting(self._paused_task_id)
        return bool(self._state and self._state.get("active_role") == "parallel_resume"
                    and self.worker_runner.waiting())

    @property
    def waiting_request_id(self) -> Optional[str]:
        if self._state and self._state["active_role"] == "parallel_resume":
            return self._state["pending_request_id"]
        return None

    @staticmethod
    def _worker_output_instruction() -> str:
        return (
            '【输出格式】仅输出 JSON 对象：{"status":"completed|failed","summary":"...",'
            '"evidence":["..."],"next_action":"implement|test|retry_implement|finish",'
            '"failure_kind":"none|assertion_failure|nonzero_exit|timeout|permission_denied|tool_error|cancelled|worker_error"}。'
            "失败时必须指定准确的 failure_kind；只能根据实际工具结果声明通过、改动或验证。"
        )

    def _build_worker_result(
        self, role: AgentRole, final_text: str, tool_evidence: list[str],
        error_text: str, tool_failures: Optional[list[tuple[FailureKind, str]]] = None,
    ):
        from .models import AgentTaskResult

        if error_text:
            return AgentTaskResult(status=TaskStatus.FAILED, summary=error_text,
                                   evidence=self._unique(tool_evidence)[-8:], error=error_text,
                                   failure_kind=classify_worker_error(error_text), result_source="runtime")
        try:
            result = parse_worker_result(final_text, role)
        except ContractError as exc:
            result = AgentTaskResult(status=TaskStatus.FAILED, summary="Worker 结果格式无效",
                                     error=str(exc), failure_kind=FailureKind.PARSE_ERROR,
                                     result_source="parser")
        result.evidence = self._unique([*tool_evidence[-6:], *result.evidence])[:8]
        if (role == AgentRole.TEST and result.result_source == "structured"
                and result.status == TaskStatus.FAILED
                and result.failure_kind in {FailureKind.ASSERTION_FAILURE, FailureKind.NONZERO_EXIT}
                and not tool_failures):
            result.failure_kind = FailureKind.PARSE_ERROR
            result.next_action = "finish"
            result.risks.append("测试失败类别缺少实际工具结果佐证，未自动返工。")
        if tool_failures:
            kind, detail = tool_failures[-1]
            result.status = TaskStatus.FAILED
            result.failure_kind = kind
            result.next_action = "retry_implement" if role == AgentRole.TEST and kind in {
                FailureKind.ASSERTION_FAILURE, FailureKind.NONZERO_EXIT,
            } else "finish"
            result.error = detail
            result.risks.append(f"工具执行失败：{kind.value}")
        return result

    def _build_graph(self) -> Any:
        builder = StateGraph(MultiAgentGraphState)
        builder.add_node("coordinator_dispatch", self._dispatch_node)
        builder.add_node("explore_parallel", self._parallel_explore_node)
        builder.add_node("coordinator_gather", self._gather_node)
        builder.add_node("parallel_resume", self._parallel_resume_node)
        builder.add_node("explore", self._explore_node)
        builder.add_node("implement", self._implement_node)
        builder.add_node("test", self._test_node)
        builder.add_node("coordinator_finalize", self._finalize_node)
        builder.add_conditional_edges(START, lambda state: state["active_role"], {
            "coordinator_dispatch": "coordinator_dispatch",
            "parallel_resume": "parallel_resume",
            "coordinator_gather": "coordinator_gather",
            "explore": "explore", "implement": "implement", "test": "test",
            "coordinator_finalize": "coordinator_finalize",
        })
        builder.add_conditional_edges("coordinator_dispatch", self._fan_out_explore)
        builder.add_edge("explore_parallel", "coordinator_gather")
        builder.add_edge("parallel_resume", "coordinator_gather")
        builder.add_conditional_edges("coordinator_gather", self._after_gather, {
            "implement": "implement", "coordinator_finalize": "coordinator_finalize", "pause": END,
        })
        for role in ("explore", "implement", "test"):
            builder.add_conditional_edges(role, self._next_node, {
                "implement": "implement", "test": "test",
                "coordinator_finalize": "coordinator_finalize", "pause": END,
            })
        builder.add_edge("coordinator_finalize", END)
        return builder.compile()

    def run_events(self, user_input: str) -> Generator[Any, None, None]:
        if self.worker_runner.waiting():
            yield make_event(ERROR, {"message": "当前有等待恢复的多 Agent 工具调用"}, self.parent_runtime.session_id)
            yield make_event(DONE, {}, self.parent_runtime.session_id)
            return
        self.worker_runner.reset()
        self._pending_user_input = user_input
        self.tasks = []
        self._paused_task_id = None
        self._retry_count = 0
        self._parallel_tasks = plan_explore_batch(self.parent_runtime) if self.parallel_explore else []
        self._workspace_baselines.clear()
        self._state = MultiAgentGraphState(
            user_input=user_input,
            plan=(self.parent_runtime._get_planning_context() or "") if hasattr(self.parent_runtime, "_get_planning_context") else "",
            active_role="coordinator_dispatch" if self._parallel_tasks else "explore", status="running",
            pending_permission=False, retry_count=0, max_retries=self.max_retries,
            results=[], explore_result={}, implement_results=[], test_results=[],
            last_test_failure="", node_history=[], final_text="", error="",
            parallel_tasks=[], parallel_task={}, parallel_results=[], pending_request_id="",
        )
        yield make_event(GRAPH_EVENT, {"stage": "graph_start", "node": "graph", "retry_count": 0},
                         self.parent_runtime.session_id)
        yield from self._stream_graph()

    def cancel_pending_events(self) -> Generator[Any, None, None]:
        """Cancel a paused parallel batch without resuming any pending tool."""
        if not self.waiting_for_permission or self._state is None or self._state["active_role"] != "parallel_resume":
            yield make_event(ERROR, {"message": "没有等待取消的并行探索任务"}, self.parent_runtime.session_id)
            yield make_event(DONE, {}, self.parent_runtime.session_id)
            return
        from .models import AgentTaskResult
        results = []
        for item in self._state["parallel_results"]:
            if item["task"]["status"] != "waiting_permission":
                results.append(item)
                continue
            task = self.worker_runner.waiting_task(item["id"])
            self.worker_runner.abandon(task.id)
            task.status = TaskStatus.FAILED
            task.result = AgentTaskResult(
                status=TaskStatus.FAILED, summary="用户取消并行探索审批",
                failure_kind=FailureKind.CANCELLED, result_source="runtime",
                risks=["该子任务未继续执行。"],
            )
            results.append({**item, "task": task.to_dict(), "permission": None})
            yield make_event(AGENT_TASK_RESULT, {"task": task.to_dict()}, self.parent_runtime.session_id)
        self._state = {**self._state, "parallel_results": results,
                       "active_role": "coordinator_gather", "pending_permission": False,
                       "pending_request_id": ""}
        yield from self._stream_graph()

    def resume_events(self, approved: bool, request_id: str | None = None) -> Generator[Any, None, None]:
        if not self.worker_runner.waiting() or self._state is None:
            yield make_event(ERROR, {"message": "没有等待恢复的多 Agent 工具调用"}, self.parent_runtime.session_id)
            yield make_event(DONE, {}, self.parent_runtime.session_id)
            return
        if self._state["active_role"] == "parallel_resume":
            expected = self._state["pending_request_id"]
            if request_id is not None and request_id != expected:
                yield make_event(ERROR, {"message": "审批请求与待恢复的并行子任务不匹配"}, self.parent_runtime.session_id)
                yield make_event(DONE, {}, self.parent_runtime.session_id)
                return
            self._resume_request_id = expected
        self._resume_approved = bool(approved)
        self._state = {**self._state, "pending_permission": False}
        yield make_event(GRAPH_EVENT, {"stage": "graph_resume", "node": self._state["active_role"],
                                       "retry_count": self._retry_count}, self.parent_runtime.session_id)
        yield from self._stream_graph()

    def _stream_graph(self) -> Generator[Any, None, None]:
        assert self._state is not None
        try:
            for chunk in self.graph.stream(
                self._state, stream_mode=["custom", "values"],
                config={"max_concurrency": MAX_PARALLEL_EXPLORE},
            ):
                mode, value = chunk
                if mode == "custom":
                    if "event" in value:
                        event = value["event"]
                        yield make_event(event["type"], event["data"], self.parent_runtime.session_id)
                elif mode == "values":
                    self._state = value
        except Exception as exc:
            self._state = {**self._state, "status": "failed", "error": str(exc)}
            yield make_event(GRAPH_EVENT, {"stage": "task_error", "node": self._state["active_role"],
                                           "retry_count": self._retry_count, "error_type": type(exc).__name__},
                             self.parent_runtime.session_id)
            yield make_event(ERROR, {"message": f"多 Agent 图执行失败: {str(exc)[:200]}"}, self.parent_runtime.session_id)
            yield make_event(DONE, {}, self.parent_runtime.session_id)

    def _emit(self, event_type: str, data: dict[str, Any]) -> None:
        get_stream_writer()({"event": make_event(event_type, data, self.parent_runtime.session_id).to_dict()})

    def _graph_event(self, stage: str, role: str, **extra: Any) -> None:
        self._emit(GRAPH_EVENT, {"stage": stage, "node": role, "retry_count": self._retry_count, **extra})

    def _run_node(self, state: MultiAgentGraphState, task: AgentTask) -> dict[str, Any]:
        role = task.role.value
        started = time.perf_counter()
        resumed = self._paused_task_id is not None
        if not resumed:
            self.tasks.append(task)
            if role in {"implement", "test"} and self._workspace_root is not None:
                self._workspace_baselines[task.id] = snapshot(self._workspace_root)
            self._graph_event("node_start", role, task_id=task.id)
            events = self.worker_runner.execute(task, self._make_worker, self._task_input(task))
        else:
            task = next(item for item in self.tasks if item.id == self._paused_task_id)
            if task.role.value != role:
                raise RuntimeError("恢复的 Worker 角色与 Graph 节点不符")
            self._graph_event("node_start", role, task_id=task.id, resumed=True)
            events = self.worker_runner.execute(task, self._make_worker, "", approved=self._resume_approved)
            self._resume_approved = None
        while True:
            try:
                event = next(events)
                if event.type != AGENT_TASK_RESULT:
                    self._emit_event(event)
            except StopIteration as stop:
                paused = bool(stop.value)
                break
        if paused:
            self._paused_task_id = task.id
            self._graph_event("permission_pending", role, task_id=task.id)
            return {"pending_permission": True, "active_role": role, "status": "waiting_permission"}

        self._paused_task_id = None
        result = task.result
        if role in {"implement", "test"} and self._workspace_root is not None:
            before = self._workspace_baselines.pop(task.id)
            changed = changed_files(before, snapshot(self._workspace_root))
            if result is not None:
                if role == "implement":
                    result.changes = changed
                    outside = [path for path in changed if not allowed_path(path, self._workspace_root, tuple(task.scope))]
                    if outside:
                        result.status = TaskStatus.FAILED
                        result.failure_kind = FailureKind.PERMISSION_DENIED
                        result.next_action = "finish"
                        result.error = "实际文件改动超出任务范围: " + ", ".join(outside)
                        result.risks.append(result.error)
                    elif not changed and result.status == TaskStatus.COMPLETED:
                        result.risks.append("未观测到工作区文件变化；实现可能无需改动。")
                elif changed:
                    result.status = TaskStatus.FAILED
                    result.failure_kind = FailureKind.TOOL_ERROR
                    result.next_action = "finish"
                    result.error = "Test 阶段修改了工作区文件: " + ", ".join(changed)
                    result.risks.append(result.error)
                elif not result.verification and result.status == TaskStatus.COMPLETED:
                    result.risks.append("未观察到 execute_code 工具结果；不能据此确认测试已通过。")
                task.status = result.status
        self._emit(AGENT_TASK_RESULT, {"task": task.to_dict()})
        self._graph_event("node_complete" if result and result.status == TaskStatus.COMPLETED else "node_failed",
                          role, task_id=task.id, elapsed_ms=round((time.perf_counter() - started) * 1000, 3))
        update = {
            "pending_permission": False, "status": result.status.value if result else "failed",
            "results": [*state["results"], task.to_dict()],
            "node_history": [*state["node_history"], role],
            "error": (result.error or "") if result else "Worker 未返回结果",
            "retry_count": self._retry_count,
        }
        if role == "explore":
            update["explore_result"] = task.to_dict()
        elif role == "implement":
            update["implement_results"] = [*state["implement_results"], task.to_dict()]
        elif role == "test":
            update["test_results"] = [*state["test_results"], task.to_dict()]
            if result and result.status == TaskStatus.FAILED:
                update["last_test_failure"] = result.error or result.summary
        return update

    def _emit_event(self, event: Any) -> None:
        self._emit(event.type, event.data)

    def _dispatch_node(self, state: MultiAgentGraphState) -> dict[str, Any]:
        tasks = [{"order": index, "task": task.to_dict()} for index, task in enumerate(self._parallel_tasks)]
        self._graph_event("node_start", "coordinator_dispatch", task_count=len(tasks))
        return {"parallel_tasks": tasks, "node_history": [*state["node_history"], "coordinator_dispatch"]}

    @staticmethod
    def _fan_out_explore(state: MultiAgentGraphState) -> list[Send]:
        return [Send("explore_parallel", {"parallel_task": item}) for item in state["parallel_tasks"]]

    def _parallel_explore_node(self, state: MultiAgentGraphState) -> dict[str, Any]:
        item = state["parallel_task"]
        payload = item["task"]
        task = AgentTask(
            role=AgentRole.EXPLORE, instruction=payload["instruction"],
            acceptance_criteria=payload["acceptance_criteria"], id=payload["id"],
        )
        started = time.perf_counter()
        self._graph_event("node_start", "explore_parallel", task_id=task.id, order=item["order"])
        events = self.worker_runner.execute(task, self._make_parallel_worker, self._task_input(task))
        permission = None
        while True:
            try:
                event = next(events)
            except StopIteration as stop:
                paused = bool(stop.value)
                break
            if event.type == PERMISSION_REQUEST:
                permission = event.data
            else:
                self._emit_event(event)
        if paused and not permission:
            raise RuntimeError("并行 Worker 等待审批但缺少审批事件")
        with self._parallel_result_lock:
            original = next(item for item in self._parallel_tasks if item.id == task.id)
            original.status = task.status
            original.result = task.result
        self._graph_event("permission_pending" if paused else "node_complete" if task.status == TaskStatus.COMPLETED else "node_failed",
                          "explore_parallel", task_id=task.id, order=item["order"],
                          elapsed_ms=round((time.perf_counter() - started) * 1000, 3))
        return {"parallel_results": [{"id": task.id, "order": item["order"],
                                      "task": task.to_dict(), "permission": permission}]}

    def _parallel_resume_node(self, state: MultiAgentGraphState) -> dict[str, Any]:
        request_id = self._resume_request_id
        item = next((entry for entry in pending_items(state["parallel_results"])
                     if entry.get("permission", {}).get("request_id") == request_id), None)
        if item is None:
            raise RuntimeError("没有匹配审批请求的并行 Worker")
        task = self.worker_runner.waiting_task(item["id"])
        approved = bool(self._resume_approved)
        self._graph_event("node_start", "parallel_resume", task_id=task.id, resumed=True)
        events = self.worker_runner.execute(task, self._make_parallel_worker, "", approved=approved)
        self._resume_approved = None
        self._resume_request_id = None
        permission = None
        while True:
            try:
                event = next(events)
            except StopIteration as stop:
                paused = bool(stop.value)
                break
            if event.type == PERMISSION_REQUEST:
                permission = event.data
            else:
                self._emit_event(event)
        if paused and not permission:
            raise RuntimeError("恢复后再次等待审批但缺少审批事件")
        if not approved and not paused:
            from .models import AgentTaskResult
            task.status = TaskStatus.FAILED
            if task.result is None:
                task.result = AgentTaskResult(status=TaskStatus.FAILED, summary="用户拒绝并行探索权限")
            task.result.status = TaskStatus.FAILED
            task.result.failure_kind = FailureKind.PERMISSION_DENIED
            task.result.next_action = "finish"
            task.result.error = "用户拒绝并行探索权限"
            self._emit(AGENT_TASK_RESULT, {"task": task.to_dict()})
        replacement = {"id": task.id, "order": item["order"], "task": task.to_dict(),
                       "permission": permission if paused else None}
        self._graph_event("permission_pending" if paused else "node_complete" if task.status == TaskStatus.COMPLETED else "node_failed",
                          "parallel_resume", task_id=task.id)
        return {"parallel_results": Overwrite(replace_result(state["parallel_results"], replacement))}

    def _gather_node(self, state: MultiAgentGraphState) -> dict[str, Any]:
        results = state["parallel_results"]
        if len(results) != len(state["parallel_tasks"]):
            raise RuntimeError("并行 Explore 结果数量与派发任务不一致")
        if len({item["id"] for item in results}) != len(results):
            raise RuntimeError("并行 Explore 结果 ID 重复")
        permission = current_request(results)
        if permission:
            permission = {**permission, "parallel_batch": True}
            self._emit(PERMISSION_REQUEST, permission)
            self._graph_event("permission_pending", "coordinator_gather",
                              task_id=permission.get("agent_task_id"), request_id=permission.get("request_id"))
            return {"active_role": "parallel_resume", "pending_permission": True,
                    "pending_request_id": permission["request_id"], "status": "waiting_permission"}
        if any(item["task"]["status"] == "waiting_permission" for item in results):
            raise RuntimeError("并行 Explore 等待审批但缺少请求信息")
        self.tasks.extend(self._parallel_tasks)
        for task, item in zip(self._parallel_tasks, results):
            if task.id != item["id"]:
                raise RuntimeError("并行 Explore 结果顺序或 ID 不匹配")
            task.status = TaskStatus(item["task"]["status"])
            task.result = self._result_from_dict(item["task"]["result"])
        failed = any(task.status != TaskStatus.COMPLETED for task in self.tasks)
        needs_implement = any(task.result.next_action == "implement" for task in self.tasks)
        missing_evidence = not failed and needs_implement and any(not task.result.evidence for task in self._parallel_tasks)
        if missing_evidence:
            failed = True
            for task in self._parallel_tasks:
                if not task.result.evidence:
                    task.result.risks.append("探索结果缺少可核验证据，未进入写入阶段。")
        if missing_evidence:
            results = [{**item, "task": task.to_dict()} for item, task in zip(results, self._parallel_tasks)]
        self._graph_event("node_complete", "coordinator_gather", task_count=len(results),
                          failed=failed, destination="coordinator_finalize" if failed or not needs_implement else "implement")
        return {
            "results": [item["task"] for item in results],
            "explore_result": {"status": "failed" if failed else "completed", "tasks": [item["task"] for item in results]},
            "node_history": [*state["node_history"], *(["explore_parallel"] * len(results)), "coordinator_gather"],
            "status": "failed" if failed else "completed",
            "error": "并行探索未全部完成" if failed else "",
            "pending_permission": False, "pending_request_id": "",
        }

    def _make_parallel_worker(self, task: AgentTask):
        from .worker import make_worker_runtime
        # Tests can substitute the worker factory; real workers get independent tool instances.
        if "_make_worker" in self.__dict__:
            return self._make_worker(task)
        return make_worker_runtime(self.parent_runtime, task, isolated_tools=True)

    def _after_gather(self, state: MultiAgentGraphState) -> str:
        if state["pending_permission"]:
            return "pause"
        if state["status"] == "failed":
            return "coordinator_finalize"
        if any(item["task"]["status"] != "completed" for item in state["parallel_results"]):
            return "coordinator_finalize"
        if any(item["task"]["result"]["next_action"] == "implement" for item in state["parallel_results"]):
            return "implement"
        return "coordinator_finalize"

    @staticmethod
    def _result_from_dict(data: dict[str, Any]):
        from .models import AgentTaskResult
        return AgentTaskResult(
            status=TaskStatus(data["status"]), summary=data["summary"], evidence=data["evidence"],
            next_action=data["next_action"], changes=data["changes"], verification=data["verification"],
            risks=data["risks"], error=data["error"], failure_kind=FailureKind(data["failure_kind"]),
            result_source=data["result_source"],
        )

    def _explore_node(self, state: MultiAgentGraphState) -> dict[str, Any]:
        return self._run_node(state, self._new_explore_task())

    def _implement_node(self, state: MultiAgentGraphState) -> dict[str, Any]:
        previous = state["results"][-1] if state["results"] else None
        retry = bool(previous and previous["role"] == "test" and previous["result"]["status"] == "failed")
        if retry and self._paused_task_id is None:
            self._retry_count = state["retry_count"] + 1
        task = self._new_implement_task(retry=retry)
        task.scope = list(explicit_write_scope(self._pending_user_input))
        return self._run_node(state, task)

    def _test_node(self, state: MultiAgentGraphState) -> dict[str, Any]:
        update = self._run_node(state, self._new_test_task())
        if update.get("pending_permission"):
            return update
        result = self.tasks[-1].result
        if result and result.status == TaskStatus.FAILED and result.next_action == "retry_implement":
            decision = decide_next(AgentRole.TEST, result, state["retry_count"], state["max_retries"])
            if decision.destination != "implement":
                result.next_action = "finish"
            if decision.retry_exhausted:
                result.risks.append(f"测试仍失败，已达到最大重试次数 ({state['max_retries']})。")
            update["results"][-1] = self.tasks[-1].to_dict()
            update["test_results"][-1] = self.tasks[-1].to_dict()
        return update

    def _next_node(self, state: MultiAgentGraphState) -> str:
        if state["pending_permission"]:
            return "pause"
        task = state["results"][-1]
        result = task["result"]
        role = task["role"]
        decision = decide_next(AgentRole(role), self.tasks[-1].result, state["retry_count"], state["max_retries"])
        next_node = decision.destination
        if role == "test" and next_node == "implement":
            self._graph_event("retry_start", role, retry_count=state["retry_count"] + 1, reason=result["summary"])
        self._graph_event("route", role, destination=next_node, reason=decision.reason)
        return next_node

    def _results_text(self) -> str:
        summary = super()._results_text()
        observed = []
        for task in self.tasks:
            if task.result is None:
                continue
            if task.role == AgentRole.IMPLEMENT:
                observed.append("实际工作区改动: " + (", ".join(task.result.changes) or "未观测到"))
            if task.role == AgentRole.TEST:
                observed.append("实际测试工具结果: " + (" | ".join(task.result.verification) or "未观测到"))
        risks = [risk for task in self.tasks if task.result for risk in task.result.risks]
        return summary + ("\n\n" + "\n".join(observed) if observed else "") + (
            "\n\n限制与风险: " + " | ".join(risks) if risks else "")

    def _finalize_node(self, state: MultiAgentGraphState) -> dict[str, Any]:
        self._graph_event("node_start", "coordinator_finalize")
        final_text = ""
        terminal_events = []
        for event in self._run_coordinator():
            if event.type == FINAL:
                final_text = str(event.data.get("content") or "")
            elif event.type == ERROR:
                final_text = ""
            if event.type in {FINAL, ERROR, DONE}:
                terminal_events.append(event)
            else:
                self._emit_event(event)
        self._graph_event("task_end", "coordinator_finalize", status="completed" if final_text else "failed")
        for event in terminal_events:
            self._emit_event(event)
        return {"node_history": [*state["node_history"], "coordinator_finalize"],
                "final_text": final_text, "status": "completed" if final_text else "failed",
                "retry_count": self._retry_count}
