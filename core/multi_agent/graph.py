"""LangGraph control flow around existing role-restricted AgentRuntime workers."""

from __future__ import annotations

import time
from typing import Any, Generator, Optional

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from core.events import AGENT_TASK_RESULT, AGENT_TASK_UPDATE, DONE, ERROR, FINAL, make_event

from .models import AgentRole, AgentTask, TaskStatus
from .orchestrator import MultiAgentOrchestrator
from .state import MultiAgentGraphState


GRAPH_EVENT = "multi_agent_graph_event"


class LangGraphMultiAgentOrchestrator(MultiAgentOrchestrator):
    """Serial graph runner; tool execution and approval stay with the workers."""

    def __init__(self, parent_runtime: Any, max_retries: int = 2):
        super().__init__(parent_runtime, max_retries=max_retries)
        self._state: Optional[MultiAgentGraphState] = None
        self._resume_approved: Optional[bool] = None
        self.graph = self._build_graph()

    def _build_graph(self) -> Any:
        builder = StateGraph(MultiAgentGraphState)
        builder.add_node("explore", self._explore_node)
        builder.add_node("implement", self._implement_node)
        builder.add_node("test", self._test_node)
        builder.add_node("coordinator_finalize", self._finalize_node)
        builder.add_conditional_edges(START, lambda state: state["active_role"], {
            "explore": "explore", "implement": "implement", "test": "test",
            "coordinator_finalize": "coordinator_finalize",
        })
        for role in ("explore", "implement", "test"):
            builder.add_conditional_edges(role, self._next_node, {
                "implement": "implement", "test": "test",
                "coordinator_finalize": "coordinator_finalize", "pause": END,
            })
        builder.add_edge("coordinator_finalize", END)
        return builder.compile()

    def run_events(self, user_input: str) -> Generator[Any, None, None]:
        self._pending_user_input = user_input
        self.tasks = []
        self._active_index = 0
        self._active_runtime = None
        self._retry_count = 0
        self._state = MultiAgentGraphState(
            user_input=user_input,
            plan=(self.parent_runtime._get_planning_context() or "") if hasattr(self.parent_runtime, "_get_planning_context") else "",
            active_role="explore", status="running",
            pending_permission=False, retry_count=0, max_retries=self.max_retries,
            results=[], explore_result={}, implement_results=[], test_results=[],
            last_test_failure="", node_history=[], final_text="", error="",
        )
        yield make_event(GRAPH_EVENT, {"stage": "graph_start", "node": "graph", "retry_count": 0},
                         self.parent_runtime.session_id)
        yield from self._stream_graph()

    def resume_events(self, approved: bool) -> Generator[Any, None, None]:
        if not self.waiting_for_permission or self._state is None:
            yield make_event(ERROR, {"message": "没有等待恢复的多 Agent 工具调用"}, self.parent_runtime.session_id)
            yield make_event(DONE, {}, self.parent_runtime.session_id)
            return
        self._resume_approved = bool(approved)
        self._state = {**self._state, "pending_permission": False}
        yield make_event(GRAPH_EVENT, {"stage": "graph_resume", "node": self._state["active_role"],
                                       "retry_count": self._retry_count}, self.parent_runtime.session_id)
        yield from self._stream_graph()

    def _stream_graph(self) -> Generator[Any, None, None]:
        assert self._state is not None
        try:
            for chunk in self.graph.stream(self._state, stream_mode=["custom", "values"]):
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
        if self._active_runtime is None:
            self.tasks.append(task)
            self._active_index = len(self.tasks) - 1
            task.status = TaskStatus.RUNNING
            self._graph_event("node_start", role, task_id=task.id)
            self._emit(AGENT_TASK_UPDATE, {"task": task.to_dict(), "message": "开始执行"})
            try:
                worker = self._make_worker(task)
                self._active_runtime = worker
                worker_events = worker.run_events(self._task_input(task))
            except Exception as exc:
                worker_events = [make_event(ERROR, {"message": str(exc)}, self.parent_runtime.session_id)]
        else:
            task = self.tasks[self._active_index]
            task.status = TaskStatus.RUNNING
            self._graph_event("node_start", role, task_id=task.id, resumed=True)
            self._emit(AGENT_TASK_UPDATE, {"task": task.to_dict(), "message": "权限已确认，继续执行"})
            worker_events = self._active_runtime.resume_events(bool(self._resume_approved))
            self._resume_approved = None

        consumer = self._consume_worker_events(task, worker_events)
        try:
            while True:
                try:
                    self._emit_event(next(consumer))
                except StopIteration as stop:
                    paused = bool(stop.value)
                    break
        except Exception as exc:
            task.result = self._build_worker_result(task.role, "", [], str(exc))
            task.status = TaskStatus.FAILED
            paused = False
            self._emit(AGENT_TASK_UPDATE, {"task": task.to_dict(), "message": "执行异常"})
            self._emit(AGENT_TASK_RESULT, {"task": task.to_dict()})
        if paused:
            self._graph_event("permission_pending", role, task_id=task.id)
            return {"pending_permission": True, "active_role": role, "status": "waiting_permission"}

        self._active_runtime = None
        self._active_index = len(self.tasks)
        result = task.result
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

    def _explore_node(self, state: MultiAgentGraphState) -> dict[str, Any]:
        return self._run_node(state, self._new_explore_task())

    def _implement_node(self, state: MultiAgentGraphState) -> dict[str, Any]:
        previous = state["results"][-1] if state["results"] else None
        retry = bool(previous and previous["role"] == "test" and previous["result"]["status"] == "failed")
        if retry and self._active_runtime is None:
            self._retry_count = state["retry_count"] + 1
        return self._run_node(state, self._new_implement_task(retry=retry))

    def _test_node(self, state: MultiAgentGraphState) -> dict[str, Any]:
        update = self._run_node(state, self._new_test_task())
        if update.get("pending_permission"):
            return update
        result = self.tasks[-1].result
        if result and result.status == TaskStatus.FAILED and result.next_action == "retry_implement":
            if result.error or self._test_infrastructure_error(result.summary, result.evidence):
                result.next_action = "finish"
            elif state["retry_count"] >= state["max_retries"]:
                result.next_action = "finish"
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
        next_node = "coordinator_finalize"
        if role == "explore" and result["status"] == "completed" and result["next_action"] == "implement":
            next_node = "implement"
        elif role == "implement" and result["status"] == "completed" and result["next_action"] == "test":
            next_node = "test"
        elif role == "test" and result["status"] == "failed" and result["next_action"] == "retry_implement":
            next_node = "implement"
            self._graph_event("retry_start", role, retry_count=state["retry_count"] + 1, reason=result["summary"])
        self._graph_event("route", role, destination=next_node)
        return next_node

    @staticmethod
    def _test_infrastructure_error(summary: str, evidence: list[str]) -> bool:
        text = " ".join([summary, *evidence]).lower()
        return any(marker in text for marker in (
            "timeout", "timed out", "超时", "工具异常", "命令执行异常",
            "command not found", "permission denied", "no such file or directory",
        ))

    def _results_text(self) -> str:
        summary = super()._results_text()
        risks = [risk for task in self.tasks if task.result for risk in task.result.risks]
        return summary + ("\n\n限制与风险: " + " | ".join(risks) if risks else "")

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
