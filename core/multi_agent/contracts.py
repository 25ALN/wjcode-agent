"""Validated, serializable contracts for coordinator plans and worker results."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .models import AgentRole, AgentTaskResult, FailureKind, TaskStatus
from .outcome import classify_worker_error


class ContractError(ValueError):
    """An LLM result does not match the agreed task/result protocol."""


@dataclass(frozen=True)
class TaskSpec:
    id: str
    role: AgentRole
    instruction: str
    dependencies: tuple[str, ...]
    scope: tuple[str, ...]
    acceptance_criteria: tuple[str, ...]
    access: str = "read"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskSpec":
        if not isinstance(data, dict):
            raise ContractError("子任务必须是对象")
        try:
            task_id = _nonempty(data["id"], "id")
            role = AgentRole(data["role"])
            instruction = _nonempty(data["instruction"], "instruction")
            dependencies = _strings(data.get("dependencies", []), "dependencies")
            scope = _strings(data.get("scope", []), "scope")
            criteria = _strings(data["acceptance_criteria"], "acceptance_criteria")
        except (KeyError, ValueError, TypeError) as exc:
            raise ContractError(f"子任务字段无效: {exc}") from exc
        access = data.get("access", "read")
        if role == AgentRole.COORDINATOR:
            raise ContractError("Coordinator 不能作为派发的 Worker 子任务")
        if access not in {"read", "write", "execute"}:
            raise ContractError("access 必须为 read/write/execute")
        if role == AgentRole.EXPLORE and access != "read":
            raise ContractError("Explore 子任务只能只读")
        if role == AgentRole.IMPLEMENT and access != "write":
            raise ContractError("Implement 子任务必须标记 write")
        if task_id in dependencies:
            raise ContractError("任务不能依赖自身")
        if not criteria:
            raise ContractError("任务必须有验收标准")
        return cls(task_id, role, instruction, dependencies, scope, criteria, access)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "role": self.role.value, "instruction": self.instruction,
                "dependencies": list(self.dependencies), "scope": list(self.scope),
                "acceptance_criteria": list(self.acceptance_criteria), "access": self.access}


@dataclass(frozen=True)
class CoordinatorPlan:
    tasks: tuple[TaskSpec, ...]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CoordinatorPlan":
        if not isinstance(data, dict) or not isinstance(data.get("tasks"), list):
            raise ContractError("计划必须包含 tasks 数组")
        tasks = tuple(TaskSpec.from_dict(item) for item in data["tasks"])
        ids = [task.id for task in tasks]
        if len(ids) != len(set(ids)):
            raise ContractError("任务 ID 重复")
        known = set(ids)
        if any(dep not in known for task in tasks for dep in task.dependencies):
            raise ContractError("任务依赖不存在")
        remaining = set(ids)
        while remaining:
            ready = {task.id for task in tasks if task.id in remaining and not set(task.dependencies) & remaining}
            if not ready:
                raise ContractError("任务依赖存在环")
            remaining -= ready
        return cls(tasks)

    def to_dict(self) -> dict[str, Any]:
        return {"tasks": [task.to_dict() for task in self.tasks]}


def parse_worker_result(text: str, role: AgentRole) -> AgentTaskResult:
    """Prefer JSON; accept only explicitly labeled legacy output during migration."""
    raw = str(text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
    if raw.startswith("{"):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ContractError(f"Worker JSON 无效: {exc.msg}") from exc
        return _parse_structured(data, role)
    return _parse_legacy(raw, role)


def _parse_structured(data: Any, role: AgentRole) -> AgentTaskResult:
    if not isinstance(data, dict):
        raise ContractError("Worker 结果必须为 JSON 对象")
    try:
        status = TaskStatus(data["status"])
        summary = _nonempty(data["summary"], "summary")
        evidence = _strings(data.get("evidence", []), "evidence")
        action = _nonempty(data["next_action"], "next_action")
    except (KeyError, ValueError, TypeError) as exc:
        raise ContractError(f"Worker 结果字段无效: {exc}") from exc
    if status not in {TaskStatus.COMPLETED, TaskStatus.FAILED}:
        raise ContractError("Worker 终态只能为 completed/failed")
    if action not in {"implement", "test", "retry_implement", "finish"}:
        raise ContractError("next_action 无效")
    kind_text = data.get("failure_kind", "none")
    try:
        kind = FailureKind(kind_text)
    except ValueError as exc:
        raise ContractError("failure_kind 无效") from exc
    if status == TaskStatus.COMPLETED and kind != FailureKind.NONE:
        raise ContractError("成功结果不能带失败类别")
    if status == TaskStatus.FAILED and kind == FailureKind.NONE:
        raise ContractError("失败结果必须指定 failure_kind")
    _validate_action(role, status, action)
    risks = _strings(data.get("risks", []), "risks")
    # Claims about edits and tests need tool-backed verification in a later layer.
    for field in ("changes", "verification"):
        if data.get(field):
            _strings(data[field], field)
            risks += (f"Worker 声明了 {field}，尚未由工具记录独立验证。",)
    return AgentTaskResult(status=status, summary=summary, evidence=list(evidence),
                           next_action=action, risks=list(risks), failure_kind=kind,
                           result_source="structured")


def _parse_legacy(text: str, role: AgentRole) -> AgentTaskResult:
    fields = {}
    for key, value in re.findall(r"(?im)^\s*(状态|摘要|证据|下一步)\s*[:：]\s*(.*?)\s*$", text):
        fields[key] = value.strip()
    if fields.get("状态") not in {"completed", "failed"} or not fields.get("下一步"):
        raise ContractError("旧格式必须明确包含状态和下一步；不能从普通文本猜测成功")
    status = TaskStatus(fields["状态"])
    action = fields["下一步"]
    _validate_action(role, status, action)
    summary = fields.get("摘要") or text[:1000]
    kind = FailureKind.NONE
    if status == TaskStatus.FAILED:
        kind = classify_worker_error(summary)
        if role == AgentRole.TEST and kind == FailureKind.WORKER_ERROR:
            if any(marker in summary.lower() for marker in ("command not found", "工具异常", "命令执行异常", "no such file or directory")):
                kind = FailureKind.TOOL_ERROR
            else:
                kind = FailureKind.ASSERTION_FAILURE
    return AgentTaskResult(status=status, summary=summary,
                           evidence=[item.strip() for item in re.split(r"[;；|]", fields.get("证据", "")) if item.strip()],
                           next_action=action, failure_kind=kind, result_source="legacy")


def _validate_action(role: AgentRole, status: TaskStatus, action: str) -> None:
    allowed = {
        AgentRole.EXPLORE: {"implement", "finish"},
        AgentRole.IMPLEMENT: {"test", "finish"},
        AgentRole.TEST: {"retry_implement", "finish"},
    }.get(role, {"finish"})
    if action not in allowed:
        raise ContractError(f"{role.value} 不允许 next_action={action}")
    if status == TaskStatus.FAILED and action not in {"finish", "retry_implement"}:
        raise ContractError("失败任务不能进入后续执行阶段")


def _nonempty(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{name} 必须是非空字符串")
    return value.strip()


def _strings(value: Any, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
        raise ContractError(f"{name} 必须是字符串数组")
    return tuple(item.strip() for item in value)
