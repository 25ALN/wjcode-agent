"""Bounded read-only exploration batches derived from the existing plan."""

from __future__ import annotations

from typing import Any

from .models import AgentRole, AgentTask


MAX_PARALLEL_EXPLORE = 2


def plan_explore_batch(parent_runtime: Any) -> list[AgentTask]:
    """Split only a planned implementation into independent read-only views."""
    route = getattr(parent_runtime, "route", None)
    stages = getattr(route, "stages", None) or []
    if not (getattr(route, "mode", None) == "planning"
            and getattr(route, "task_kind", None) == "implementation"
            and len(stages) >= 2):
        return []
    registry = getattr(parent_runtime, "tool_registry", None)
    if registry is not None:
        names = set(registry.list_names())
        if not {"ls", "grep", "read_file"} & names:
            return []
    return [
        AgentTask(
            role=AgentRole.EXPLORE,
            instruction="只读定位需求相关的实现、调用链和可能需要修改的文件；给出可复核路径与证据。",
            acceptance_criteria=["提供相关实现的路径和证据", "指出修改范围及不确定项"],
        ),
        AgentTask(
            role=AgentRole.EXPLORE,
            instruction="只读检查需求相关的现有测试、配置和依赖；指出验证入口与缺口，不要修改或运行命令。",
            acceptance_criteria=["提供测试/配置/依赖的路径和证据", "提出可执行的验证建议"],
        ),
    ][:MAX_PARALLEL_EXPLORE]
