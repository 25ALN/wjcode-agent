"""Serializable state for one serial multi-agent graph run."""

from __future__ import annotations

from typing import Any, TypedDict, Annotated


def merge_explore_results(left: list[dict[str, Any]], right: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge fan-out updates deterministically and reject conflicting task IDs."""
    merged = {item["id"]: item for item in left}
    for item in right:
        task_id = item["id"]
        if task_id in merged and merged[task_id] != item:
            raise ValueError(f"并行 Explore 结果 ID 冲突: {task_id}")
        merged[task_id] = item
    return sorted(merged.values(), key=lambda item: (item["order"], item["id"]))


class MultiAgentGraphState(TypedDict):
    user_input: str
    plan: str
    active_role: str
    status: str
    pending_permission: bool
    retry_count: int
    max_retries: int
    results: list[dict[str, Any]]
    explore_result: dict[str, Any]
    implement_results: list[dict[str, Any]]
    test_results: list[dict[str, Any]]
    last_test_failure: str
    node_history: list[str]
    final_text: str
    error: str
    parallel_tasks: list[dict[str, Any]]
    parallel_task: dict[str, Any]
    parallel_results: Annotated[list[dict[str, Any]], merge_explore_results]
    pending_request_id: str
