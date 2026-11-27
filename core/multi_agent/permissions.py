"""Pure helpers for a batch of read-only workers awaiting approval."""

from __future__ import annotations

from typing import Any


def pending_items(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [item for item in results if item["task"]["status"] == "waiting_permission"]


def current_request(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    pending = pending_items(results)
    if not pending:
        return None
    return pending[0].get("permission")


def replace_result(results: list[dict[str, Any]], updated: dict[str, Any]) -> list[dict[str, Any]]:
    """Replace exactly one branch after approval without running other branches."""
    found = [item for item in results if item["id"] == updated["id"]]
    if len(found) != 1 or found[0]["task"]["status"] != "waiting_permission":
        raise ValueError("没有对应的待审批并行子任务")
    return [updated if item["id"] == updated["id"] else item for item in results]
