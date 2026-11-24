"""Serializable state for one serial multi-agent graph run."""

from __future__ import annotations

from typing import Any, TypedDict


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
