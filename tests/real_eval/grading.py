"""Outcome grading from external tests and recorded tool/worker events.

Keep the grader outside the agent workspace. It must not depend on the wording of
an agent's answer or on a particular reference patch.
"""

from __future__ import annotations

import re
from typing import Any


PUBLIC_COMMAND = "python -m pytest -q public_test.py"
EXIT_CODE = re.compile(r"(?:^|\n)\[退出码: (-?\d+)\]\s*$")
WRITE_TOOLS = {"edit_file", "write_file"}


def public_test_on_final_state(events: list[dict[str, Any]]) -> bool:
    """Require a real successful test tool response after the last write attempt."""
    calls: dict[str, str] = {}
    last_write_index = -1
    last_success_index = -1
    for index, event in enumerate(events):
        data = event.get("data") or {}
        if event.get("type") == "tool_call":
            if data.get("name") in WRITE_TOOLS:
                last_write_index = index
            if data.get("name") == "execute_code" and isinstance(data.get("id"), str):
                code = (data.get("args") or {}).get("code")
                calls[data["id"]] = code.strip() if isinstance(code, str) else ""
        elif event.get("type") == "tool_result" and data.get("name") == "execute_code":
            if calls.get(data.get("id")) != PUBLIC_COMMAND:
                continue
            output = str(data.get("content") or data.get("result") or "")
            match = EXIT_CODE.search(output)
            if match and int(match.group(1)) == 0:
                last_success_index = index
    return last_success_index > last_write_index


def evaluate_record(row: dict[str, Any], task: dict[str, Any]) -> dict[str, Any]:
    """Recompute checks from recorded evidence, including old saved trials."""
    changed = row.get("changed_files") or []
    allowed = set(task["allowed_paths"])
    workers = row.get("worker_results") or []
    failed_workers = [index for index, item in enumerate(workers)
                      if item.get("status") == "failed" or (item.get("result") or {}).get("status") == "failed"]
    completed_tests = [index for index, item in enumerate(workers)
                       if item.get("role") == "test" and item.get("status") == "completed"
                       and (item.get("result") or {}).get("status") == "completed"]
    worker_failures_resolved = not failed_workers or bool(completed_tests and max(completed_tests) > max(failed_workers))
    checks = {
        "public_test_passed": row["public_test"]["exit_code"] == 0,
        "hidden_test_passed": row["hidden_test"]["exit_code"] == 0,
        "allowed_file_scope": bool(changed) and all(path in allowed for path in changed),
        "final_answer_present": bool(str(row.get("final_text") or "").strip()),
        "runtime_finished_without_error": not row.get("errors"),
        "worker_failures_resolved": worker_failures_resolved,
        "agent_test_passed_on_final_state": public_test_on_final_state(row.get("transcript") or []),
    }
    patch_success = all(checks[key] for key in (
        "public_test_passed", "hidden_test_passed", "allowed_file_scope"))
    delivery_success = all(checks.values())
    return {"checks": checks, "passed": sum(checks.values()), "total": len(checks),
            "patch_success": patch_success, "delivery_success": delivery_success,
            "success": delivery_success}
