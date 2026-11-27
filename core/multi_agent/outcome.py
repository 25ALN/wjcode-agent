"""Classify actual tool execution outcomes before trusting worker summaries."""

from __future__ import annotations

import re

from .models import AgentRole, FailureKind


_EXIT_CODE = re.compile(r"\[退出码:\s*(-?\d+)\]")


def classify_tool_result(role: AgentRole, name: str, content: str) -> FailureKind:
    value = str(content or "")
    stripped = value.lstrip()
    if stripped.startswith(("[权限拒绝]", "[拒绝]")):
        return FailureKind.PERMISSION_DENIED
    if stripped.startswith("[错误]"):
        if "超时" in stripped[:100] or "timed out" in stripped[:100].lower():
            return FailureKind.TIMEOUT
        return FailureKind.TOOL_ERROR
    if name != "execute_code":
        return FailureKind.NONE
    match = _EXIT_CODE.search(value)
    if match and int(match.group(1)) != 0:
        if int(match.group(1)) == 127 or "command not found" in value.lower():
            return FailureKind.TOOL_ERROR
        if role == AgentRole.TEST and ("AssertionError" in value or "assert " in value):
            return FailureKind.ASSERTION_FAILURE
        return FailureKind.NONZERO_EXIT
    return FailureKind.NONE


def classify_worker_error(message: str) -> FailureKind:
    lower = str(message or "").lower()
    if "timeout" in lower or "timed out" in lower or "超时" in lower:
        return FailureKind.TIMEOUT
    if "permission" in lower or "权限" in lower:
        return FailureKind.PERMISSION_DENIED
    if "cancel" in lower or "取消" in lower:
        return FailureKind.CANCELLED
    return FailureKind.WORKER_ERROR
