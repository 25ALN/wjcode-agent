"""Evaluation-only model and tool spans; no raw prompts or file contents stored."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
import time
from pathlib import Path
from uuid import uuid4

from llm.deepseek_client import DeepSeekClient
from tools.base_tool import BaseTool
from tools.registry import ToolRegistry


EXIT_CODE = re.compile(r"(?:^|\n)\[退出码: (-?\d+)\]\s*$")
ROLE_MARKERS = {
    "ExploreAgent": "explore", "ImplementAgent": "implement",
    "TestAgent": "test", "CoordinatorAgent": "coordinator",
}


def model_role(messages) -> str:
    for message in messages or []:
        if getattr(message, "role", None) != "system":
            continue
        content = str(getattr(message, "content", ""))
        for marker, role in ROLE_MARKERS.items():
            if marker in content:
                return role
    return "single_or_routing"


def tool_status(output: str) -> str:
    match = EXIT_CODE.search(output)
    if match:
        return "ok" if int(match.group(1)) == 0 else "nonzero"
    if output.lstrip().startswith(("[权限拒绝]", "[拒绝]")):
        return "denied"
    if output.lstrip().startswith(("[错误]", "[工具异常]")):
        return "error"
    return "ok"


class TraceCollector:
    def __init__(self, workspace: Path):
        self.workspace = workspace.resolve()
        self.trace_id = uuid4().hex
        self.started_unix_ns = time.time_ns()
        self.started_monotonic_ns = time.perf_counter_ns()
        self._lock = threading.Lock()
        self._local = threading.local()
        self.spans: list[dict] = []

    def __deepcopy__(self, memo):
        return self

    def begin(self, kind: str, name: str, *, role: str = "unknown", attributes: dict | None = None) -> dict:
        return {"span_id": uuid4().hex, "parent_span_id": self.trace_id,
                "kind": kind, "name": name, "role": role, "thread_id": threading.get_ident(),
                "start_unix_ns": time.time_ns(), "_start": time.perf_counter_ns(),
                "attributes": attributes or {}}

    def finish(self, span: dict, *, status: str, attributes: dict | None = None) -> None:
        span["end_unix_ns"] = time.time_ns()
        span["duration_ms"] = round((time.perf_counter_ns() - span.pop("_start")) / 1_000_000, 3)
        span["status"] = status
        if attributes:
            span["attributes"].update(attributes)
        with self._lock:
            self.spans.append(span)

    def role(self) -> str:
        return getattr(self._local, "role", "unknown")

    def set_role(self, role: str) -> None:
        self._local.role = role

    def set_active_model(self, span: dict | None) -> None:
        self._local.model_span = span

    def attach_usage(self, response: dict, estimated_prompt: int, estimated_completion: int) -> None:
        span = getattr(self._local, "model_span", None)
        if span is None:
            return
        usage = response.get("usage") if isinstance(response, dict) else None
        if isinstance(usage, dict):
            prompt = DeepSeekClient._usage_int(usage, "prompt_tokens", "input_tokens")
            completion = DeepSeekClient._usage_int(usage, "completion_tokens", "output_tokens")
            total = DeepSeekClient._usage_int(usage, "total_tokens") or prompt + completion
            span["attributes"].update({"input_tokens": prompt, "output_tokens": completion,
                                       "total_tokens": total, "usage_source": "api"})
        else:
            span["attributes"].update({"input_tokens": None, "output_tokens": None,
                                       "total_tokens": None, "usage_source": "unavailable",
                                       "estimated_input_tokens": estimated_prompt,
                                       "estimated_output_tokens": estimated_completion})

    def safe_target(self, path: object) -> str | None:
        if not isinstance(path, str):
            return None
        try:
            target = (self.workspace / path).resolve()
            return target.relative_to(self.workspace).as_posix()
        except (OSError, ValueError):
            return "[outside_workspace]"

    def export(self) -> dict:
        with self._lock:
            spans = sorted(self.spans, key=lambda item: (item["start_unix_ns"], item["span_id"]))
        return {"trace_id": self.trace_id, "started_unix_ns": self.started_unix_ns,
                "spans": spans}


class TracedDeepSeekClient(DeepSeekClient):
    def __init__(self, *args, trace: TraceCollector, **kwargs):
        super().__init__(*args, **kwargs)
        self.trace = trace

    def _record_usage(self, response, estimated_prompt_tokens=0, estimated_completion_tokens=0):
        super()._record_usage(response, estimated_prompt_tokens, estimated_completion_tokens)
        self.trace.attach_usage(response, estimated_prompt_tokens, estimated_completion_tokens)


class TracedTool(BaseTool):
    def __init__(self, wrapped: BaseTool, trace: TraceCollector):
        self.wrapped = wrapped
        self.trace = trace
        self.name = wrapped.name
        self.description = wrapped.description
        self.parameters = wrapped.parameters
        self.risk_level = wrapped.risk_level
        self.workspace_root = getattr(wrapped, "workspace_root", None)

    def __deepcopy__(self, memo):
        return type(self)(copy.deepcopy(self.wrapped, memo), self.trace)

    def execute(self, **kwargs):
        safe_args = json.dumps(kwargs, ensure_ascii=False, sort_keys=True, default=str)
        attributes = {"args_sha256": hashlib.sha256(safe_args.encode()).hexdigest(),
                      "target": self.trace.safe_target(kwargs.get("path")),
                      "argument_keys": sorted(kwargs)}
        span = self.trace.begin("tool", self.name, role=self.trace.role(), attributes=attributes)
        try:
            result = self.wrapped.execute(**kwargs)
        except Exception as exc:
            self.trace.finish(span, status="exception", attributes={"error_type": type(exc).__name__})
            raise
        output = str(result)
        self.trace.finish(span, status=tool_status(output), attributes={"result_chars": len(output)})
        return result


def traced_registry(source: ToolRegistry, trace: TraceCollector) -> ToolRegistry:
    registry = ToolRegistry()
    for name in source.list_names():
        registry.register(TracedTool(source.get(name), trace))
    return registry
