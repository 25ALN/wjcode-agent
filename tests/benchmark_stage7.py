"""Run the same read-only tasks through single, serial, and parallel modes.

Run: venv/bin/python tests/benchmark_stage7.py --repeats 2
This makes real DeepSeek API calls and writes raw results under tests/results/.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stage7_metrics import CASES, grade, grade_implementation, save_report, write_fixture
from stage7_tools import FixtureTestTool
from core.events import ERROR, FINAL, PERMISSION_REQUEST, TOOL_CALL
from core.multi_agent.graph import LangGraphMultiAgentOrchestrator
from core.multi_agent.orchestrator import MultiAgentOrchestrator
from core.multi_agent.workspace import changed_files, snapshot
from core.permission import PermissionManager
from core.runtime.agent_runtime import AgentRuntime
from core.runtime.routing import RouteDecision
from llm.deepseek_client import DeepSeekClient
from tools.file_tool import FileReadTool, FileWriteTool
from tools.project_tools import EditTool, GrepTool, LSTool
from tools.registry import ToolRegistry


class BudgetClient:
    def __init__(self, client: DeepSeekClient, limit: int = 20):
        self.client = client
        self.limit = limit
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self.client, name)

    def generate(self, *args, **kwargs):
        self.calls += 1
        if self.calls > self.limit:
            raise RuntimeError("benchmark model request budget exceeded")
        return self.client.generate(*args, **kwargs)

    def generate_routing(self, *args, **kwargs):
        self.calls += 1
        if self.calls > self.limit:
            raise RuntimeError("benchmark model request budget exceeded")
        return self.client.generate_routing(*args, **kwargs)


def run_one(case, mode: str, repeat: int, model: str) -> dict:
    with tempfile.TemporaryDirectory(prefix="agent_stage7_") as directory:
        root = Path(directory)
        write_fixture(root)
        before = snapshot(root)
        registry = ToolRegistry()
        for tool in (LSTool, GrepTool, FileReadTool):
            registry.register(tool(workspace_root=str(root)))
        permission_fn = None
        if case.kind == "implementation":
            for tool in (FileWriteTool, EditTool, FixtureTestTool):
                registry.register(tool(workspace_root=str(root)))
            permission_fn = PermissionManager(registry, project_root=str(root),
                                              require_approval=False, allow_dangerous=True,
                                              enforce_workspace=True, output_fn=lambda _text: None).approve
        llm = BudgetClient(DeepSeekClient(model_name=model, temperature=0, max_output_tokens=900,
                                          retry_times=1, timeout=35))
        prompt = ("你正在一个小型 Python 项目中修复测试。使用工具核实代码，修改范围限于用户指定的文件。"
                  if case.kind == "implementation" else
                  "你正在一个小型 Python 项目里做只读代码分析。使用工具核实路径和代码，再简洁回答；不要修改文件。")
        runtime = AgentRuntime(llm_client=llm, tool_registry=registry, permission_fn=permission_fn,
                               system_prompt=prompt,
                               enable_multi_agent=False, auto_summarize_enabled=False)
        if mode == "parallel":
            runtime.route = RouteDecision(mode="planning", needs_tools=True, task_kind="implementation",
                                          stages=["定位实现", "检查测试与配置"])
            runner = LangGraphMultiAgentOrchestrator(runtime, parallel_explore=True)
        elif mode == "serial":
            runner = MultiAgentOrchestrator(runtime)
        else:
            runner = runtime
        events = []
        started = time.perf_counter()
        error = None
        try:
            for event in runner.run_events(case.prompt):
                events.append(event)
                if event.type == PERMISSION_REQUEST:
                    error = "unexpected permission request in read-only benchmark"
                    break
        except Exception as exc:
            error = f"{type(exc).__name__}: {str(exc)[:200]}"
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        final = next((str(event.data.get("content") or "") for event in reversed(events) if event.type == FINAL), "")
        errors = [str(event.data.get("message") or "") for event in events if event.type == ERROR]
        if error:
            errors.append(error)
        changed = changed_files(before, snapshot(root))
        external_test = None
        if case.kind == "implementation":
            external_test = FixtureTestTool(str(root)).execute("python -m pytest -q tests/test_feature.py")
        usage = llm.get_usage_summary()
        tasks = getattr(runner, "tasks", [])
        failures = sorted({task.result.failure_kind.value for task in tasks if task.result and task.result.status.value == "failed"})
        tokens = int(usage.get("total_tokens") or 0) or None
        tool_calls = sum(event.type == TOOL_CALL for event in events)
        quality = (grade_implementation(case, final, root=root, errors=errors, changed_files=changed,
                                        worker_failures=failures, tool_calls=tool_calls,
                                        external_test_passed="[退出码: 0]" in external_test)
                   if case.kind == "implementation" else
                   grade(case, final, errors=errors, changed_files=changed,
                         worker_failures=failures, tool_calls=tool_calls))
        return {
            "case_id": case.id, "mode": mode, "repeat": repeat,
            "elapsed_ms": elapsed_ms, "model_requests": int(usage.get("requests") or 0),
            "tokens": tokens if tokens is not None else "unavailable",
            "estimated_tokens": int(usage.get("estimated_total_tokens") or 0),
            "tool_calls": tool_calls,
            "changed_files": changed,
            "retry_count": max(0, sum(task.role.value == "implement" for task in tasks) - 1),
            "permission_wait_ms": 0,
            "failure_types": failures,
            "worker_results": [task.to_dict() for task in tasks],
            "errors": errors,
            "external_test": external_test[-600:] if external_test is not None else "not_applicable",
            "quality": quality,
            "final_text": final,
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--output", type=Path, default=Path("tests/results/stage7_full.json"))
    parser.add_argument("--case", choices=[case.id for case in CASES])
    args = parser.parse_args()
    if not 1 <= args.repeats <= 10:
        parser.error("--repeats must be 1..10")
    if not os.getenv("DEEPSEEK_API_KEY"):
        from dotenv import load_dotenv
        load_dotenv()
    if not os.getenv("DEEPSEEK_API_KEY"):
        parser.error("DEEPSEEK_API_KEY unavailable")
    cases = [case for case in CASES if not args.case or case.id == args.case]
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=False).stdout.strip())
    metadata = {"kind": "real_llm", "model": args.model, "temperature": 0,
                "max_output_tokens": 900, "repeats": args.repeats, "cases": [case.id for case in cases],
                "max_model_requests_per_run": 20,
                "modes": ["single", "serial", "parallel"], "revision": revision,
                "working_tree_dirty": dirty, "created_utc": datetime.now(timezone.utc).isoformat(),
                "fixture": "fixed files from tests/stage7_metrics.py",
                "permissions": "read-only for analysis; fixed test command and workspace-bound writes for repair"}
    records = []
    for case in cases:
        for repeat in range(args.repeats):
            for mode in ("single", "serial", "parallel"):
                record = run_one(case, mode, repeat, args.model)
                records.append(record)
                save_report(args.output, metadata, records)
                print(f"{case.id} repeat={repeat + 1} {mode}: quality={record['quality']['passed']}/{record['quality']['total']} "
                      f"time={record['elapsed_ms']}ms requests={record['model_requests']}", flush=True)
    print(f"raw report: {args.output}")


if __name__ == "__main__":
    main()
