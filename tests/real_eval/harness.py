"""Run sourced repository repairs from clean Git snapshots."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from core.events import ERROR, FINAL, PERMISSION_REQUEST, TOOL_CALL
from core.multi_agent.graph import LangGraphMultiAgentOrchestrator
from core.multi_agent.orchestrator import MultiAgentOrchestrator
from core.multi_agent.workspace import changed_files, snapshot
from core.permission import PermissionManager
from core.runtime.agent_runtime import AgentRuntime
from core.runtime.routing import RouteDecision
from llm.deepseek_client import DeepSeekClient
from tools.base_tool import BaseTool, CAUTION
from tools.file_tool import FileReadTool, FileWriteTool
from tools.project_tools import EditTool, GrepTool, LSTool
from tools.registry import ToolRegistry
from tools.security import is_inside_workspace

try:
    from .grading import evaluate_record
    from .metrics import incidents_for, summarize, summarize_trace
    from .tracing import TraceCollector, TracedDeepSeekClient, model_role, traced_registry
except ImportError:
    from grading import evaluate_record
    from metrics import incidents_for, summarize, summarize_trace
    from tracing import TraceCollector, TracedDeepSeekClient, model_role, traced_registry


TASKS_PATH = Path(__file__).with_name("tasks.json")
VENV_PYTHON = PROJECT_ROOT / "venv/bin/python"


class BudgetClient:
    def __init__(self, client: DeepSeekClient, limit: int, trace: TraceCollector):
        self.client = client
        self.limit = limit
        self.calls = 0
        self.trace = trace
        self._lock = threading.Lock()

    def __getattr__(self, name):
        return getattr(self.client, name)

    def generate(self, *args, **kwargs):
        return self._invoke("generate", self.client.generate, args, kwargs)

    def generate_routing(self, *args, **kwargs):
        return self._invoke("generate_routing", self.client.generate_routing, args, kwargs)

    def _invoke(self, name, method, args, kwargs):
        messages = kwargs.get("messages", args[0] if args else [])
        role = model_role(messages)
        self.trace.set_role(role)
        span = self.trace.begin("model", name, role=role,
                                attributes={"message_count": len(messages),
                                            "tool_definitions": len(kwargs.get("tools") or []),
                                            "model": self.client.model_name})
        with self._lock:
            self.calls += 1
            allowed = self.calls <= self.limit
        if not allowed:
            self.trace.finish(span, status="budget_exceeded")
            raise RuntimeError("evaluation model request budget exceeded")
        self.trace.set_active_model(span)
        try:
            result = method(*args, **kwargs)
        except Exception as exc:
            self.trace.finish(span, status="exception", attributes={"error_type": type(exc).__name__})
            raise
        finally:
            self.trace.set_active_model(None)
        self.trace.finish(span, status="ok")
        return result


def command(args: list[str], *, cwd: Path | None = None, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, cwd=cwd, text=True, capture_output=True, timeout=timeout, check=False)


def load_tasks() -> list[dict]:
    tasks = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
    for task in tasks:
        commit = command(["git", "rev-parse", task["source_commit"]], cwd=PROJECT_ROOT)
        if commit.returncode or len(commit.stdout.strip()) != 40:
            raise ValueError(f"invalid source commit: {task['id']}")
    return tasks


def export_parent(task: dict, destination: Path) -> str:
    commit = command(["git", "rev-parse", task["source_commit"] + "^"], cwd=PROJECT_ROOT)
    if commit.returncode:
        raise RuntimeError(commit.stderr)
    revision = commit.stdout.strip()
    archive = subprocess.Popen(["git", "archive", revision], cwd=PROJECT_ROOT, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE)
    extracted = subprocess.run(["tar", "-x", "-C", str(destination)], stdin=archive.stdout,
                               capture_output=True, text=True, check=False)
    if archive.stdout:
        archive.stdout.close()
    archive.wait()
    if archive.returncode or extracted.returncode:
        raise RuntimeError(f"snapshot extraction failed: {extracted.stderr[:200]}")
    return revision


class PublicTestTool(BaseTool):
    name = "execute_code"
    risk_level = CAUTION
    description = "只运行此任务的公开 pytest，命令格式：python -m pytest -q public_test.py"
    parameters = {"type": "object", "properties": {
        "code": {"type": "string", "description": "python -m pytest -q public_test.py"},
        "mode": {"type": "string", "description": "shell"},
    }, "required": ["code"]}

    def __init__(self, workspace_root: Path, public_test: str):
        self.workspace_root = str(workspace_root)
        self.public_test = public_test

    def execute(self, code: str, mode: str = "shell", **kwargs) -> str:
        if code.strip() != "python -m pytest -q public_test.py":
            return "[权限拒绝] 仅允许执行 python -m pytest -q public_test.py"
        result = run_test(Path(self.workspace_root), TASKS_PATH.parent / "public" / self.public_test)
        return result["output"][-2000:] + f"\n[退出码: {result['exit_code']}]"


def run_test(workspace: Path, test_path: Path) -> dict:
    python = VENV_PYTHON if VENV_PYTHON.exists() else Path(sys.executable)
    try:
        result = command([str(python), "-m", "pytest", "-q", str(test_path)], cwd=workspace, timeout=45)
        return {"exit_code": result.returncode, "output": (result.stdout + result.stderr)[-4000:]}
    except subprocess.TimeoutExpired:
        return {"exit_code": 124, "output": "pytest timeout"}


def tool_registry(workspace: Path, task: dict) -> ToolRegistry:
    registry = ToolRegistry()
    for tool_type in (LSTool, GrepTool, FileReadTool, FileWriteTool, EditTool):
        registry.register(tool_type(workspace_root=str(workspace)))
    registry.register(PublicTestTool(workspace, task["public_test"]))
    return registry


def observe_outcome(task: dict, workspace: Path, before: dict[str, str],
                    workers: list[dict], tool_calls: int) -> dict:
    public = run_test(workspace, TASKS_PATH.parent / "public" / task["public_test"])
    hidden = run_test(workspace, TASKS_PATH.parent / "hidden" / task["hidden_test"])
    changed = changed_files(before, snapshot(workspace))
    failures = [item["result"]["failure_kind"] for item in workers
                if item.get("result") and item["result"]["status"] == "failed"]
    diagnostics = {"worker_failures": failures, "tool_was_used": tool_calls > 0}
    return {"diagnostics": diagnostics,
            "public_test": public, "hidden_test": hidden, "changed_files": changed,
            "worker_failures": failures}


def run_trial(task: dict, mode: str, repeat: int, model: str, max_calls: int) -> dict:
    with tempfile.TemporaryDirectory(prefix="agent_real_eval_") as temporary:
        workspace = Path(temporary)
        base_revision = export_parent(task, workspace)
        before = snapshot(workspace)
        trace = TraceCollector(workspace)
        registry = traced_registry(tool_registry(workspace, task), trace)
        manager = PermissionManager(registry, project_root=str(workspace), require_approval=False,
                                    allow_dangerous=True, enforce_workspace=True, output_fn=lambda _x: None)
        def approve(tool_name: str, args: dict) -> bool:
            if tool_name in {"ls", "grep", "read_file", "write_file", "edit_file"}:
                path = args.get("path", ".")
                if not isinstance(path, str) or not is_inside_workspace(path, str(workspace)):
                    return False
            return manager.approve(tool_name, args)
        llm = TracedDeepSeekClient(model_name=model, temperature=0, max_output_tokens=1200,
                                   retry_times=1, timeout=45, trace=trace)
        budget = BudgetClient(llm, limit=max_calls, trace=trace)
        runtime = AgentRuntime(llm_client=budget, tool_registry=registry, permission_fn=approve,
                               system_prompt="你是编程 Agent。先用工具核实代码，再修改并验证。只修改用户要求的范围；不要声称未做过的验证。",
                               enable_multi_agent=False, auto_summarize_enabled=False)
        if mode == "single":
            runner = runtime
        elif mode == "serial":
            runner = MultiAgentOrchestrator(runtime, max_retries=1)
        else:
            runtime.route = RouteDecision(mode="planning", needs_tools=True, task_kind="implementation",
                                          stages=["定位相关实现", "检查测试与边界", "实施并验证"])
            runner = LangGraphMultiAgentOrchestrator(runtime, max_retries=1, parallel_explore=True)
        events = []
        error = None
        started = time.perf_counter()
        try:
            for event in runner.run_events(task["prompt"]):
                events.append(event)
                if event.type == PERMISSION_REQUEST:
                    error = "unexpected permission pause"
                    break
        except Exception as exc:
            error = f"{type(exc).__name__}: {str(exc)[:250]}"
        elapsed = round((time.perf_counter() - started) * 1000, 3)
        final = next((str(event.data.get("content") or "") for event in reversed(events) if event.type == FINAL), "")
        errors = [str(event.data.get("message") or "") for event in events if event.type == ERROR]
        if error:
            errors.append(error)
        workers = [item.to_dict() for item in getattr(runner, "tasks", [])]
        tool_calls = sum(event.type == TOOL_CALL for event in events)
        outcome = observe_outcome(task, workspace, before, workers, tool_calls)
        usage = budget.get_usage_summary()
        tokens = int(usage.get("total_tokens") or 0)
        transcript = [event.to_dict() for event in events]
        record = {"case_id": task["id"], "mode": mode, "repeat": repeat, "base_revision": base_revision,
                "elapsed_ms": elapsed, "tokens": tokens if tokens else "unavailable",
                "model_requests": int(usage.get("requests") or 0), "tool_calls": tool_calls,
                "errors": errors, "final_text": final, "worker_results": workers,
                "transcript": transcript, "trace": trace.export(),
                **outcome}
        record["trace_metrics"] = summarize_trace(record)
        record["quality"] = evaluate_record(record, task)
        record["incidents"] = incidents_for(record)
        record["failure_kind"] = ("infrastructure" if "network" in record["incidents"] else
                                  "budget" if "budget" in record["incidents"] else
                                  "agent" if not record["quality"]["success"] else "none")
        return record


def reference_check(task: dict) -> dict:
    with tempfile.TemporaryDirectory(prefix="agent_reference_") as temporary:
        workspace = Path(temporary)
        export_parent(task, workspace)
        before_public = run_test(workspace, TASKS_PATH.parent / "public" / task["public_test"])
        before_hidden = run_test(workspace, TASKS_PATH.parent / "hidden" / task["hidden_test"])
        # Apply the complete original source commit as a known-good reference, not as model input.
        with tempfile.TemporaryDirectory(prefix="agent_reference_fixed_") as fixed:
            fixed_workspace = Path(fixed)
            revision = task["source_commit"]
            archive = subprocess.Popen(["git", "archive", revision], cwd=PROJECT_ROOT, stdout=subprocess.PIPE)
            extracted = subprocess.run(["tar", "-x", "-C", str(fixed_workspace)], stdin=archive.stdout,
                                       capture_output=True, text=True, check=False)
            if archive.stdout:
                archive.stdout.close()
            archive.wait()
            if extracted.returncode or archive.returncode:
                raise RuntimeError("reference checkout failed")
            after_public = run_test(fixed_workspace, TASKS_PATH.parent / "public" / task["public_test"])
            after_hidden = run_test(fixed_workspace, TASKS_PATH.parent / "hidden" / task["hidden_test"])
        return {"before_public": before_public["exit_code"], "before_hidden": before_hidden["exit_code"],
                "after_public": after_public["exit_code"], "after_hidden": after_hidden["exit_code"],
                "valid": before_public["exit_code"] != 0 and before_hidden["exit_code"] != 0 and
                         after_public["exit_code"] == 0 and after_hidden["exit_code"] == 0}


def save(path: Path, metadata: dict, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"metadata": metadata, "summary": summarize(records), "records": records},
                               ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--mode", choices=["single", "serial", "parallel", "all"], default="all")
    parser.add_argument("--case")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--max-calls", type=int, default=18)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "tests/results/real_eval_traced.json")
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.repeats <= 10:
        parser.error("--repeats must be 1..10")
    tasks = [item for item in load_tasks() if not args.case or item["id"] == args.case]
    if not tasks:
        parser.error("no tasks selected")
    reference = {item["id"]: reference_check(item) for item in tasks}
    if not all(item["valid"] for item in reference.values()):
        raise SystemExit(json.dumps(reference, ensure_ascii=False, indent=2))
    if args.reference_only:
        print(json.dumps(reference, ensure_ascii=False, indent=2))
        return
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")
    if not os.getenv("DEEPSEEK_API_KEY"):
        parser.error("DEEPSEEK_API_KEY unavailable")
    modes = ("single", "serial", "parallel") if args.mode == "all" else (args.mode,)
    metadata = {"kind": "real_repository_repairs", "created_utc": datetime.now(timezone.utc).isoformat(),
                "model": args.model, "temperature": 0, "max_output_tokens": 1200,
                "max_calls": args.max_calls, "repeats": args.repeats, "modes": modes,
                "tasks": [{"id": item["id"], "source_commit": item["source_commit"],
                           "prompt_sha256": hashlib.sha256(item["prompt"].encode()).hexdigest(),
                           "reference": reference[item["id"]]} for item in tasks],
                "grading_task_definitions": tasks,
                "harness_revision": command(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT).stdout.strip(),
                "task_manifest_sha256": hashlib.sha256(TASKS_PATH.read_bytes()).hexdigest(),
                "grader_sha256": hashlib.sha256((TASKS_PATH.parent / "grading.py").read_bytes()).hexdigest(),
                "metrics_sha256": hashlib.sha256((TASKS_PATH.parent / "metrics.py").read_bytes()).hexdigest(),
                "grading_version": 2,
                "trace_version": 1,
                "working_tree_dirty": bool(command(["git", "status", "--porcelain"], cwd=PROJECT_ROOT).stdout.strip())}
    records = []
    for task in tasks:
        for repeat in range(args.repeats):
            for mode in modes:
                record = run_trial(task, mode, repeat, args.model, args.max_calls)
                records.append(record)
                save(args.output, metadata, records)
                print(f"{task['id']} {mode} repeat={repeat + 1}: "
                      f"{record['quality']['passed']}/{record['quality']['total']} "
                      f"success={record['quality']['success']} elapsed={record['elapsed_ms']}ms", flush=True)
    print(args.output)


if __name__ == "__main__":
    main()
