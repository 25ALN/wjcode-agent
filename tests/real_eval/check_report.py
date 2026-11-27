"""Validate that a saved comparison contains all paired trials and intact grades."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from grading import evaluate_record
from metrics import summarize, summarize_trace


def validate(report: dict) -> list[str]:
    metadata = report.get("metadata", {})
    rows = report.get("records", [])
    tasks = metadata.get("tasks", [])
    modes = metadata.get("modes", [])
    repeats = metadata.get("repeats", 0)
    problems = []
    if not tasks or not modes or not isinstance(repeats, int) or repeats < 1:
        return ["missing task, mode, or repeat metadata"]
    if not all(task.get("reference", {}).get("valid") for task in tasks):
        problems.append("one or more reference checks failed")
    current_grader = hashlib.sha256(Path(__file__).with_name("grading.py").read_bytes()).hexdigest()
    if metadata.get("grading_version") != 2 or metadata.get("grader_sha256") != current_grader:
        problems.append("grader version or checksum differs from this report")
    current_metrics = hashlib.sha256(Path(__file__).with_name("metrics.py").read_bytes()).hexdigest()
    if metadata.get("metrics_sha256") != current_metrics:
        problems.append("metrics checksum differs from this report")
    expected = {(task["id"], mode, repeat) for task in tasks
                for mode in modes for repeat in range(repeats)}
    actual = [(row.get("case_id"), row.get("mode"), row.get("repeat")) for row in rows]
    if len(actual) != len(set(actual)):
        problems.append("duplicate trial")
    if set(actual) != expected:
        problems.append(f"trial matrix differs: expected {len(expected)}, found {len(set(actual))}")
    task_definitions = {task["id"]: task for task in metadata.get("grading_task_definitions", [])}
    if not task_definitions:
        task_definitions = {task["id"]: task for task in json.loads(Path(__file__).with_name("tasks.json").read_text(encoding="utf-8"))}
    for item in tasks:
        definition = task_definitions.get(item["id"])
        if definition is None or hashlib.sha256(definition["prompt"].encode()).hexdigest() != item["prompt_sha256"]:
            problems.append(f"task prompt checksum differs: {item['id']}")
    for row in rows:
        quality = row.get("quality", {})
        checks = quality.get("checks", {})
        if len(checks) != 7 or not all(isinstance(value, bool) for value in checks.values()):
            problems.append(f"invalid checks: {row.get('case_id')} {row.get('mode')}")
            continue
        if quality.get("passed") != sum(checks.values()) or quality.get("total") != len(checks):
            problems.append(f"invalid check count: {row.get('case_id')} {row.get('mode')}")
        if quality.get("success") != all(checks.values()):
            problems.append(f"invalid success flag: {row.get('case_id')} {row.get('mode')}")
        task = task_definitions.get(row.get("case_id"))
        if task is None or quality != evaluate_record(row, task):
            problems.append(f"grade differs from recorded evidence: {row.get('case_id')} {row.get('mode')}")
        trace = row.get("trace")
        if row.get("trace_metrics") != summarize_trace(row):
            problems.append(f"trace metrics differ: {row.get('case_id')} {row.get('mode')}")
        if trace is not None:
            spans = trace.get("spans", [])
            if (metadata.get("trace_version") != 1 or not spans
                    or len({span.get("span_id") for span in spans}) != len(spans)
                    or any(span.get("parent_span_id") != trace.get("trace_id") or
                           span.get("end_unix_ns", 0) < span.get("start_unix_ns", 0)
                           for span in spans)):
                problems.append(f"invalid trace: {row.get('case_id')} {row.get('mode')}")
            metrics = row.get("trace_metrics") or {}
            if metrics.get("model_usage_missing") == 0 and isinstance(row.get("tokens"), int):
                if metrics.get("model_api_tokens") != row["tokens"]:
                    problems.append(f"model token total differs from API spans: {row.get('case_id')} {row.get('mode')}")
    if not problems and report.get("summary") != summarize(rows):
        problems.append("summary differs from trial records")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    problems = validate(json.loads(args.report.read_text(encoding="utf-8")))
    if problems:
        raise SystemExit("\n".join(problems))
    print("report valid")


if __name__ == "__main__":
    main()
