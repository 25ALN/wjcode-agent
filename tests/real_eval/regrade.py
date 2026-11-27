"""Recompute incident diagnostics from saved traces without rerunning the model."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from grading import evaluate_record
from metrics import incidents_for, summarize, summarize_trace


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    manifest = Path(__file__).with_name("tasks.json")
    definitions = json.loads(manifest.read_text(encoding="utf-8"))
    tasks = {task["id"]: task for task in definitions}
    for item in report["metadata"]["tasks"]:
        if hashlib.sha256(tasks[item["id"]]["prompt"].encode()).hexdigest() != item["prompt_sha256"]:
            raise SystemExit(f"task prompt changed since trial: {item['id']}")
    prior_grading_version = report["metadata"].get("grading_version")
    if prior_grading_version != 2 and "original_summary" not in report["metadata"]:
        report["metadata"]["original_summary"] = report["summary"]
    for row in report["records"]:
        if prior_grading_version != 2 and "legacy_quality" not in row:
            row["legacy_quality"] = row["quality"]
        row["quality"] = evaluate_record(row, tasks[row["case_id"]])
        row["trace_metrics"] = summarize_trace(row)
        row["incidents"] = incidents_for(row)
        row["failure_kind"] = ("infrastructure" if "network" in row["incidents"] else
                               "budget" if "budget" in row["incidents"] else
                               "agent" if not row["quality"]["success"] else "none")
    report["summary"] = summarize(report["records"])
    report["metadata"]["grading_version"] = 2
    report["metadata"]["regraded_from_saved_trace"] = True
    report["metadata"]["grading_task_definitions"] = definitions
    report["metadata"]["regrade_manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    report["metadata"]["grader_sha256"] = hashlib.sha256(Path(__file__).with_name("grading.py").read_bytes()).hexdigest()
    report["metadata"]["metrics_sha256"] = hashlib.sha256(Path(__file__).with_name("metrics.py").read_bytes()).hexdigest()
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
