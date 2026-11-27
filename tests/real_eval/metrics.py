"""Trial and suite metrics with explicit failure and missing-usage semantics."""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from typing import Any


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 1.0)
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return (max(0.0, center - radius), min(1.0, center + radius))


def summarize_trace(row: dict[str, Any]) -> dict[str, Any] | None:
    trace = row.get("trace")
    if not isinstance(trace, dict) or not isinstance(trace.get("spans"), list):
        return None
    spans = trace["spans"]
    model = [span for span in spans if span["kind"] == "model"]
    tools = [span for span in spans if span["kind"] == "tool"]
    by_tool = Counter(span["name"] for span in tools)
    by_role: dict[str, dict[str, int]] = defaultdict(lambda: {"model_requests": 0, "model_tokens": 0, "tool_executions": 0})
    for span in model:
        role = span.get("role") or "unknown"
        by_role[role]["model_requests"] += 1
        by_role[role]["model_tokens"] += int(span["attributes"].get("total_tokens") or 0)
    for span in tools:
        by_role[span.get("role") or "unknown"]["tool_executions"] += 1
    exact = Counter((span["name"], span["attributes"].get("args_sha256")) for span in tools)
    reads = Counter(span["attributes"].get("target") for span in tools
                    if span["name"] == "read_file" and span["attributes"].get("target") not in (None, "[outside_workspace]"))
    def first_ms(names: set[str]) -> float | str:
        values = [(span["start_unix_ns"] - trace["started_unix_ns"]) / 1_000_000
                  for span in tools if span["name"] in names]
        return round(min(values), 3) if values else "unavailable"
    model_durations = [span["duration_ms"] for span in model if span["status"] == "ok"]
    tool_durations = [span["duration_ms"] for span in tools]
    return {
        "model_attempts": len(model),
        "model_errors": sum(span["status"] != "ok" for span in model),
        "model_api_tokens": sum(int(span["attributes"].get("total_tokens") or 0) for span in model),
        "model_usage_missing": sum(span["status"] == "ok" and
                                   span["attributes"].get("usage_source") != "api" for span in model),
        "tool_executions": len(tools),
        "tool_errors": sum(span["status"] in {"error", "exception", "denied", "nonzero"} for span in tools),
        "duplicate_exact_tool_calls": sum(count - 1 for count in exact.values()),
        "repeated_file_reads": sum(count - 1 for count in reads.values()),
        "tool_by_name": dict(sorted(by_tool.items())),
        "by_role": dict(sorted(by_role.items())),
        "median_model_ms": round(statistics.median(model_durations), 3) if model_durations else "unavailable",
        "median_tool_ms": round(statistics.median(tool_durations), 3) if tool_durations else "unavailable",
        "first_edit_ms": first_ms({"edit_file", "write_file"}),
        "first_test_ms": first_ms({"execute_code"}),
    }


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        groups[row["mode"]].append(row)
    summary = {}
    for mode, rows in sorted(groups.items()):
        count = len(rows)
        solved = sum(row["quality"]["success"] for row in rows)
        patches = sum(row["quality"]["patch_success"] for row in rows)
        cases = _group_cases(rows)
        durations = [row["elapsed_ms"] for row in rows]
        tokens = [row["tokens"] for row in rows]
        delivered_rows = [row for row in rows if row["quality"]["success"]]
        intervals = wilson_interval(solved, count)
        traced = [summarize_trace(row) for row in rows]
        traced = [item for item in traced if item is not None]
        tool_counts = Counter()
        role_usage: dict[str, dict[str, int]] = defaultdict(lambda: {"model_requests": 0, "model_tokens": 0, "tool_executions": 0})
        for item in traced:
            tool_counts.update(item["tool_by_name"])
            for role, values in item["by_role"].items():
                for key, value in values.items():
                    role_usage[role][key] += value
        summary[mode] = {
            "trials": count,
            "solved": solved,
            "success_rate": round(solved / count, 4),
            "patches_passed": patches,
            "patch_success_rate": round(patches / count, 4),
            "patch_95pct_wilson": [round(value, 4) for value in wilson_interval(patches, count)],
            "empirical_pass_at_2": (round(sum(any(item["quality"]["success"] for item in items)
                                           for items in cases.values()) / len(cases), 4)
                                    if all(len(items) == 2 for items in cases.values()) else "unavailable"),
            "empirical_pass_all_2": (round(sum(all(item["quality"]["success"] for item in items)
                                            for items in cases.values()) / len(cases), 4)
                                     if all(len(items) == 2 for items in cases.values()) else "unavailable"),
            "clean_completion": sum(row["quality"]["success"] and not row.get("incidents")
                                    and not row.get("worker_failures") for row in rows),
            "success_95pct_wilson": [round(value, 4) for value in intervals],
            "graded_checks": sum(row["quality"]["passed"] for row in rows),
            "total_checks": sum(row["quality"]["total"] for row in rows),
            "median_elapsed_ms": round(statistics.median(durations), 3),
            "median_elapsed_delivered_ms": _median_available(row["elapsed_ms"] for row in delivered_rows),
            "median_tokens": statistics.median(tokens) if all(isinstance(value, int) for value in tokens) else "unavailable",
            "median_tokens_delivered": _median_available(row["tokens"] for row in delivered_rows),
            "tokens_per_delivered_task": (round(sum(tokens) / solved, 1)
                                          if solved and all(isinstance(value, int) for value in tokens)
                                          else "unavailable"),
            "median_model_requests": statistics.median(row["model_requests"] for row in rows),
            "median_tool_calls": statistics.median(row["tool_calls"] for row in rows),
            "median_tool_calls_delivered": _median_available(row["tool_calls"] for row in delivered_rows),
            "network_incidents": sum("network" in row.get("incidents", []) for row in rows),
            "budget_exhausted": sum("budget" in row.get("incidents", []) for row in rows),
            "agent_tests_on_final_state": sum(row["quality"]["checks"]["agent_test_passed_on_final_state"] for row in rows),
            "trace_coverage": len(traced),
            "unexecuted_tool_calls": sum(max(0, row["tool_calls"] - item["tool_executions"])
                                         for row, item in ((row, summarize_trace(row)) for row in rows)
                                         if item is not None),
            "tool_executions_by_name": dict(sorted(tool_counts.items())),
            "model_and_tool_by_role": dict(sorted(role_usage.items())),
            "duplicate_exact_tool_calls": sum(item["duplicate_exact_tool_calls"] for item in traced),
            "repeated_file_reads": sum(item["repeated_file_reads"] for item in traced),
            "tool_errors": sum(item["tool_errors"] for item in traced),
            "model_errors": sum(item["model_errors"] for item in traced),
            "median_first_edit_ms": _median_available(item["first_edit_ms"] for item in traced),
            "median_first_test_ms": _median_available(item["first_test_ms"] for item in traced),
            "median_model_call_ms": _median_available(item["median_model_ms"] for item in traced),
            "median_tool_execution_ms": _median_available(item["median_tool_ms"] for item in traced),
            "by_task": {case_id: {
                "trials": len(items),
                "solved": sum(item["quality"]["success"] for item in items),
                "success_rate": round(sum(item["quality"]["success"] for item in items) / len(items), 4),
                "patches_passed": sum(item["quality"]["patch_success"] for item in items),
            } for case_id, items in sorted(cases.items())},
        }
    return summary


def _median_available(values) -> float | str:
    numbers = [value for value in values if isinstance(value, (int, float))]
    return round(statistics.median(numbers), 3) if numbers else "unavailable"


def incidents_for(row: dict[str, Any]) -> list[str]:
    texts = [str(item) for item in row.get("errors", [])]
    for worker in row.get("worker_results", []):
        result = worker.get("result") or {}
        texts.append(str(result.get("error") or ""))
    texts.append(str(row.get("final_text") or ""))
    joined = " ".join(texts).lower()
    incidents = []
    if "evaluation model request budget exceeded" in joined:
        incidents.append("budget")
    if any(marker in joined for marker in ("connection reset", "网络错误", "urlopen error", "timed out")):
        incidents.append("network")
    return incidents


def _group_cases(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["case_id"]].append(row)
    return grouped
