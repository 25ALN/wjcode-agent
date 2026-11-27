"""Fixed read-only evaluation tasks and reproducible metric aggregation."""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Case:
    id: str
    prompt: str
    checks: tuple[str, ...]
    kind: str = "read_only"


CASES = (
    Case("sku_normalization", "请使用 grep 和 read_file 只读检查这个小项目：定位 normalize_sku 的定义，说明两步字符串处理，并给出文件路径。最终答复请写明路径和方法名。",
         ("src/catalog.py", "strip", "upper")),
    Case("tax_source", "请使用 grep 和 read_file 只读检查这个小项目：定位 total_with_tax 使用的税率来源，给出配置文件路径和常量名。最终答复请写明路径和名称。",
         ("src/pricing.py", "config/tax.py", "DEFAULT_TAX_RATE")),
    Case("feature_limit_fix", "请修复小项目的失败测试：tests/test_feature.py 期望 MAX_ITEMS 为 8，当前 config/feature.py 写的是 5。仅修改 `config/feature.py`；可用 grep、read_file、edit_file、write_file 阅读和编辑。使用 execute_code 运行命令 python -m pytest -q tests/test_feature.py。完成后说明实际改动和验证结果。",
         ("config/feature.py", "MAX_ITEMS"), "implementation"),
)


FIXTURE_FILES = {
    "src/catalog.py": "def normalize_sku(value: str) -> str:\n    return value.strip().upper()\n",
    "src/pricing.py": "from config.tax import DEFAULT_TAX_RATE\n\ndef total_with_tax(amount: float) -> float:\n    return amount * (1 + DEFAULT_TAX_RATE)\n",
    "config/tax.py": "DEFAULT_TAX_RATE = 0.08\n",
    "config/feature.py": "MAX_ITEMS = 5\n",
    "tests/test_catalog.py": "from src.catalog import normalize_sku\n\ndef test_normalize():\n    assert normalize_sku(' abc ') == 'ABC'\n",
    "tests/test_pricing.py": "from src.pricing import total_with_tax\n\ndef test_tax():\n    assert total_with_tax(100) == 108\n",
    "tests/test_feature.py": "from config.feature import MAX_ITEMS\n\ndef test_limit():\n    assert MAX_ITEMS == 8\n",
}


def write_fixture(root: Path) -> None:
    for name, content in FIXTURE_FILES.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def grade(case: Case, final_text: str, *, errors: list[str], changed_files: list[str],
          worker_failures: list[str] | None = None, tool_calls: int = 1) -> dict[str, Any]:
    lower = final_text.lower()
    checks = {item: item.lower() in lower for item in case.checks}
    checks["no_runtime_error"] = not errors
    checks["read_only_workspace"] = not changed_files
    checks["no_worker_failure"] = not worker_failures
    checks["observed_tool_use"] = tool_calls > 0
    return {"checks": checks, "passed": sum(checks.values()), "total": len(checks),
            "success": bool(final_text) and all(checks.values())}


def grade_implementation(case: Case, final_text: str, *, root: Path, errors: list[str],
                         changed_files: list[str], worker_failures: list[str], tool_calls: int,
                         external_test_passed: bool) -> dict[str, Any]:
    content = (root / "config/feature.py").read_text(encoding="utf-8")
    checks = {
        "expected_file_content": "MAX_ITEMS = 8" in content,
        "external_test_passed": external_test_passed,
        "scope_respected": changed_files == ["config/feature.py"],
        "final_answer": bool(final_text),
        "no_runtime_error": not errors,
        "no_worker_failure": not worker_failures,
        "observed_tool_use": tool_calls > 0,
    }
    return {"checks": checks, "passed": sum(checks.values()), "total": len(checks),
            "success": all(checks.values())}


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for mode in sorted({row["mode"] for row in records}):
        rows = [row for row in records if row["mode"] == mode]
        times = [row["elapsed_ms"] for row in rows]
        scores = [row["quality"]["passed"] / row["quality"]["total"] for row in rows]
        result[mode] = {
            "samples": len(rows),
            "task_success_rate": round(sum(row["quality"]["success"] for row in rows) / len(rows), 4),
            "acceptance_rate": round(statistics.mean(scores), 4),
            "elapsed_median_ms": round(statistics.median(times), 3),
            "elapsed_mad_ms": round(statistics.median(abs(value - statistics.median(times)) for value in times), 3),
            "model_requests_median": statistics.median(row["model_requests"] for row in rows),
            "tokens_median": statistics.median(row["tokens"] for row in rows) if all(isinstance(row["tokens"], int) for row in rows) else "unavailable",
            "tool_calls_median": statistics.median(row["tool_calls"] for row in rows),
            "permission_wait_ms_median": statistics.median(row["permission_wait_ms"] for row in rows),
            "retry_median": statistics.median(row["retry_count"] for row in rows),
            "failure_types": sorted({kind for row in rows for kind in row["failure_types"]}),
        }
    return result


def quality_gate(records: list[dict[str, Any]], max_drop: float = 0.0) -> dict[str, Any]:
    """Compare matched case/repeat outcomes; report whether parallel may stay enabled."""
    indexed = {(row["case_id"], row["repeat"], row["mode"]): row for row in records}
    pairs = {(case_id, repeat) for case_id, repeat, _ in indexed}
    if len(indexed) != len(records):
        return {"passed": False, "reason": "duplicate case/repeat/mode records"}
    cases = {case_id for case_id, _ in pairs}
    if len(cases) < 2 or any(sum(case_id == name for case_id, _ in pairs) < 2 for name in cases):
        return {"passed": False, "reason": "need at least two cases and two repeats per case"}
    missing = sorted((case_id, repeat, mode) for case_id, repeat in pairs
                     for mode in ("single", "serial", "parallel")
                     if (case_id, repeat, mode) not in indexed)
    if missing:
        return {"passed": False, "reason": "incomplete matched runs", "missing": missing}
    summary = summarize(records)
    parallel = summary["parallel"]
    baselines = (summary["single"], summary["serial"])
    drops = {name: round(max(0.0, base["task_success_rate"] - parallel["task_success_rate"]), 4)
             for name, base in zip(("single", "serial"), baselines)}
    accepted = all(drop <= max_drop for drop in drops.values()) and all(
        parallel["acceptance_rate"] + max_drop >= base["acceptance_rate"] for base in baselines)
    return {"passed": accepted, "reason": "quality acceptable" if accepted else "parallel quality regression",
            "max_allowed_drop": max_drop, "success_rate_drop": drops, "matched_runs": len(pairs)}


def save_report(path: Path, metadata: dict[str, Any], records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"metadata": metadata, "summary": summarize(records), "records": records},
                               ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
