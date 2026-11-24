"""Write comparable, deterministic multi-agent orchestration measurements.

Usage: ``venv/bin/python tests/benchmark_multi_agent.py old OUTPUT.json``
The output is a measurement from the current run, not a real-LLM success rate.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_multi_agent_baseline import CASES, run_case
from core.multi_agent.graph import LangGraphMultiAgentOrchestrator


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] not in {"old", "graph"}:
        raise SystemExit("usage: benchmark_multi_agent.py {old|graph} OUTPUT.json")
    scheduler_type = LangGraphMultiAgentOrchestrator if sys.argv[1] == "graph" else None
    records = []
    for case_id in CASES:
        samples = [run_case(case_id, scheduler_type) if scheduler_type else run_case(case_id) for _ in range(30)]
        record = samples[0]
        record.pop("worker_inputs")
        latencies = sorted(sample["elapsed_ms"] for sample in samples)
        record["runs"] = len(samples)
        record["elapsed_median_ms"] = round(statistics.median(latencies), 3)
        record["elapsed_p95_ms"] = latencies[28]
        assert all(sample["node_sequence"] == record["node_sequence"] for sample in samples)
        records.append(record)
    Path(sys.argv[2]).write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
