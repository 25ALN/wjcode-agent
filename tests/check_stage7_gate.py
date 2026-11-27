"""Exit nonzero if the saved real evaluation shows a quality regression."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage7_metrics import quality_gate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--max-drop", type=float, default=0.0)
    args = parser.parse_args()
    if not 0 <= args.max_drop <= 1:
        parser.error("--max-drop must be 0..1")
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if report.get("metadata", {}).get("kind") not in {"real_llm", "real_llm_read_only"}:
        parser.error("quality gate expects a real LLM report")
    decision = quality_gate(report["records"], args.max_drop)
    print(json.dumps(decision, ensure_ascii=False, indent=2))
    if not decision["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
