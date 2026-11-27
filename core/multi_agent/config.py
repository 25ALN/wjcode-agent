"""Small runtime switches for measured multi-agent rollouts."""

from __future__ import annotations

import os


def parallel_explore_enabled() -> bool:
    value = os.getenv("AGENT_MULTI_AGENT_PARALLEL_EXPLORE", "true").strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError("AGENT_MULTI_AGENT_PARALLEL_EXPLORE 必须为 true 或 false")
