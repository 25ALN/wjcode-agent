"""Serial coordinator decisions made from validated worker outcomes."""

from __future__ import annotations

from dataclasses import dataclass

from .models import AgentRole, AgentTaskResult, FailureKind, TaskStatus


@dataclass(frozen=True)
class CoordinatorDecision:
    destination: str
    reason: str
    retry_exhausted: bool = False


def decide_next(role: AgentRole, result: AgentTaskResult, retry_count: int, max_retries: int) -> CoordinatorDecision:
    """A worker may suggest an action, but only the coordinator can route."""
    if role == AgentRole.EXPLORE:
        if result.status == TaskStatus.COMPLETED and result.next_action == "implement":
            return CoordinatorDecision("implement", "探索完成，需要实施")
        return CoordinatorDecision("coordinator_finalize", "探索结束或失败")
    if role == AgentRole.IMPLEMENT:
        if result.status == TaskStatus.COMPLETED and result.next_action == "test":
            return CoordinatorDecision("test", "实施完成，需要验证")
        return CoordinatorDecision("coordinator_finalize", "实施结束或失败")
    if role == AgentRole.TEST:
        retryable = result.failure_kind in {FailureKind.ASSERTION_FAILURE, FailureKind.NONZERO_EXIT}
        wants_retry = result.status == TaskStatus.FAILED and result.next_action == "retry_implement"
        if wants_retry and retryable and retry_count < max_retries:
            return CoordinatorDecision("implement", "验证失败且可修复")
        if wants_retry and retryable and retry_count >= max_retries:
            return CoordinatorDecision("coordinator_finalize", "达到返工上限", retry_exhausted=True)
        return CoordinatorDecision("coordinator_finalize", "验证完成或执行故障")
    return CoordinatorDecision("coordinator_finalize", "没有后续 Worker 阶段")
