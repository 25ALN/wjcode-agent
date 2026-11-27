"""Role-restricted sequential multi-agent orchestration."""

from .models import AgentRole, AgentTask, AgentTaskResult, TaskStatus
from .orchestrator import AGENT_TASK_RESULT, AGENT_TASK_UPDATE, MultiAgentOrchestrator


def __getattr__(name):
    if name == "LangGraphMultiAgentOrchestrator":
        from .graph import LangGraphMultiAgentOrchestrator
        return LangGraphMultiAgentOrchestrator
    raise AttributeError(name)

__all__ = [
    "AgentRole",
    "AgentTask",
    "AgentTaskResult",
    "TaskStatus",
    "AGENT_TASK_RESULT",
    "AGENT_TASK_UPDATE",
    "MultiAgentOrchestrator",
    "LangGraphMultiAgentOrchestrator",
]
