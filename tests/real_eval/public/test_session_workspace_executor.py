from pathlib import Path

from core.runtime.session import AgentSessionManager
from core.todo import TodoList
from core.todo_store import TodoStore


def test_execute_code_uses_session_workspace(tmp_path):
    registry = AgentSessionManager._build_registry(TodoList(), TodoStore(str(tmp_path / "todo.json")), str(tmp_path))
    executor = registry.get("execute_code")
    assert Path(executor.workspace_root).resolve() == tmp_path.resolve()
