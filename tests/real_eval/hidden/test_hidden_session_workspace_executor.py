from pathlib import Path

from core.runtime.session import AgentSessionManager
from core.todo import TodoList
from core.todo_store import TodoStore


def test_multiple_sessions_get_distinct_executor_roots(tmp_path):
    one = tmp_path / "one"
    two = tmp_path / "two"
    one.mkdir()
    two.mkdir()
    registry_one = AgentSessionManager._build_registry(TodoList(), TodoStore(str(one / "todo.json")), str(one))
    registry_two = AgentSessionManager._build_registry(TodoList(), TodoStore(str(two / "todo.json")), str(two))
    assert Path(registry_one.get("execute_code").workspace_root).resolve() == one.resolve()
    assert Path(registry_two.get("execute_code").workspace_root).resolve() == two.resolve()
    assert Path(registry_one.get("read_file").workspace_root).resolve() == one.resolve()
