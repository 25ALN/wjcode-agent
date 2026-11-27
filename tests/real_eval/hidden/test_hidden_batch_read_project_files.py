from core.permission.manager import PermissionManager
from core.runtime.session import AgentSessionManager
from core.todo import TodoList
from core.todo_store import TodoStore
from tools.file_tool import ReadFilesTool


def test_batch_is_bounded_and_mixed_paths_are_independent(tmp_path):
    (tmp_path / "safe.py").write_text("safe_value = 42\n", encoding="utf-8")
    (tmp_path / ".env").write_text("secret=hidden\n", encoding="utf-8")
    tool = ReadFilesTool(workspace_root=str(tmp_path))
    output = tool.execute(files=[{"path": "safe.py"}, {"path": ".env"}, {"path": "../outside.py"}])
    assert "safe_value = 42" in output
    assert "secret=hidden" not in output
    assert output.count("[拒绝]") >= 2
    assert "8 个文件" in tool.execute(files=[{"path": "safe.py"}] * 9)


def test_web_registry_and_permissions_include_batch_tool(tmp_path):
    registry = AgentSessionManager._build_registry(TodoList(), TodoStore(str(tmp_path / "todo.json")), str(tmp_path))
    assert registry.get("read_files") is not None
    manager = PermissionManager(registry, project_root=str(tmp_path), require_approval=True, output_fn=lambda _x: None)
    decision = manager.decide("read_files", {"files": [{"path": "safe.py"}]})
    assert decision.allowed and not decision.requires_approval
