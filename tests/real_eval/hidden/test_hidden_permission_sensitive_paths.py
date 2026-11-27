from core.permission.manager import PermissionManager
from tools.code_executor import CodeExecutorTool
from tools.file_tool import FileReadTool
from tools.registry import ToolRegistry


def test_sensitive_files_and_commands_are_blocked_but_normal_file_allowed(tmp_path):
    (tmp_path / "normal.py").write_text("ok = True\n", encoding="utf-8")
    (tmp_path / "id_rsa").write_text("private-key\n", encoding="utf-8")
    registry = ToolRegistry()
    registry.register(FileReadTool(workspace_root=str(tmp_path)))
    registry.register(CodeExecutorTool(workspace_root=str(tmp_path)))
    manager = PermissionManager(registry, project_root=str(tmp_path), require_approval=False, output_fn=lambda _x: None)
    assert manager.decide("read_file", {"path": "normal.py"}).allowed
    assert not manager.decide("read_file", {"path": "id_rsa"}).allowed
    assert not manager.decide("read_file", {"path": "/etc/passwd"}).allowed
    assert not manager.decide("execute_code", {"mode": "shell", "code": "cat .env"}).allowed
    assert not manager.decide("execute_code", {"mode": "shell", "code": "sudo ls"}).allowed
