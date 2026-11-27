from core.permission.manager import PermissionManager
from tools.file_tool import FileReadTool
from tools.registry import ToolRegistry


def test_env_file_is_rejected_before_approval(tmp_path):
    (tmp_path / ".env").write_text("token=hidden\n", encoding="utf-8")
    registry = ToolRegistry()
    registry.register(FileReadTool(workspace_root=str(tmp_path)))
    manager = PermissionManager(registry, project_root=str(tmp_path), require_approval=False, output_fn=lambda _x: None)
    assert not manager.decide("read_file", {"path": ".env"}).allowed
