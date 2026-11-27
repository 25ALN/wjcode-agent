"""A bounded test command for the isolated real-model repair fixture."""

from __future__ import annotations

import shlex
import subprocess
import sys
from pathlib import Path

from tools.base_tool import BaseTool, CAUTION


class FixtureTestTool(BaseTool):
    name = "execute_code"
    risk_level = CAUTION
    description = "仅运行固定的 tests/test_feature.py 测试。命令：python -m pytest -q tests/test_feature.py"
    parameters = {
        "type": "object", "properties": {
            "code": {"type": "string", "description": "使用 python -m pytest -q tests/test_feature.py"},
            "mode": {"type": "string", "description": "shell"},
        }, "required": ["code"],
    }

    def __init__(self, workspace_root: str):
        self.workspace_root = str(Path(workspace_root).resolve())

    def execute(self, code: str, mode: str = "shell", **kwargs) -> str:
        try:
            parts = shlex.split(code)
        except ValueError:
            return "[错误] 无法解析测试命令"
        allowed = {
            ("python", "-m", "pytest", "-q", "tests/test_feature.py"),
            ("python3", "-m", "pytest", "-q", "tests/test_feature.py"),
            ("pytest", "-q", "tests/test_feature.py"),
        }
        if tuple(parts) not in allowed:
            return "[权限拒绝] 基准测试只允许 python -m pytest -q tests/test_feature.py"
        result = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_feature.py"],
                                cwd=self.workspace_root, capture_output=True, text=True, timeout=20,
                                check=False)
        return f"{(result.stdout + result.stderr)[-2000:]}\n[退出码: {result.returncode}]"
