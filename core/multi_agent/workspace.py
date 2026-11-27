"""Workspace boundaries and observed file changes for serial write/test workers."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

from tools.base_tool import BaseTool


SKIP_DIRS = {".git", ".agent_sessions", "venv", ".venv", "node_modules", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
SKIP_SUFFIXES = {".pyc", ".pyo"}


def workspace_root(registry) -> Path | None:
    if registry is None:
        return None
    for name in ("write_file", "edit_file", "execute_code", "read_file"):
        tool = registry.get(name)
        if tool is not None and getattr(tool, "workspace_root", None):
            return Path(tool.workspace_root).resolve()
    return None


def explicit_write_scope(user_input: str) -> tuple[str, ...]:
    """Narrow writes only when the user explicitly says to edit only named paths."""
    if not re.search(r"(?:仅|只)(?:修改|编辑|改动)|only\s+(?:edit|modify|change)", user_input, re.I):
        return ()
    paths = re.findall(r"`([^`]+)`", user_input)
    return tuple(path for path in paths if path and not path.startswith("-") and ("/" in path or "." in path))


def allowed_path(path: str, root: Path, scope: tuple[str, ...] = ()) -> bool:
    try:
        target = (root / path).resolve()
        target.relative_to(root)
    except (ValueError, OSError):
        return False
    if not scope:
        return True
    for entry in scope:
        try:
            allowed = (root / entry).resolve()
            allowed.relative_to(root)
            if target == allowed or target.is_relative_to(allowed):
                return True
        except (ValueError, OSError):
            continue
    return False


class ScopedWriteTool(BaseTool):
    """Preserve the existing tool approval and schema while limiting its path."""

    def __init__(self, wrapped: BaseTool, root: Path, scope: tuple[str, ...]):
        self.wrapped = wrapped
        self.root = root
        self.scope = scope
        self.name = wrapped.name
        self.description = wrapped.description
        self.parameters = wrapped.parameters
        self.risk_level = wrapped.risk_level

    def execute(self, **kwargs) -> str:
        path = kwargs.get("path")
        if not isinstance(path, str) or not allowed_path(path, self.root, self.scope):
            return f"[权限拒绝] 修改路径超出任务工作区或明确范围: {path}"
        return self.wrapped.execute(**kwargs)


def snapshot(root: Path) -> dict[str, str]:
    """Fingerprint source files without following symlinks or reading protected files."""
    result: dict[str, str] = {}
    for directory, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [name for name in dirs if name not in SKIP_DIRS and not (Path(directory) / name).is_symlink()]
        for name in files:
            path = Path(directory) / name
            if path.is_symlink() or path.suffix in SKIP_SUFFIXES or name.startswith(".env"):
                continue
            try:
                relative = path.relative_to(root).as_posix()
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                result[relative] = digest
            except (OSError, ValueError):
                continue
    return result


def changed_files(before: dict[str, str], after: dict[str, str]) -> list[str]:
    return sorted(path for path in before.keys() | after.keys() if before.get(path) != after.get(path))
