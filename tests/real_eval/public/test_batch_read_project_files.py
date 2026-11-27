from tools.file_tool import ReadFilesTool


def test_two_files_can_be_read_in_one_call(tmp_path):
    (tmp_path / "a.py").write_text("alpha = 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("beta = 2\n", encoding="utf-8")
    output = ReadFilesTool(workspace_root=str(tmp_path)).execute(files=[{"path": "a.py"}, {"path": "b.py"}])
    assert "alpha = 1" in output and "beta = 2" in output
