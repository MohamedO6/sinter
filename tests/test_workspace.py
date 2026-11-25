from harness import workspace


def test_a_workspace_tracks_snapshots_and_reverts(tmp_path):
    folder = tmp_path / "workspace"
    base = workspace.create(folder, "fake")
    (folder / ".harness").mkdir()
    (folder / ".harness" / "x").write_text("private")
    assert workspace.is_clean(folder)

    (folder / "fakemodel.py").write_text("STEPS = 1\n")
    (folder / "new.py").write_text("")
    assert not workspace.is_clean(folder)
    snap = workspace.snapshot(folder, tmp_path / "snap")
    assert (snap / "fakemodel.py").read_text() == "STEPS = 1\n" and (snap / "new.py").exists()
    assert not (snap / ".harness").exists()

    workspace.git(folder, "add", "-A")
    workspace.git(folder, "commit", "-q", "-m", "one step is enough")
    commit = workspace.head(folder)
    assert workspace.subject(folder, commit) == "one step is enough"
    assert "+STEPS = 1" in workspace.diff(folder, base, commit)
    assert "STEPS = 8" in (workspace.export(folder, base, tmp_path / "base") / "fakemodel.py").read_text()

    workspace.reset(folder, base)
    assert workspace.head(folder) == base and not (folder / "new.py").exists()
    assert (folder / ".harness" / "x").exists()


def test_the_empty_files_of_the_shell_sandbox_are_removed(tmp_path):
    folder = tmp_path / "workspace"
    workspace.create(folder, "fake")
    (folder / "package").mkdir()
    for name, text in ((".bashrc", ""), (".gitconfig", ""), ("notes.txt", "kept"), ("package/__init__.py", "")):
        (folder / name).write_text(text)
    workspace.drop_placeholders(folder)
    left = workspace.git(folder, "status", "--porcelain", "--untracked-files=all").split()
    assert left == ["??", "notes.txt", "??", "package/__init__.py"]


def test_a_snapshot_keeps_a_link_as_a_link(tmp_path):
    folder = tmp_path / "workspace"
    workspace.create(folder, "fake")
    (tmp_path / "outside").write_text("not for the agent")
    (folder / "linked.py").symlink_to(tmp_path / "outside")
    snap = workspace.snapshot(folder, tmp_path / "snap")
    assert (snap / "linked.py").is_symlink() and (snap / "fakemodel.py").is_file()
