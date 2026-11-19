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
