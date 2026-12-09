import threading

import pytest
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


def test_patches_skip_a_change_that_the_code_has_already(tmp_path):
    source = tmp_path / "source"
    workspace.create(source, "fake")
    model = source / "fakemodel.py"
    for old, new in (("STEPS = 8", "STEPS = 8  # eight"), ("SCALE = 300", "SCALE = 300  # scale")):
        model.write_text(model.read_text().replace(old, new))
        workspace.git(source, "commit", "-qam", new)
    patches = workspace.git(source, "format-patch", "--stdout", "HEAD~2..HEAD")
    merged = tmp_path / "merged"  # the starting code has the first change already
    workspace.create(merged, "fake")
    (merged / "fakemodel.py").write_text((merged / "fakemodel.py").read_text().replace("STEPS = 8", "STEPS = 8  # eight"))
    workspace.git(merged, "commit", "-qam", "merged")
    workspace.apply(merged, patches)
    assert (merged / "fakemodel.py").read_text() == model.read_text() and workspace.is_clean(merged)
    assert workspace.subject(merged, "HEAD") == "SCALE = 300 # scale"  # git am folds the spaces of a subject
    other = tmp_path / "other"  # a patch that neither applies nor is there fails
    workspace.create(other, "fake")
    (other / "fakemodel.py").write_text((other / "fakemodel.py").read_text().replace("STEPS = 8", "STEPS = 9"))
    workspace.git(other, "commit", "-qam", "nine")
    with pytest.raises(RuntimeError, match="git am"):
        workspace.apply(other, patches)
    assert workspace.is_clean(other) and workspace.subject(other, "HEAD") == "nine"


def test_a_harness_git_command_waits_for_another_that_holds_the_index_lock(tmp_path, monkeypatch):
    folder = tmp_path / "workspace"
    workspace.create(folder, "fake")
    (folder / "new.py").write_text("")
    lock = folder / ".git" / "index.lock"
    lock.touch()
    threading.Timer(0.3, lock.unlink).start()
    workspace.git(folder, "add", "-A")
    assert "new.py" in workspace.git(folder, "diff", "--cached", "--name-only")
    lock.touch()
    monkeypatch.setattr(workspace.time, "sleep", lambda seconds: None)
    with pytest.raises(RuntimeError, match="index.lock"):
        workspace.git(folder, "commit", "-q", "-m", "held")
