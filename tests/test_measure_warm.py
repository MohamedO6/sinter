import pytest

from harness import measure_warm
from harness.evaluation import originals_job
from harness.measure_warm import main
from harness.runners import LocalRunner
from harness.store import LocalStore


def test_the_measurement_of_the_warm_session_runs_each_kind_of_trial(tmp_path, monkeypatch, capsys):
    store = LocalStore(tmp_path / "store")
    LocalRunner(str(store.root)).run([originals_job("fake", "cpu", "originals-run")])
    monkeypatch.setattr(LocalRunner, "set_aside", lambda self: [session.stop() for session in self.sessions.values()])
    rows = main(["--target", "fake", "--store", str(store.root), "--trials", "2"])
    kinds = [row["kind"] for row in rows]
    assert kinds == ["block", "block", "step", "step", "cold step", "cold step", "aside", "after aside", "crash",
                     "after crash"]
    steps = [row for row in rows if "step" in row["kind"]]
    assert all(row["exit_code"] == 0 and row["error"] == 0.0 and row["seconds"] > 0 for row in steps), steps
    assert rows[0]["skipped"] == "no torch" and rows[0]["session"]["new"] and not rows[2]["session"]["new"]
    assert rows[7]["session"]["new"] and rows[8]["exit_code"] == 3 and rows[9]["session"]["new"]
    assert "step: median" in capsys.readouterr().out


def test_the_list_prints_every_line_of_the_script(tmp_path, monkeypatch, capsys):
    store = LocalStore(tmp_path / "store")
    LocalRunner(str(store.root)).run([originals_job("fake", "cpu", "originals-run")])
    lines = [f"module.{index} Linear" for index in range(2000)]  # more than the tail of stdout that comes back
    monkeypatch.setattr(measure_warm, "BLOCK", f"print({chr(10).join(lines)!r})")
    assert main(["--target", "fake", "--store", str(store.root), "--list"]) == []
    assert capsys.readouterr().out.splitlines() == lines
