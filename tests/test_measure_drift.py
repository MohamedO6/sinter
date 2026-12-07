from harness.measure_drift import main, summary


def test_the_drift_measurement_times_three_cases_in_turns(tmp_path, capsys):
    found = main(["--target", "fake", "--store", str(tmp_path / "store"), "--minutes", "0.03", "--windows", "2"])
    assert len(found) == 3 and all(row["runs"] >= 1 and row["drift_percent"][0] == 0.0 for row in found.values())
    assert "largest_drift_percent" in capsys.readouterr().out


def test_the_summary_gives_the_drift_of_each_window_from_the_first():
    runs = {"a": [[10, 1.0], [70, 1.0], [130, 1.02], [190, 1.02]]}
    assert summary(runs, 4, 2) == {"a": {"runs": 4, "medians": [1.0, 1.02], "drift_percent": [0.0, 2.0]}}


def test_the_runner_waits_as_long_as_the_script_may_run(tmp_path, monkeypatch):
    from harness import measure_drift
    seen = {}

    def script(self, *arguments, warm=True):
        seen["runner"], seen["script"] = self.runner.timeout_s, self.request["seconds"]
        raise SystemExit("stop here")

    monkeypatch.setattr(measure_drift.Trials, "script", script)
    try:
        main(["--target", "fake", "--store", str(tmp_path / "store"), "--minutes", "40"])
    except SystemExit:
        pass
    assert seen["runner"] == seen["script"] >= 40 * 60
