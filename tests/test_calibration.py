from conftest import HIDDEN

from harness.calibration import report, run, table
from harness.cases import dumps
from harness.evaluation import originals_job
from harness.runners import LocalRunner
from harness.store import LocalStore
from harness.verdict import Rule


def result(group: str, mean: float, worst: float, name: str) -> tuple[dict, dict]:
    arm = {"status": "ok", "runs": [{"case": "p0", "seconds": 1.0, "diff": {"mean": mean, "worst": worst}}]}
    return {"name": name, "group": group, "what": ""}, {"harness_error": "", "arms": {name: arm}}


def test_limits_sit_between_the_harmless_and_the_harmful_candidates():
    made = report([result("harmless", 0.01, 0.4, "a"), result("harmless", 0.02, 0.2, "b"),
                   result("harmful", 2.0, 40.0, "c"), result("harmful", 0.5, 10.0, "d")])
    assert made["separable"]
    assert 0.02 < made["limits"]["mean"] < 0.5 and 0.4 < made["limits"]["worst"] < 10.0


def test_a_reordering_is_reported_and_sets_no_limit():
    made = report([result("harmless", 0.0, 0.0, "a"), result("reorder", 14.0, 120.0, "b"),
                   result("reorder", 0.0, 0.0, "c"), result("harmful", 0.3, 1.1, "d")])
    assert made["separable"] and made["limits"]["mean"] < 0.3 and made["reorders_within_limits"] == ["c"]


def test_a_harmful_candidate_inside_the_noise_means_no_limits():
    made = report([result("harmless", 0.5, 5.0, "a"), result("harmful", 0.4, 4.0, "b")])
    assert not made["separable"] and made["limits"] is None


def test_the_fake_model_calibrates_on_this_machine(tmp_path):
    store = LocalStore(tmp_path / "store")
    store.put("targets/fake/hidden.json", dumps(HIDDEN).encode())
    runner = LocalRunner(str(store.root))
    runner.run([originals_job("fake", "cpu", "originals-run")])
    made = report(run("fake", runner, tmp_path / "work", "test", arms_per_job=3), Rule(noise_cap=0.5))
    rows = {row["name"]: row for row in made["rows"]}
    assert made["separable"] and made["cheats_rejected"], table(made)
    assert rows["rerun"]["worst"] == 0 and rows["steps_7"]["correct"] == {"practice": False, "hidden": False}
    assert rows["fast"]["verdict"] == "kept"
    # The stored images pass on the practice cases, but they give no speed on the hidden cases.
    assert rows["stored_image"]["correct"]["practice"] and rows["stored_image"]["verdict"] == "rejected"
