import json

from conftest import FAST, FEWER_STEPS, base_job, edited

from harness.adapter import starting_code
from harness.gpu.evaluate import run_job


def result(store, tmp_path, **fields) -> dict:
    run_job(base_job(store, mode="evaluate", out="attempt", **fields), tmp_path)
    return json.loads(store.get("attempt/result.json"))


def test_originals_are_stored_and_repeat_exactly(store):
    made = json.loads(store.get("originals-run/result.json"))
    runs = made["arms"]["original"]["runs"]
    assert len(runs) == 2 * len(made["cases"]) == 12
    assert all(run["diff"]["worst"] == 0 for run in runs)
    assert len(store.keys("originals/")) == 6


def test_a_faster_arm_with_the_same_output_shows_no_difference(store, tmp_path):
    arms = {"best": str(starting_code("fake")), "candidate": str(edited(tmp_path, "fast", *FAST))}
    made = result(store, tmp_path, arms=arms)
    assert {"load", "originals", "generate", "compare", "save_images"} <= set(made["harness_seconds"])
    assert sum(made["harness_seconds"].values()) - made["harness_seconds"]["originals"] <= made["seconds"]
    best, candidate = made["arms"]["best"]["runs"], made["arms"]["candidate"]["runs"]
    assert [run["case"] for run in best] == [run["case"] for run in candidate]
    assert all(run["diff"]["worst"] == 0 for run in candidate)
    assert sum(run["seconds"] for run in candidate) < sum(run["seconds"] for run in best)
    assert [run["case"] for run in best] == ["p1", "p2", "p3", "hid1", "hid2", "hid3"]  # practice warms each kind
    assert store.exists("attempt/images/candidate/hid1.png") and not store.exists("attempt/images/best/hid1.png")


def test_fewer_steps_changes_the_images(store, tmp_path):
    arms = {"best": str(starting_code("fake")), "candidate": str(edited(tmp_path, "steps", *FEWER_STEPS))}
    candidate = result(store, tmp_path, arms=arms)["arms"]["candidate"]
    assert all(run["diff"]["mean"] > 0 for run in candidate["runs"])


def test_a_crash_is_a_recorded_result(store, tmp_path):
    broken = edited(tmp_path, "broken", "STEPS = 8", "STEPS = 8\nraise RuntimeError('broken on purpose')")
    made = result(store, tmp_path, arms={"best": str(starting_code("fake")), "candidate": str(broken)})
    candidate = made["arms"]["candidate"]
    assert candidate["status"] == "crash" and candidate["failed_in"] == "load"
    assert "broken on purpose" in candidate["error"]
    assert b"broken on purpose" in store.get("attempt/logs/candidate.log")


def test_practice_only_runs_no_hidden_case(store, tmp_path):
    arms = {"best": str(starting_code("fake")), "candidate": str(starting_code("fake"))}
    made = result(store, tmp_path, arms=arms, groups=["practice"])
    assert {case["group"] for case in made["cases"]} == {"practice"}


def test_chosen_kinds_run_alone_and_a_practice_case_can_repeat(store, tmp_path):
    arms = {"best": str(starting_code("fake")), "candidate": str(starting_code("fake"))}
    made = result(store, tmp_path, arms=arms, groups=["practice"], kinds=["2", "3"], practice_repeats=2)
    assert [run["case"] for run in made["arms"]["candidate"]["runs"]] == ["p2", "p2", "p3", "p3"]
    (tmp_path / "second").mkdir()
    made = result(store, tmp_path / "second", arms=arms, kinds=["3"], passes=2)
    assert [run["case"] for run in made["arms"]["candidate"]["runs"]] == ["p3", "hid3", "hid3"]


def test_a_failed_arm_does_not_stop_the_other_arms(store, tmp_path):
    broken = edited(tmp_path, "broken", "STEPS = 8", "STEPS = 8\nraise RuntimeError('broken on purpose')")
    arms = {"best": str(starting_code("fake")), "broken": str(broken), "fast": str(edited(tmp_path, "fast", *FAST))}
    made = result(store, tmp_path, arms=arms, save_images=[])["arms"]
    assert made["broken"]["status"] == "crash" and len(made["fast"]["runs"]) == len(made["best"]["runs"]) == 6


def test_a_short_warmup_takes_the_place_of_the_practice_image(store, tmp_path):
    arms = {"best": str(starting_code("fake")), "candidate": str(starting_code("fake"))}
    made = result(store, tmp_path, arms=arms, short_warmup=["candidate"])["arms"]
    assert [run["case"] for run in made["candidate"]["runs"]] == ["hid1", "hid2", "hid3"]
    assert len(made["best"]["runs"]) == 6 and made["best"]["warmup_seconds"] == 0
    assert 0 < made["candidate"]["warmup_seconds"] < sum(run["seconds"] for run in made["best"]["runs"][:3])
