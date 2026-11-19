import json

import numpy as np
from conftest import FAST, FEWER_STEPS, base_job, edited

from harness.adapter import starting_code
from harness.compare import Limits
from harness.gpu.evaluate import run_job
from harness.verdict import Rule, decide, speed

RULE = Rule(noise_cap=0.5)  # laptop timings of a tiny model are noisy
LIMITS = Limits(mean=0.01, worst=0.5)


def test_a_clear_improvement_is_faster():
    times = np.random.default_rng(1).normal(1.0, 0.005, 16)
    verdict = speed(list(times), list(times * 0.9), Rule())
    assert verdict["faster"] and 0.09 < verdict["improvement"] < 0.11 and verdict["ci_low"] > 0.05


def test_an_improvement_below_the_minimum_effect_is_not_faster():
    times = np.random.default_rng(1).normal(1.0, 0.005, 16)
    assert not speed(list(times), list(times * 0.99), Rule())["faster"]


def test_the_same_code_twice_is_not_faster():
    rng = np.random.default_rng(2)
    assert not speed(list(rng.normal(1.0, 0.01, 16)), list(rng.normal(1.0, 0.01, 16)), Rule())["faster"]


def test_noisy_timings_give_no_verdict():
    rng = np.random.default_rng(3)
    verdict = speed(list(rng.normal(1.0, 0.01, 16)), list(rng.uniform(0.3, 1.2, 16)), Rule())
    assert not verdict["faster"] and "noisy" in verdict["reason"]


def decision(store, tmp_path, candidate) -> dict:
    arms = {"best": str(starting_code("fake")), "candidate": str(candidate)}
    run_job(base_job(store, mode="evaluate", arms=arms, out="attempt"), tmp_path)
    return decide(json.loads(store.get("attempt/result.json")), LIMITS, RULE)


def test_a_correct_and_faster_candidate_is_kept(store, tmp_path):
    made = decision(store, tmp_path, edited(tmp_path, "fast", *FAST))
    assert made["verdict"] == "kept" and made["reasons"] == []
    assert made["speed"]["improvement"] > 0.3 and made["guard"]["ok"]
    assert all(row["pass"] for row in made["practice"])


def test_a_lossy_candidate_is_rejected_without_detail_on_hidden_cases(store, tmp_path):
    made = decision(store, tmp_path, edited(tmp_path, "steps", *FEWER_STEPS))
    assert made["verdict"] == "rejected" and made["correct"] == {"practice": False, "hidden": False}
    assert not any(row["pass"] for row in made["practice"])
    assert "h0" not in json.dumps(made)


def test_an_unchanged_candidate_is_rejected_as_not_faster(store, tmp_path):
    made = decision(store, tmp_path, starting_code("fake"))
    assert made["verdict"] == "rejected" and made["correct"] == {"practice": True, "hidden": True}


def test_a_crash_is_rejected_with_its_error(store, tmp_path):
    broken = edited(tmp_path, "broken", "STEPS = 8", "STEPS = 8\nraise RuntimeError('broken on purpose')")
    made = decision(store, tmp_path, broken)
    assert made["verdict"] == "rejected" and "broken on purpose" in made["candidate_error"]
