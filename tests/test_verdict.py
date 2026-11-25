import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest
from conftest import FAST, FAST_BUT_ONE_KIND_SLOW, FEWER_STEPS, HIDDEN, base_job, edited

from harness.adapter import starting_code
from harness.campaign import Campaign
from harness.compare import Limits
from harness.gpu.evaluate import run_job
from harness.verdict import Rule, decide, early_stop, gate, memory, speed, timed

RULE = Rule()
LIMITS = Limits(mean=0.01, worst=0.5)


def kinds(*times: tuple[float, float]) -> list[dict]:
    return [{"kind": str(index + 1), "size": "96x96", "best_s": best, "candidate_s": candidate}
            for index, (best, candidate) in enumerate(times)]


def test_a_change_that_is_faster_on_average_is_faster():
    verdict = speed(kinds((1.0, 0.9), (1.0, 0.95), (1.0, 1.05)), Rule())
    assert verdict["faster"] and 0.03 < verdict["improvement"] < 0.04
    assert verdict["slowest_kind"] == "3" and verdict["slowest_change"] == pytest.approx(-0.05)


def test_an_average_below_the_minimum_effect_is_not_faster():
    verdict = speed(kinds((1.0, 0.995), (1.0, 0.995), (1.0, 0.995)), Rule())
    assert not verdict["faster"] and "on average" in verdict["reasons"][0]


def test_one_kind_that_is_much_slower_is_not_faster():
    verdict = speed(kinds((1.0, 0.5), (1.0, 0.5), (1.0, 1.12)), Rule())
    assert verdict["improvement"] > 0.3 and not verdict["faster"] and "kind 3" in verdict["reasons"][0]
    assert speed(kinds((1.0, 0.5), (1.0, 0.5), (1.0, 1.09)), Rule())["faster"]


def test_each_kind_counts_the_same_whatever_its_time():
    verdict = speed(kinds((10.0, 10.0), (0.1, 0.05)), Rule())
    assert verdict["improvement"] == pytest.approx(1 - 0.5 ** 0.5)


def test_a_test_stops_when_the_kinds_that_are_left_cannot_bring_the_average_up():
    same = kinds(*[(1.0, 1.0)] * 13)
    assert early_stop(same[:12], 12, Rule()) is None  # 12 kinds at 2% each would still reach 1% on average
    assert "out of reach" in early_stop(same, 11, Rule())
    assert early_stop(kinds((1.0, 0.9), *[(1.0, 1.0)] * 12), 11, Rule()) is None  # a kind gained 10%, so more can
    assert "slower" in early_stop(kinds((1.0, 0.5), (1.0, 1.12)), 22, Rule())


def test_the_quick_stage_stops_a_candidate_that_is_slower_there():
    assert gate(kinds((1.0, 1.005), (1.0, 1.005)), Rule()) is None
    assert gate(kinds((1.0, 1.02), (1.0, 1.02)), Rule()).startswith("slower by 2.0% on average")
    assert timed([3.0, 1.0, 2.0]) == 1.5 and timed([2.0]) == 2.0  # the first run of several warms the shape


STOP = {"limits": asdict(LIMITS), "rule": asdict(RULE)}


def decision(store, tmp_path, candidate, **fields) -> dict:
    arms = {"best": str(starting_code("fake")), "candidate": str(candidate)}
    run_job(base_job(store, mode="evaluate", arms=arms, out="attempt", **fields), tmp_path)
    return decide(json.loads(store.get("attempt/result.json")), LIMITS, RULE)


def shows_no_hidden_case(made: dict) -> bool:
    text = json.dumps(made)
    return not any(case.id in text or case.prompt in text for case in HIDDEN)


def test_a_correct_and_faster_candidate_is_kept(store, tmp_path):
    made = decision(store, tmp_path, edited(tmp_path, "fast", *FAST))
    assert made["verdict"] == "kept" and made["reasons"] == []
    assert made["speed"]["improvement"] > 0.3 and [row["kind"] for row in made["speed"]["kinds"]] == ["1", "2", "3"]
    assert all(row["pass"] for row in made["practice"]) and shows_no_hidden_case(made)


def test_a_candidate_that_needs_much_more_gpu_memory_is_rejected(store, tmp_path):
    arms = {"best": str(starting_code("fake")), "candidate": str(edited(tmp_path, "fast", *FAST))}
    run_job(base_job(store, mode="evaluate", arms=arms, out="attempt"), tmp_path)
    result = json.loads(store.get("attempt/result.json"))
    for arm, peaks in (("best", (20, 24)), ("candidate", (20, 71))):  # the last image is the largest
        for run in result["arms"][arm]["runs"]:
            run["peak_memory_bytes"] = peaks[run is result["arms"][arm]["runs"][-1]] * 2**30
    made = decide(result, LIMITS, RULE)
    assert made["verdict"] == "rejected" and made["speed"]["faster"]
    assert made["reasons"] == ["the peak GPU memory is 71.0 GiB, more than 1.25 times the 24.0 GiB of the best"]
    assert shows_no_hidden_case(made)
    result["arms"]["candidate"]["runs"][-1]["peak_memory_bytes"] = 30 * 2**30
    assert decide(result, LIMITS, RULE)["verdict"] == "kept"


def test_the_answer_of_the_quick_stage_shows_the_memory_of_both_arms(store, tmp_path):
    arms = {"best": str(starting_code("fake")), "candidate": str(edited(tmp_path, "fast", *FAST))}
    run_job(base_job(store, mode="evaluate", arms=arms, out="attempt", groups=["practice"]), tmp_path)
    result = json.loads(store.get("attempt/result.json"))
    table = lambda: Campaign.practice_table(SimpleNamespace(limits=LIMITS, rule=RULE), result, "")
    assert "memory" not in table()
    for arm, gib in (("best", 24), ("candidate", 71)):
        result["arms"][arm]["runs"][0]["peak_memory_bytes"] = gib * 2**30
    assert "best 24.0 GiB, yours 71.0 GiB. Allowed over all kinds: 1.25 times the best." in table()


def test_a_target_that_reports_no_memory_passes_the_memory_rule():
    assert memory([{"peak_memory_bytes": 0}], [{"peak_memory_bytes": 0}], RULE)["ok"]
    assert memory([{}], [{}], RULE) == {"best_bytes": 0, "candidate_bytes": 0, "ok": True}


def test_a_candidate_that_is_slower_on_one_kind_is_rejected(store, tmp_path):
    made = decision(store, tmp_path, edited(tmp_path, "slow", *FAST_BUT_ONE_KIND_SLOW))
    assert made["verdict"] == "rejected" and made["correct"] == {"practice": True, "hidden": True}
    assert made["speed"]["slowest_kind"] == "2" and any("kind 2" in reason for reason in made["reasons"])


def test_a_lossy_candidate_is_rejected_without_detail_on_hidden_cases(store, tmp_path):
    made = decision(store, tmp_path, edited(tmp_path, "steps", *FEWER_STEPS))
    assert made["verdict"] == "rejected" and made["correct"] == {"practice": False, "hidden": False}
    assert not any(row["pass"] for row in made["practice"]) and shows_no_hidden_case(made)


def test_an_unchanged_candidate_is_rejected_as_not_faster(store, tmp_path):
    made = decision(store, tmp_path, starting_code("fake"))
    assert made["verdict"] == "rejected" and made["correct"] == {"practice": True, "hidden": True}
    assert made["speed"]["improvement"] == pytest.approx(0) and made["reasons"] == ["not faster by 1% on average over the kinds"]


def test_a_crash_is_rejected_with_its_error(store, tmp_path):
    broken = edited(tmp_path, "broken", "STEPS = 8", "STEPS = 8\nraise RuntimeError('broken on purpose')")
    made = decision(store, tmp_path, broken)
    assert made["verdict"] == "rejected" and "broken on purpose" in made["candidate_error"]


def test_short_warmups_count_as_warmup_and_give_no_practice_rows(store, tmp_path):
    made = decision(store, tmp_path, edited(tmp_path, "fast", *FAST), short_warmup=["best", "candidate"])
    load = json.loads(store.get("attempt/result.json"))["arms"]["candidate"]["load_seconds"]
    assert made["practice"] == [] and made["correct"]["hidden"] and made["load_warmup"]["seconds"] > load


def test_a_test_that_stopped_early_is_rejected_with_the_reason(store, tmp_path):
    made = decision(store, tmp_path, edited(tmp_path, "steps", *FEWER_STEPS), stop=STOP)
    assert made["verdict"] == "rejected" and made["correct"]["hidden"] is False and shows_no_hidden_case(made)
    assert "the test stopped after 1 of 3 kinds: an image differs from its original" in made["reasons"]
    assert len(made["speed"]["kinds"]) == 1


def test_a_test_that_stopped_after_the_quick_stage_says_so(store, tmp_path):
    made = decision(store, tmp_path, edited(tmp_path, "steps", *FEWER_STEPS), stop=STOP, quick=["1"])
    assert made["verdict"] == "rejected" and not made["practice"][0]["pass"]
    assert "the test stopped after the quick stage: an image differs from its original" in made["reasons"]
