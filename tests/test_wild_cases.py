import json

import pytest
from conftest import FAST, HIDDEN, base_job, edited

from harness.adapter import starting_code
from harness.cases import Case, dumps
from harness.compare import Limits
from harness.gpu.evaluate import run_job
from harness.verdict import by_shape, decide, shape_table
from targets.flux3_klein.make_cases import WILD_SIZES, draw_wild


def test_the_wild_cases_cover_every_size_with_a_warm_and_a_timed_case():
    cases = draw_wild()
    timed = [case for case in cases if not case.warm]
    assert len(cases) == 2 * len(timed) == 50
    assert {(case.width, case.height) for case in timed} == {(w, h) for w, h, _ in WILD_SIZES}
    assert all(case.width % 16 == 0 and case.height % 16 == 0 for case in cases)
    assert sum(case.weight for case in cases) == pytest.approx(1.0, abs=1e-3)
    assert all(case.weight == 0 for case in cases if case.warm)
    words = sorted(len(case.prompt.split()) for case in timed)
    assert words[0] < 25 and words[-1] > 150


def test_a_warm_case_is_checked_but_not_timed(tmp_path):
    from harness.store import LocalStore

    store = LocalStore(tmp_path / "store")
    wild = [Case("w0a", "a tin robot", 1, 64, 128, "hidden", warm=True, weight=0.0),
            Case("w0b", "a tin robot", 2, 64, 128, "hidden", weight=0.25),
            Case("w1a", "a brass key", 3, 96, 96, "hidden", warm=True, weight=0.0),
            Case("w1b", "a brass key", 4, 96, 96, "hidden", weight=0.75)]
    store.put("hidden.json", dumps(HIDDEN).encode())
    store.put("wild.json", dumps(wild).encode())
    code = str(starting_code("fake"))
    work = [tmp_path / name for name in ("first", "second", "third")]
    for folder in work:
        folder.mkdir()
    run_job(base_job(store, mode="originals", arms={"original": code}, out="o1"), work[0])
    run_job(base_job(store, mode="originals", arms={"original": code}, out="o2", hidden_cases="wild.json"), work[1])
    assert len(store.keys("originals/")) == 11 + 4  # the second run adds only the wild originals
    arms = {"best": code, "candidate": str(edited(tmp_path, "fast", *FAST))}
    run_job(base_job(store, mode="evaluate", arms=arms, out="attempt", hidden_cases="wild.json"), work[2])
    result = json.loads(store.get("attempt/result.json"))
    hidden = [run["case"] for run in result["arms"]["best"]["runs"] if run["case"].startswith("w")]
    assert hidden == ["w0a", "w1a", "w0b", "w1b"]  # the warm cases run first
    limits = Limits(0.01, 0.5)
    assert decide(result, limits)["speed"]["pairs"] == 2
    made = by_shape(result, limits)
    assert made["shapes"]["64x128"]["images"] == 2 and made["shapes"]["64x128"]["same"]
    assert made["shapes"]["96x96"]["weight"] == 0.75 and "weighted by share" in shape_table(made)
