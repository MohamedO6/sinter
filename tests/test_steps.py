import importlib.util
import io
import json
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from conftest import base_job

from harness.adapter import TARGETS, Target, load_target, practice_cases, starting_code
from harness.compare import Limits, within
from harness.gpu.evaluate import original_key, run_job, state_key
from harness.gpu.worker import handle


def fakemodel():
    """The fake model's starting code, as a module of its own."""
    spec = importlib.util.spec_from_file_location("fakemodel_start", starting_code("fake") / "fakemodel.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_chain_of_single_steps_of_the_fake_model_is_its_image(tmp_path):
    target = load_target("fake")
    handle(target, starting_code("fake"), {"op": "load"})
    case = asdict(practice_cases("fake")[1])
    image = tmp_path / "image.npy"
    handle(target, None, {"op": "generate", "case": case, "save": str(image)})
    steps = handle(target, None, {"op": "steps", "case": case})["steps"]
    state = tmp_path / "state.npy"
    assert handle(target, None, {"op": "start", "case": case, "save": str(state)}) == {}
    for index in range(steps):
        handle(target, None, {"op": "step", "case": case, "index": index, "load": str(state), "save": str(state)})
    handle(target, None, {"op": "decode", "case": case, "load": str(state), "save": str(state)})
    assert steps == 8 and np.array_equal(np.load(state), np.load(image))


def test_a_target_with_no_single_steps_says_so_and_a_failed_step_leaves_the_worker_running():
    case = asdict(practice_cases("fake")[0])
    assert handle(Target(), None, {"op": "steps", "case": case}) == {"steps": 0}
    failed = handle(Target(), None, {"op": "start", "case": case, "save": "unused.npy"})
    assert "NotImplementedError" in failed["failed"]


def test_an_originals_run_stores_the_state_before_each_step_and_the_chain_gives_the_original(store):
    made = json.loads(store.get("originals-run/result.json"))
    chains = made["arms"]["original"]["chains"]
    assert [chain["case"] for chain in chains] == [case["id"] for case in made["cases"]]
    assert all(chain["same"] and chain["steps"] == 8 for chain in chains)
    case = practice_cases("fake")[0]
    first = np.load(io.BytesIO(store.get(state_key("originals", case, 0))))
    pipeline = fakemodel().Pipeline()
    assert np.array_equal(first, pipeline.start(case.prompt, case.seed, case.width, case.height))
    final = np.load(io.BytesIO(store.get(state_key("originals", case, 8))))
    assert np.array_equal(pipeline.decode(final), np.load(io.BytesIO(store.get(original_key("originals", case)))))
    assert len(store.keys(state_key("originals", case, 0).rsplit("/", 1)[0])) == 9 + 1  # 9 states and the chain


def test_an_originals_run_adds_the_states_of_originals_that_exist(store, tmp_path):
    case = practice_cases("fake")[0]
    folder = state_key("originals", case, 0).rsplit("/", 1)[0]
    for key in store.keys(folder):
        (store.root / key).unlink()
    image = store.get(original_key("originals", case))
    (tmp_path / "again").mkdir()
    run_job(base_job(store, mode="originals", arms={"original": str(starting_code("fake"))}, out="again"),
            tmp_path / "again")
    made = json.loads(store.get("again/result.json"))["arms"]["original"]
    assert made["runs"] == [] and [chain["case"] for chain in made["chains"]] == [case.id]
    assert made["chains"][0]["same"] and store.get(original_key("originals", case)) == image


ALL = {"arms": ["candidate"], "steps": "all", "loop_cases": "all"}
TIGHT = Limits(mean=0.01, worst=0.5)


def calibration_code(tmp_path: Path, name: str) -> Path:
    code = tmp_path / name
    shutil.copytree(starting_code("fake"), code)
    subprocess.run(["git", "apply", str(TARGETS / "fake" / "calibration" / f"{name}.patch")], cwd=code, check=True)
    return code


def evaluated(store, tmp_path: Path, candidate: Path, **fields) -> dict:
    out = f"attempt-{len(list(tmp_path.glob('attempt-*')))}"
    (tmp_path / out).mkdir()
    job = base_job(store, mode="evaluate", out=out, arms={"best": str(starting_code("fake")), "candidate": str(candidate)})
    run_job(job | fields, tmp_path / out)
    return json.loads(store.get(f"{out}/result.json"))["arms"]["candidate"]


def test_a_change_of_rounding_leaves_the_tight_limits_but_its_single_steps_stay_close(store, tmp_path):
    candidate = evaluated(store, tmp_path, calibration_code(tmp_path, "reorder"), checks=ALL)
    assert not all(within(run["diff"], TIGHT) for run in candidate["runs"])
    cases = candidate["checks"]["cases"]
    assert [case["case"] for case in cases] == ["p1", "p2", "p3", "hid1", "hid2", "hid3"]
    assert all(len(case["step"]["steps"]) == 8 and 0 < case["step"]["error"] < 0.005 for case in cases)
    assert all(case["decode"]["mean"] == 0 and case["loop"]["same"] for case in cases)


def test_a_step_that_reuses_the_change_of_the_step_before_is_caught_by_the_loop_check_only(store, tmp_path):
    candidate = evaluated(store, tmp_path, calibration_code(tmp_path, "step_cache"), checks=ALL)
    cases = candidate["checks"]["cases"]
    assert all(case["step"]["error"] == 0 and case["step"]["bias"] == 0 and case["decode"]["mean"] == 0
               for case in cases)
    assert all(not case["loop"]["same"] and case["loop"]["mean"] > 1 for case in cases)


def test_fewer_steps_show_in_the_step_check(store, tmp_path):
    candidate = evaluated(store, tmp_path, calibration_code(tmp_path, "steps_7"), checks=ALL)
    cases = candidate["checks"]["cases"]
    assert all(case["arm_steps"] == 7 and case["step"]["error"] > 0.03 for case in cases)


def test_the_checks_change_no_run_and_pick_a_few_steps_and_cases_at_random(store, tmp_path):
    candidate = calibration_code(tmp_path, "reorder")
    plain = evaluated(store, tmp_path, candidate)
    checked = evaluated(store, tmp_path, candidate, checks={}, practice_repeats=2)
    again = evaluated(store, tmp_path, candidate, checks={}, practice_repeats=2, passes=1)
    assert "checks" not in plain
    assert [run["case"] for run in checked["runs"]] == ["p1", "p1", "p2", "p2", "p3", "p3", "hid1", "hid2", "hid3"]
    assert [run["seconds"] for run in checked["runs"][1::2][:3]] == pytest.approx([run["seconds"] for run in plain["runs"][:3]])
    cases = checked["checks"]["cases"]
    assert len(cases) == 6 and all(len(case["step"]["steps"]) == 4 for case in cases)
    assert sum("loop" in case for case in cases) == 3
    assert checked["checks"]["seed"] != again["checks"]["seed"]
    steps = lambda arm: [[row["step"] for row in case["step"]["steps"]] for case in arm["checks"]["cases"]]
    assert steps(checked) != steps(again)


def test_code_with_no_single_steps_is_measured_as_before(store, tmp_path):
    code = tmp_path / "plain"
    shutil.copytree(starting_code("fake"), code)
    source = (code / "fakemodel.py").read_text().replace("def step(", "def one_step(").replace("self.step(", "self.one_step(")
    (code / "fakemodel.py").write_text(source)
    candidate = evaluated(store, tmp_path, code, checks=ALL)
    assert all(run["diff"]["worst"] == 0 for run in candidate["runs"]) and len(candidate["runs"]) == 6
    assert all(case["error"] == "the code offers no single steps" for case in candidate["checks"]["cases"])
    (tmp_path / "originals").mkdir()
    run_job(base_job(store, mode="originals", arms={"original": str(code)}, out="plain-originals",
                     originals="plain-originals"), tmp_path / "originals")
    made = json.loads(store.get("plain-originals/result.json"))["arms"]["original"]
    assert made["chains"] == [] and not [key for key in store.keys("plain-originals/") if "/states/" in key]
