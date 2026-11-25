import importlib.util
import io
import json
from dataclasses import asdict

import numpy as np
from conftest import base_job

from harness.adapter import Target, load_target, practice_cases, starting_code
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
