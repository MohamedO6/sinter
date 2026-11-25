from dataclasses import asdict

import numpy as np

from harness.adapter import Target, load_target, practice_cases, starting_code
from harness.gpu.worker import handle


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
